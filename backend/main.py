"""
🌐 Servidor FastAPI para o Agente RAG
Endpoints: REST + WebSocket para streaming
"""

import os
import sys
import logging
from typing import List
import uuid
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi import UploadFile, File
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator
from typing import List, Optional
import json

# Adiciona o diretório pai ao path para importar o rag_local_v4
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.models import ChatRequest, ChatResponse, AgentState
from backend.agent import RAGAgent

# Importa seu RAG principal
from rag_local import ScientificRAG, RAGConfig

# Configurações via .env ou defaults
class Settings(BaseSettings):
    """Configurações do servidor com parsing automático de listas via JSON."""
    
    # ===== Servidor =====
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    
    # ===== Listas (Pydantic parseia JSON automaticamente) =====
    # ✅ No .env use: CORS_ORIGINS='["url1","url2"]'
    cors_origins: List[str] = Field(default=["http://localhost:3000"])
    
    # ✅ No .env use: PDF_FILES='["doc1.pdf","doc2.pdf"]'
    pdf_files: List[str] = Field(default=["2307.09288v2.pdf"])
    
    # ===== Modelos =====
    llm_model: str = "qwen3:8b"
    embedding_model: str = "nomic-embed-text"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranking: bool = False
    
    # ===== Sistema =====
    force_reindex: bool = False
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    

settings = Settings()

# Logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger("rag.api")

logger.info("🔍 === DEBUG CONFIG ===")
logger.info(f"pdf_files type: {type(settings.pdf_files).__name__}")
logger.info(f"pdf_files value: {settings.pdf_files}")
logger.info(f"Total PDFs: {len(settings.pdf_files)}")
logger.info("🔍 ====================")

# Suprimir warning do Pydantic V1 (opcional, apenas visual)
import warnings
warnings.filterwarnings("ignore", message=".*Pydantic V1.*")

# Global state
rag_system: ScientificRAG = None
agent: RAGAgent = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Inicialização e shutdown do aplicativo."""
    global rag_system, agent
    
    logger.info("🚀 Inicializando servidor RAG Agent...")
    
    settings = Settings()  # ✅ Carrega e parseia .env
    
    # Debug
    logger.info(f"✅ cors_origins: {settings.cors_origins} (type: {type(settings.cors_origins).__name__})")
    logger.info(f"✅ pdf_files: {settings.pdf_files} (type: {type(settings.pdf_files).__name__})")
    
    # Configura e inicializa o RAG
    config = RAGConfig(
        pdf_files=settings.pdf_files,  # ✅ Lista parseada automaticamente
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
        enable_reranking=settings.enable_reranking,
        enable_debug_tracing=False,
        force_reindex=settings.force_reindex,
    )
    
    rag_system = ScientificRAG(config)
    rag_system.initialize()
    
    # Cria o agente
    agent = RAGAgent(rag_system, config)
    
    logger.info("✅ Servidor pronto")
    yield
    logger.info("👋 Servidor encerrado")

# Cria app com lifespan
app = FastAPI(
    title="RAG Agent API",
    description="API para agente de Q&A em artigos científicos",
    version="1.0.0",
    lifespan=lifespan
)

# CORS para desenvolvimento
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,  # ✅ Agora é List[str] nativo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# 📡 ENDPOINTS (REGISTRAR ANTES DO MOUNT DE STATIC FILES!)
# ============================================================================

@app.get("/health")
async def health_check():
    """Endpoint de saúde do serviço."""
    return {
        "status": "healthy",
        "rag_initialized": rag_system is not None and rag_system._initialized,
        "agent_ready": agent is not None
    }

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, background_tasks: BackgroundTasks):
    """Endpoint REST para chat (sem streaming)."""
    try:
        result = await agent.process_query(
            session_id=request.session_id,
            question=request.message
        )
        
        return ChatResponse(
            session_id=request.session_id,
            response=result["response"],
            sources=result["sources"],
            thinking=result.get("plan"),
            metadata={
                "intent": result["intent"],
                "tokens": result["tokens_used"]
            }
        )
    except Exception as e:
        logger.error(f"❌ Erro no chat: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """Retorna histórico da sessão."""
    try:
        history = agent.get_session_history(session_id)
        return {"session_id": session_id, "messages": history}
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Sessão não encontrada: {e}")

@app.delete("/api/session/{session_id}")
async def clear_session(session_id: str):
    """Limpa memória da sessão."""
    try:
        agent.clear_session(session_id)
        return {"status": "ok", "message": f"Sessão {session_id} limpa"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Adiciona novo PDF ao índice sem reiniciar o servidor."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Apenas PDFs são suportados")
    
    filepath = Path(__file__).parent.parent / "data" / file.filename
    filepath.parent.mkdir(exist_ok=True)
    
    with open(filepath, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # Reindexa apenas o novo arquivo
    # (Implementação: chame VectorStoreManager().get_or_create_store() com config atualizada)
    
    return {"status": "ok", "message": f"{file.filename} adicionado. Reindexando..."}


# ============================================================================
# 🔌 WebSocket para Streaming (REGISTRAR ANTES DO MOUNT!)
# ============================================================================

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket para streaming de respostas token por token."""
    await websocket.accept()
    logger.info("🔌 WebSocket conectado")
    
    try:
        while True:
            data = await websocket.receive_json()
            
            if data.get("type") != "message":
                continue
            
            session_id = data.get("session_id", str(uuid.uuid4()))
            question = data.get("content", "").strip()
            
            if not question:
                await websocket.send_json({"type": "error", "content": "Mensagem vazia"})
                continue
            
            logger.info(f"💬 [WS] {session_id}: {question[:50]}...")
            
            async def stream_callback(payload: dict):
                await websocket.send_json(payload)
            
            result = await agent.process_query(
                session_id=session_id,
                question=question,
                stream_callback=stream_callback
            )
            
            await websocket.send_json({
                "type": "complete",
                "sources": result["sources"],
                "metadata": {
                    "intent": result["intent"],
                    "tokens": result["tokens_used"]
                }
            })
            
    except WebSocketDisconnect:
        logger.info("🔌 WebSocket desconectado")
    except Exception as e:
        logger.error(f"❌ Erro no WebSocket: {e}", exc_info=True)
        try:
            await websocket.send_json({"type": "error", "content": str(e)})
        except:
            pass
        finally:
            await websocket.close()

# ============================================================================
# 🎨 Frontend: Servir arquivos estáticos
# ============================================================================

frontend_path = Path(__file__).parent.parent / "frontend"

@app.get("/", response_class=HTMLResponse)
async def serve_frontend(request: Request):
    """Serve o index.html do frontend."""
    index_file = frontend_path / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return HTMLResponse(
        content="<h1>⚠️ Frontend não encontrado</h1><p>Verifique a pasta frontend/</p>", 
        status_code=404
    )

@app.get("/app.js")
async def serve_app_js():
    """Serve o JavaScript do frontend."""
    js_file = frontend_path / "app.js"
    if js_file.exists():
        return FileResponse(str(js_file), media_type="application/javascript")
    raise HTTPException(status_code=404, detail="app.js não encontrado")

@app.get("/styles.css")
async def serve_styles_css():
    """Serve o CSS do frontend."""
    css_file = frontend_path / "styles.css"
    if css_file.exists():
        return FileResponse(str(css_file), media_type="text/css")
    raise HTTPException(status_code=404, detail="styles.css não encontrado")

# Mount para assets (APENAS se o diretório existir)
assets_path = frontend_path / "assets"
if assets_path.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_path), html=True), name="assets")
    logger.info(f"📁 Assets servidos em: {assets_path}")
    

# ============================================================================
# 🎯 Execução
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level=settings.log_level.lower()
    )