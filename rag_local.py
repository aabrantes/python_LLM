"""
🧠 ScientificRAG v2.0 - Pipeline Avançado Multi-Documento
Pipeline completo para Q&A em artigos científicos com:
• Suporte a múltiplos PDFs com indexação incremental
• Hybrid Search (Embeddings + BM25 + Re-ranking)
• Query Routing & Expansion inteligente
• Summary Injection para perguntas globais
• Cache seguro de embeddings (Pydantic-compatible)
• Observabilidade completa e thread-safe

Autor: Seu Assistente RAG
Versão: 2.0.0
"""

import os
import re
import json
import time
import hashlib
import logging
import warnings
import threading
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field, asdict
from functools import wraps
from enum import Enum, auto

# External libs
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

# LangChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# Suprimir warning de compatibilidade Pydantic V1 (apenas visual)
warnings.filterwarnings("ignore", message=".*Pydantic V1.*")

# ============================================================================
# 📊 CONFIGURAÇÃO
# ============================================================================

class QueryType(Enum):
    GLOBAL = auto()
    SECTION = auto()
    FACTUAL = auto()
    COMPARATIVE = auto()
    EXPLANATORY = auto()
    UNKNOWN = auto()

@dataclass(slots=True, frozen=True)
class RAGConfig:
    """Configurações imutáveis do pipeline RAG."""
    # Paths
    data_path: str = "data"
    pdf_files: List[str] = field(default_factory=lambda: ["2307.09288v2.pdf"])
    chroma_path: str = "chroma_db"
    cache_dir: str = ".rag_cache"
    index_state_file: str = ".index_state.json"
    
    # Modelos
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "qwen3:8b"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Chunking
    chunk_strategy: str = "semantic"
    chunk_size: int = 1200
    chunk_overlap: int = 400
    min_chunk_size: int = 200
    
    # Retrieval
    top_k_final: int = 4
    top_k_expansion: int = 3
    mmr_lambda: float = 0.5
    hybrid_alpha: float = 0.65
    
    # Features
    enable_query_routing: bool = True
    enable_query_expansion: bool = True
    enable_hybrid_search: bool = True
    enable_reranking: bool = False
    enable_summary_injection: bool = True
    enable_embedding_cache: bool = True
    enable_retrieval_cache: bool = True
    cache_ttl_seconds: int = 3600
    
    # Sistema
    context_window: int = 8192
    temperature: float = 0.0
    force_reindex: bool = False
    ollama_base_url: str = "http://localhost:11434"
    collection_name: str = "scientific_rag"
    log_level: str = "INFO"
    enable_debug_tracing: bool = False
    
    @property
    def data_dir(self) -> Path: return Path(self.data_path)
    @property
    def chroma_db_path(self) -> Path: return Path(self.chroma_path)
    @property
    def cache_path(self) -> Path: return Path(self.cache_dir)
    def to_dict(self) -> Dict[str, Any]: return asdict(self)

# ============================================================================
# 🔧 UTILITÁRIOS
# ============================================================================

def setup_logging(config: RAGConfig) -> logging.Logger:
    level = getattr(logging, config.log_level.upper())
    try:
        import colorlog
        handler = colorlog.StreamHandler()
        handler.setFormatter(colorlog.ColoredFormatter(
            "%(log_color)s%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
            log_colors={'DEBUG': 'cyan', 'INFO': 'green', 'WARNING': 'yellow', 'ERROR': 'red', 'CRITICAL': 'bold_red'}
        ))
    except ImportError:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S"))
    
    logger = logging.getLogger("ScientificRAG")
    logger.setLevel(level)
    if not logger.handlers:
        logger.addHandler(handler)
    return logger

def timed(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        logging.getLogger("ScientificRAG.timing").debug(f"⏱️ {func.__name__}: {time.time()-start:.3f}s")
        return result
    return wrapper

class CachedEmbeddings:
    """Wrapper seguro para cache de embeddings (sem violar Pydantic)."""
    def __init__(self, base_embeddings, cache: Dict[str, List[float]] = None):
        self.base = base_embeddings
        self._cache = cache or {}
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        results = []
        for t in texts:
            if t not in self._cache:
                self._cache[t] = self.base.embed_documents([t])[0]
            results.append(self._cache[t])
        return results
    
    def embed_query(self, text: str) -> List[float]:
        if text not in self._cache:
            self._cache[text] = self.base.embed_query(text)
        return self._cache[text]

# ============================================================================
# 🧠 QUERY ANALYZER
# ============================================================================

class QueryAnalyzer:
    PATTERNS = {
        QueryType.GLOBAL: [r'\b(tema|assunto|foco|objetivo|contribuição|resumo).*\b', r'\b(sobre o que|do que trata|qual é o principal)\b'],
        QueryType.SECTION: [r'\b(seção|secção|capítulo|parte|item)\s*[\d\.\)]+', r'\b(na introdução|na conclusão|nos resultados|na metodologia)\b'],
        QueryType.FACTUAL: [r'\b(qual|quanto|quando|onde|quem)\b.*\?', r'\b(acurácia|precisão|recall|f1|resultado|número|valor)\b'],
        QueryType.COMPARATIVE: [r'\b(compare|diferença|vs|versus|melhor que|mais.*que)\b'],
        QueryType.EXPLANATORY: [r'\b(explique|descreva|como funciona|o que é|defina)\b'],
    }
    
    GLOBAL_EXPANSIONS = {
        "tema principal": ["contribuições científicas centrais do trabalho", "problema de pesquisa e solução proposta", "resultados principais e implicações"],
        "resumo": ["síntese dos achados experimentais", "conclusões e limitações do estudo", "impacto e direções futuras"],
        "introdução": ["contexto do problema e motivação", "lacuna de pesquisa abordada", "hipóteses ou objetivos declarados"],
    }
    
    @classmethod
    def classify(cls, query: str) -> QueryType:
        q = query.lower()
        for qtype, patterns in cls.PATTERNS.items():
            if any(re.search(p, q) for p in patterns):
                return qtype
        return QueryType.UNKNOWN
    
    @staticmethod
    def expand(query: str, qtype: QueryType, config: RAGConfig) -> List[str]:
        if not config.enable_query_expansion:
            return [query]
        q = query.lower()
        if qtype == QueryType.GLOBAL:
            for kw, exps in QueryAnalyzer.GLOBAL_EXPANSIONS.items():
                if kw in q:
                    return [query] + exps
        if qtype == QueryType.SECTION:
            terms = ["metodologia", "resultados", "discussão", "conclusão"]
            return [query] + [f"{query} {t}" for t in terms if t not in q][:3]
        return [query]
    
    @staticmethod
    def extract_section_filter(query: str) -> Optional[str]:
        m = re.search(r'(?:seção|capítulo|parte)\s*[\d\.\)]+\s*[-–:]\s*([A-ZÀ-Ú][^.\n]{0,40})', query, re.I)
        return m.group(1).strip() if m else None

# ============================================================================
# 📄 DOCUMENT PROCESSOR
# ============================================================================

class DocumentProcessor:
    SECTION_PATTERNS = [
        r'^(?:#*\s*)?(\d+(?:\.\d+)*[\.\)]\s*[A-ZÀ-Ú][^.\n]{0,60})',
        r'^(ABSTRACT|RESUMO|INTRODUCTION|CONCLUSION|REFERENCES|MÉTODO|RESULTADOS)\b',
    ]
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.logger = logging.getLogger("ScientificRAG.processor")
    
    @timed
    def load_documents(self) -> List[Document]:
        all_docs = []
        valid = []
        for fname in self.config.pdf_files:
            fp = self.config.data_dir / fname
            if not fp.exists():
                self.logger.warning(f"⚠️ Arquivo não encontrado: {fp}")
                continue
            valid.append(fname)
            self.logger.info(f"📥 Carregando: {fname}")
            loader = PyPDFLoader(str(fp))
            docs = loader.load()
            for i, doc in enumerate(docs):
                doc.metadata.update({
                    "source": fname, "page": i+1, "doc_id": f"{fname}#p{i+1}"
                })
            all_docs.extend(docs)
            self.logger.info(f"  ✅ {len(docs)} páginas de {fname}")
        if not all_docs:
            raise FileNotFoundError("Nenhum PDF válido encontrado em data/")
        self.logger.info(f"✅ Total: {len(all_docs)} páginas de {len(valid)} arquivo(s)")
        return all_docs
    
    @timed
    def split_documents(self, documents: List[Document]) -> List[Document]:
        if self.config.chunk_strategy == "token":
            splitter = TokenTextSplitter(chunk_size=self.config.chunk_size, chunk_overlap=self.config.chunk_overlap)
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size, chunk_overlap=self.config.chunk_overlap,
                length_function=len, add_start_index=True, separators=["\n\n", "\n", ". ", " ", ""]
            )
        chunks = [c for c in splitter.split_documents(documents) if len(c.page_content.strip()) >= self.config.min_chunk_size]
        return self._extract_metadata(chunks)
    
    def _extract_metadata(self, chunks: List[Document]) -> List[Document]:
        for i, chunk in enumerate(chunks):
            preview = chunk.page_content[:300].strip()
            for pat in self.SECTION_PATTERNS:
                if re.match(pat, preview, re.I | re.M):
                    chunk.metadata["section_title"] = "structured"
                    break
            else:
                chunk.metadata["section_title"] = "unknown"
            chunk.metadata["chunk_id"] = f"{chunk.metadata.get('doc_id','u')}#c{i}"
            chunk.metadata["content_type"] = "technical" if re.search(r'[\[\{].*?[\]\}]|\$.*?\$|accuracy|recall', preview, re.I) else "narrative"
        return chunks

    def create_summary_chunk(self, documents: List[Document], llm: ChatOllama) -> Document:
        samples = [documents[0].page_content[:1500]]
        if len(documents) > 10:
            samples.append(documents[-1].page_content[-1500:])
            samples.append(documents[len(documents)//2].page_content[:1500])
        prompt = ChatPromptTemplate.from_template(
            "Crie um resumo executivo do artigo científico abaixo. Use os rótulos:\n"
            "🎯 TEMA: ...\n❓ PROBLEMA: ...\n🔧 MÉTODO: ...\n📊 RESULTADOS: ...\n✨ CONTRIBUIÇÃO: ...\n\n{text}"
        )
        summary = (prompt | llm | StrOutputParser()).invoke({"text": "\n\n---\n\n".join(samples)})
        return Document(
            page_content=f"📋 RESUMO EXECUTIVO:\n{summary}",
            metadata={"section_title": "EXECUTIVE_SUMMARY", "content_type": "summary", "priority": 100, "chunk_id": "summary", "auto_generated": True}
        )

# ============================================================================
# 🗄️ VECTOR STORE MANAGER
# ============================================================================

class VectorStoreManager:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.logger = logging.getLogger("ScientificRAG.vectorstore")
        self._embeddings = None
        self._emb_cache = {}
    
    @property
    def embedding_function(self):
        if self._embeddings is None:
            base = OllamaEmbeddings(model=self.config.embedding_model, base_url=self.config.ollama_base_url)
            self._embeddings = CachedEmbeddings(base, self._emb_cache) if self.config.enable_embedding_cache else base
        return self._embeddings
    
    def _db_exists(self) -> bool: return (self.config.chroma_db_path / "chroma.sqlite3").exists()
    def _count_docs(self) -> int:
        try:
            import chromadb
            return chromadb.PersistentClient(path=str(self.config.chroma_db_path)).get_or_create_collection(self.config.collection_name).count()
        except: return 0
    
    def _load_state(self) -> set:
        fp = Path(self.config.index_state_file)
        if fp.exists():
            try: return set(json.loads(fp.read_text()).get("sources", []))
            except: pass
        return set()
    
    def _save_state(self, sources: set):
        fp = Path(self.config.index_state_file)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps({"sources": list(sources), "updated": time.time()}, indent=2))
    
    @timed
    def get_or_create_store(self, chunks: List[Document], llm_summary: Optional[ChatOllama] = None) -> Chroma:
        needs_rebuild = self.config.force_reindex or not self._db_exists() or self._count_docs() == 0
        indexed = self._load_state()
        new_chunks = [c for c in chunks if c.metadata.get("source") not in indexed]
        
        if needs_rebuild or new_chunks:
            if self.config.cache_path.exists() and self.config.force_reindex:
                import shutil; shutil.rmtree(self.config.cache_path, ignore_errors=True)
            
            self.logger.info(f"🚀 Indexando {len(chunks)} chunks...")
            if needs_rebuild or not self._db_exists():
                store = Chroma.from_documents(documents=chunks, embedding=self.embedding_function, persist_directory=str(self.config.chroma_db_path), collection_name=self.config.collection_name)
                self._save_state(set(c.metadata.get("source","") for c in chunks))
            else:
                store = Chroma(persist_directory=str(self.config.chroma_db_path), embedding_function=self.embedding_function, collection_name=self.config.collection_name)
                if new_chunks:
                    store.add_documents(new_chunks)
                    self._save_state(indexed | set(c.metadata.get("source","") for c in new_chunks))
                else:
                    self.logger.info("ℹ️ Nenhum arquivo novo para indexar")
        else:
            self.logger.info("📂 Carregando ChromaDB existente...")
            store = Chroma(persist_directory=str(self.config.chroma_db_path), embedding_function=self.embedding_function, collection_name=self.config.collection_name)
        
        store._bm25_docs = chunks
        return store

# ============================================================================
# 🔍 HYBRID RETRIEVER
# ============================================================================

class HybridRetriever:
    def __init__(self, config: RAGConfig, vector_store: Chroma, chunks: List[Document]):
        self.config = config
        self.vector_store = vector_store
        self.chunks = chunks
        self.logger = logging.getLogger("ScientificRAG.retriever")
        self._cache = {}
        self._lock = threading.Lock()
        self._bm25 = None
        self._reranker = None
        if config.enable_reranking:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(config.reranker_model)
            except Exception as e:
                self.logger.warning(f"⚠️ Re-ranker indisponível: {e}")
    
    def _build_bm25(self):
        if self._bm25: return
        self.logger.info("🔤 Construindo índice BM25...")
        corpus = [re.sub(r'\s+', ' ', d.page_content.lower()) for d in self.chunks]
        self._bm25 = BM25Okapi(corpus)
    
    def _semantic(self, q: str, k: int) -> List[tuple]:
        res = self.vector_store.similarity_search_with_score(q, k=k)
        return [(d, float(1/(1+abs(s)))) for d,s in res]
    
    def _bm25_search(self, q: str, k: int) -> List[tuple]:
        self._build_bm25()
        tokens = re.findall(r'\b[a-zà-ú]+\b', q.lower())
        if not tokens: return []
        scores = self._bm25.get_scores(tokens)
        top = np.argsort(scores)[-k:][::-1]
        return [(self.chunks[i], min(float(scores[i]/15.0), 1.0)) for i in top if scores[i] > 0]
    
    def _fuse(self, sem: List[tuple], bm25: List[tuple], alpha: float) -> List[tuple]:
        map = {}
        for d,s in sem:
            map.setdefault(d.metadata.get("chunk_id",hash(d.page_content)),{})["sem"]=s
            map[d.metadata.get("chunk_id",hash(d.page_content))]["doc"]=d
        for d,s in bm25:
            map.setdefault(d.metadata.get("chunk_id",hash(d.page_content)),{})["bm25"]=s
            map[d.metadata.get("chunk_id",hash(d.page_content))]["doc"]=d
        fused = [(v["doc"], alpha*v.get("sem",0)+(1-alpha)*v.get("bm25",0)) for v in map.values()]
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused
    
    def _rerank(self, q: str, docs: List[Document], k: int) -> List[Document]:
        if not self._reranker: return docs[:k]
        try:
            scores = self._reranker.predict([[q, d.page_content] for d in docs])
            return [d for d,_ in sorted(zip(docs, scores), key=lambda x:x[1], reverse=True)[:k]]
        except: return docs[:k]
    
    @timed
    def retrieve(self, q: str, qtype: QueryType = QueryType.UNKNOWN) -> List[Document]:
        key = f"{q}:{qtype.name}"
        if self.config.enable_retrieval_cache:
            with self._lock:
                if key in self._cache and time.time()-self._cache[key][1] < self.config.cache_ttl_seconds:
                    return self._cache[key][0]
        
        sem = self._semantic(q, self.config.top_k_expansion*2)
        bm25 = self._bm25_search(q, self.config.top_k_expansion*2) if self.config.enable_hybrid_search else []
        fused = self._fuse(sem, bm25, self.config.hybrid_alpha)
        docs = [d for d,_ in fused[:self.config.top_k_expansion*2]]
        
        if self.config.enable_summary_injection and qtype == QueryType.GLOBAL:
            docs.sort(key=lambda d: d.metadata.get("priority",0) >= 50 or d.metadata.get("content_type")=="summary", reverse=True)
        
        docs = self._rerank(q, docs, self.config.top_k_final)
        seen, unique = set(), []
        for d in docs:
            h = hashlib.md5(d.page_content[:200].encode()).hexdigest()[:8]
            if h not in seen: seen.add(h); unique.append(d)
        
        if self.config.enable_retrieval_cache:
            with self._lock: self._cache[key] = (unique, time.time())
        return unique

# ============================================================================
# 🧩 RAG CHAIN BUILDER
# ============================================================================

class RAGChainBuilder:
    PROMPTS = {
        QueryType.GLOBAL: ChatPromptTemplate.from_messages([("system","Você analisa artigos. FOCUE em objetivo, método, resultados e contribuição. Cite [DOC X]. Responda em português."),("human","Contexto:\n{context}\n\nPergunta: {question}")]),
        QueryType.SECTION: ChatPromptTemplate.from_messages([("system","Especialista em navegação estrutural. Use metadados de seção. Mantenha foco no conteúdo solicitado."),("human","Contexto:\n{context}\n\nPergunta: {question}")]),
        QueryType.FACTUAL: ChatPromptTemplate.from_messages([("system","Extraia fatos específicos. Seja exato. Se não estiver no contexto, diga claramente."),("human","Contexto:\n{context}\n\nPergunta: {question}")]),
        QueryType.UNKNOWN: ChatPromptTemplate.from_messages([("system","Assistente especializado em artigos científicos. Responda APENAS com base no contexto."),("human","Contexto:\n{context}\n\nPergunta: {question}")])
    }
    
    def __init__(self, config: RAGConfig, store: Chroma, chunks: List[Document]):
        self.config = config
        self.llm = ChatOllama(model=config.llm_model, temperature=config.temperature, num_ctx=config.context_window, base_url=config.ollama_base_url, top_p=0.9, repeat_penalty=1.1)
        self.retriever = HybridRetriever(config, store, chunks)
        self.logger = logging.getLogger("ScientificRAG.chain")
    
    def _format_context(self, docs: List[Document], qtype: QueryType) -> str:
        if not docs: return "[⚠️ Contexto insuficiente.]"
        parts = []
        for i,d in enumerate(docs,1):
            meta = []
            if d.metadata.get("source"): meta.append(d.metadata["source"].replace(".pdf",""))
            if d.metadata.get("section_title") not in [None,"unknown"]: meta.append(f"Sec: {d.metadata['section_title']}")
            if d.metadata.get("page"): meta.append(f"Pág.{d.metadata['page']}")
            header = f"[DOC {i}] {' | '.join(meta)}"
            content = d.page_content.strip()[:800] + ("..." if len(d.page_content.strip())>800 else "")
            parts.append(f"{header}\n{content}")
        return "\n\n" + "-"*40 + "\n".join(parts)
    
    def build(self) -> Callable[[str], str]:
        def rag_query(question: str) -> str:
            qtype = QueryAnalyzer.classify(question) if self.config.enable_query_routing else QueryType.UNKNOWN
            queries = QueryAnalyzer.expand(question, qtype, self.config)
            all_docs, seen = [], set()
            for q in queries:
                for d in self.retriever.retrieve(q, qtype):
                    cid = d.metadata.get("chunk_id", hash(d.page_content))
                    if cid not in seen: seen.add(cid); all_docs.append(d)
            all_docs = all_docs[:self.config.top_k_final*2]
            context = self._format_context(all_docs, qtype)
            prompt = self.PROMPTS.get(qtype, self.PROMPTS[QueryType.UNKNOWN])
            chain = ({"context": lambda _: context, "question": lambda _: question} | prompt | self.llm | StrOutputParser())
            return chain.invoke({})
        return rag_query

# ============================================================================
# 🎯 FACADE: ScientificRAG
# ============================================================================

class ScientificRAG:
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.logger = setup_logging(self.config)
        self._chain = None
        self._initialized = False
        self._lock = threading.Lock()
    
    @timed
    def initialize(self) -> None:
        with self._lock:
            if self._initialized: return
            self.logger.info("🔄 Inicializando ScientificRAG v2.0...")
            proc = DocumentProcessor(self.config)
            docs = proc.load_documents()
            chunks = proc.split_documents(docs)
            mgr = VectorStoreManager(self.config)
            temp_llm = ChatOllama(model=self.config.llm_model, temperature=0, base_url=self.config.ollama_base_url)
            if self.config.enable_summary_injection:
                try:
                    chunks.insert(0, proc.create_summary_chunk(docs, temp_llm))
                except Exception as e:
                    self.logger.warning(f"⚠️ Falha no summary chunk: {e}")
            store = mgr.get_or_create_store(chunks, temp_llm)
            builder = RAGChainBuilder(self.config, store, chunks)
            self._chain = builder.build()
            self._retriever = builder.retriever  # ✅ Expõe retriever para o agente
            self._format_context = builder._format_context  # ✅ Expõe formatter
            self._initialized = True
            self.logger.info("🎯 ScientificRAG pronto para consultas")
    
    def query(self, question: str, retries: int = 2) -> Optional[str]:
        if not self._initialized: self.initialize()
        self.logger.info(f"❓ {question}")
        for att in range(retries+1):
            try:
                res = self._chain(question)
                self.logger.info(f"💡 {res}")
                return res
            except Exception as e:
                if att == retries:
                    self.logger.error(f"❌ Falha: {e}")
                    return f"⚠️ Erro: {str(e)[:200]}"
                time.sleep(att+1)
    
    def retrieve_documents(self, question: str, query_type: Optional[QueryType] = None) -> List[Document]:
        """
        Expõe a recuperação de documentos para uso externo (ex: agente).
        """
        if not self._initialized:
            self.initialize()
        
        # Se não tiver tipo de query, classifica automaticamente
        if query_type is None:
            query_type = QueryAnalyzer.classify(question)
        
        # Expande query se habilitado
        queries = QueryAnalyzer.expand(question, query_type, self.config) if self.config.enable_query_expansion else [question]
        
        # Recupera documentos via retriever interno
        all_docs, seen = [], set()
        for q in queries:
            # Acessa o retriever através do chain builder (que está encapsulado no _chain)
            # Precisamos recriar o acesso ao retriever...
            pass
        
        # Solução mais limpa: armazenar referência ao retriever como atributo público
        if hasattr(self, '_retriever') and self._retriever:
            for q in queries:
                for d in self._retriever.retrieve(q, query_type):
                    cid = d.metadata.get("chunk_id", hash(d.page_content))
                    if cid not in seen:
                        seen.add(cid)
                        all_docs.append(d)
            return all_docs[:self.config.top_k_final * 2]
        
        # Fallback: retorna lista vazia se não conseguir acessar
        return []
    
    def format_context_for_llm(self, docs: List[Document], query_type: QueryType = QueryType.UNKNOWN) -> str:
        """Expõe formatação de contexto para uso externo."""
        if not docs:
            return "[⚠️ Contexto insuficiente.]"
        parts = []
        for i, d in enumerate(docs, 1):
            meta = []
            if d.metadata.get("source"):
                meta.append(d.metadata["source"].replace(".pdf", ""))
            if d.metadata.get("section_title") not in [None, "unknown"]:
                meta.append(f"Sec: {d.metadata['section_title']}")
            if d.metadata.get("page"):
                meta.append(f"Pág.{d.metadata['page']}")
            header = f"[DOC {i}] {' | '.join(meta)}"
            content = d.page_content.strip()[:800] + ("..." if len(d.page_content.strip()) > 800 else "")
            parts.append(f"{header}\n{content}")
        return "\n\n" + "-"*40 + "\n".join(parts)
    
    def get_diagnostics(self) -> Dict[str, Any]:
        if not self._initialized: return {"status": "not_initialized"}
        return {"status": "ready", "config": self.config.to_dict(), "vector_store": {"path": str(self.config.chroma_db_path), "exists": VectorStoreManager(self.config)._db_exists(), "docs": VectorStoreManager(self.config)._count_docs()}}

# ============================================================================
# 🚀 EXECUÇÃO
# ============================================================================

def main():
    load_dotenv()
    config = RAGConfig(
        pdf_files=["2307.09288v2.pdf"],  # ➕ Adicione mais PDFs aqui: ["doc1.pdf", "doc2.pdf"]
        chunk_size=1200, chunk_overlap=400,
        enable_hybrid_search=True, enable_reranking=False,
        enable_summary_injection=True, enable_debug_tracing=True,
        force_reindex=False  # Mude para True para reconstruir do zero
    )
    rag = ScientificRAG(config)
    rag.initialize()
    
    queries = [
        "Qual é o tema principal e contribuição central deste artigo?",
        "Explique como funciona o Ghost Attention (GAtt) no Llama 2.",
        "Quais foram os resultados principais nos benchmarks de chat?",
    ]
    print("\n" + "="*70 + "\n🧪 DEMONSTRAÇÃO: ScientificRAG Avançado\n" + "="*70)
    for i,q in enumerate(queries,1):
        print(f"\n[{i}] {q}\n{'-'*50}")
        rag.query(q)
        print("•"*50)

if __name__ == "__main__":
    main()