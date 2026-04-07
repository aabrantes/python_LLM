"""
🧠 Agente RAG com memória, intenção e ferramentas
"""

import logging
from typing import Optional, List, Dict, Any
from datetime import datetime

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from .models import ChatMessage, MessageType, AgentState
from rag_local import QueryType  # ✅ Importa o enum do seu RAG principal

logger = logging.getLogger("rag.agent")

# Mapeamento de intents (string) → QueryType (enum)
INTENT_TO_QUERY_TYPE = {
    "ask_factual": QueryType.FACTUAL,
    "ask_summary": QueryType.GLOBAL,
    "ask_comparison": QueryType.COMPARATIVE,
    "ask_explanation": QueryType.EXPLANATORY,
    "ask_navigation": QueryType.SECTION,
    "chat": QueryType.UNKNOWN,
}

class RAGAgent:
    """
    Agente que orquestra o RAG com:
    - Memória de conversa (curto e longo prazo)
    - Classificação de intenção para roteamento
    - Ferramentas extensíveis (search, summarize, compare)
    - Meta-prompting para planejamento
    """
    
    # Prompt para classificação de intenção
    INTENT_PROMPT = ChatPromptTemplate.from_template(
        "Classifique a intenção do usuário em UMA destas categorias:\n"
        "- ask_factual: Pergunta sobre fato específico (números, datas, definições)\n"
        "- ask_summary: Pedido de resumo ou visão geral\n"
        "- ask_comparison: Comparação entre conceitos/modelos/resultados\n"
        "- ask_explanation: Pedido de explicação detalhada de conceito/método\n"
        "- ask_navigation: Pergunta sobre estrutura do documento (seções, figuras)\n"
        "- chat: Conversa casual ou follow-up\n\n"
        "Pergunta: {question}\n\n"
        "Responda APENAS com o nome da categoria (ex: ask_factual):"
    )
    
    # Prompt de planejamento para queries complexas
    PLANNING_PROMPT = ChatPromptTemplate.from_template(
        "Você é um agente especialista em artigos científicos. Para responder à pergunta:\n\n"
        "'{question}'\n\n"
        "Crie um plano de ação em 2-3 passos. Exemplo:\n"
        "1. Buscar trechos sobre [tópico X] na seção de metodologia\n"
        "2. Extrair resultados numéricos dos experimentos\n"
        "3. Sintetizar a comparação solicitada\n\n"
        "Plano (seja conciso):"
    )
    
    def __init__(self, rag_system, config):
        self.rag = rag_system  # Sua instância do ScientificRAG
        self.config = config
        self.llm = ChatOllama(
            model=config.llm_model,
            temperature=0.1,  # Baixa para classificação
            base_url=config.ollama_base_url
        )
        self._states: Dict[str, AgentState] = {}
    
    def _get_or_create_state(self, session_id: str) -> AgentState:
        """Gerencia estado por sessão (memória de conversa)."""
        if session_id not in self._states:
            self._states[session_id] = AgentState(session_id=session_id)
            logger.info(f"🆕 Nova sessão: {session_id}")
        return self._states[session_id]
    
    def _classify_intent(self, question: str) -> str:
        """Classifica a intenção da pergunta para roteamento inteligente."""
        try:
            chain = self.INTENT_PROMPT | self.llm
            result = chain.invoke({"question": question})
            # ✅ Extrai conteúdo do AIMessage se necessário
            intent = result.content.strip().lower() if hasattr(result, 'content') else str(result).strip().lower()
            valid_intents = ["ask_factual", "ask_summary", "ask_comparison", 
                            "ask_explanation", "ask_navigation", "chat"]
            return intent if intent in valid_intents else "chat"
        except Exception as e:
            logger.warning(f"⚠️ Falha na classificação de intenção: {e}")
            return "chat"
    
    def _intent_to_query_type(self, intent: str) -> QueryType:
        """Converte string de intent para enum QueryType."""
        return INTENT_TO_QUERY_TYPE.get(intent, QueryType.UNKNOWN)
    
    def _generate_plan(self, question: str, intent: str) -> Optional[str]:
        """Gera plano de ação para queries complexas."""
        if intent not in ["ask_comparison", "ask_explanation"]:
            return None  # Não precisa de planejamento para queries simples
        
        try:
            chain = self.PLANNING_PROMPT | self.llm
            return chain.invoke({"question": question}).strip()
        except Exception as e:
            logger.debug(f"⚠️ Planejamento opcional falhou: {e}")
            return None
    
    def _add_to_memory(self, state: AgentState, message: ChatMessage, 
                      max_short_term: int = 10):
        """Adiciona mensagem à memória com gestão de contexto."""
        state.messages.append(message)
        
        # Mantém apenas as últimas mensagens no contexto curto
        recent = [m.content for m in state.messages[-max_short_term:] 
                 if m.role in [MessageType.USER, MessageType.ASSISTANT]]
        state.context_window = recent
    
    def _build_enhanced_prompt(self, question: str, state: AgentState, 
                              intent: str, retrieved_context: str) -> str:
        """Constrói prompt enriquecido com memória e contexto."""
        
        # Histórico recente para coerência conversacional
        history = "\n".join([
            f"{'Usuário' if m.role == MessageType.USER else 'Assistente'}: {m.content}"
            for m in state.messages[-6:] if m.role != MessageType.SYSTEM
        ])
        
        # Instruções específicas por intenção
        intent_instructions = {
            "ask_factual": "Seja preciso e cite a localização (página/seção) quando possível.",
            "ask_summary": "Estruture a resposta em tópicos claros. Destaque o essencial.",
            "ask_comparison": "Use formato comparativo (tabela mental ou 'enquanto X..., Y...').",
            "ask_explanation": "Explique de forma didática, use analogias se ajudar.",
            "ask_navigation": "Referencie a estrutura do documento (seções, figuras, tabelas).",
            "chat": "Mantenha tom natural e útil. Conecte com o contexto do artigo.",
        }
        
        return f"""Você é um assistente especialista no artigo científico indexado.

CONTEXTO RECUPERADO DO DOCUMENTO:
{retrieved_context}

HISTÓRICO RECENTE DA CONVERSA:
{history if history else "[Início da conversa]"}

PERGUNTA ATUAL: {question}

INSTRUÇÕES ESPECÍFICAS ({intent}):
{intent_instructions.get(intent, "Seja útil e preciso.")}

RESPOSTA:"""
    
    async def process_query(self, session_id: str, question: str, 
                           stream_callback=None) -> Dict[str, Any]:
        """
        Pipeline completo do agente:
        1. Classifica intenção
        2. (Opcional) Gera plano
        3. Recupera contexto do RAG
        4. Constrói prompt enriquecido
        5. Gera resposta com LLM
        6. Atualiza memória
        """
        state = self._get_or_create_state(session_id)
        
        # 1. Classificação de intenção (retorna string)
        intent = self._classify_intent(question)
        
        # ✅ CORREÇÃO: Converte string para QueryType enum
        query_type = self._intent_to_query_type(intent)
        
        logger.info(f"🎯 Intenção: '{intent}' → QueryType.{query_type.name}")
        
        # 2. Planejamento (para queries complexas)
        plan = self._generate_plan(question, intent)
        if plan and stream_callback:
            await stream_callback({"type": "thinking", "content": f"📋 Plano: {plan}"})
        
        # 3. Recuperação de contexto via RAG (agora com QueryType correto)
        retrieved_docs = self.rag.retrieve_documents(question, query_type)
        context = self.rag.format_context_for_llm(retrieved_docs, query_type)
        
        # 4. Constrói prompt enriquecido
        prompt = self._build_enhanced_prompt(question, state, intent, context)
        
        # 5. Gera resposta (com streaming se disponível)
        llm = ChatOllama(
            model=self.config.llm_model,
            temperature=self.config.temperature,
            num_ctx=self.config.context_window,
            base_url=self.config.ollama_base_url,
            stream=True
        )
        
        full_response = ""
        if stream_callback:
            async for chunk in llm.astream(prompt):
                content = chunk.content if hasattr(chunk, 'content') else str(chunk)
                full_response += content
                await stream_callback({"type": "token", "content": content})
        else:
            full_response = llm.invoke(prompt).content
        
        # 6. Atualiza memória
        self._add_to_memory(state, ChatMessage(role=MessageType.USER, content=question))
        self._add_to_memory(state, ChatMessage(role=MessageType.ASSISTANT, content=full_response))
        
        # Prepara metadados da resposta
        sources = [
            {
                "source": doc.metadata.get("source", "Desconhecido"),  # ✅ Nome do arquivo
                "section": doc.metadata.get("section_title", "N/A"),
                "page": doc.metadata.get("page"),
                "preview": doc.page_content[:150] + "..."
            }
            for doc in retrieved_docs[:3]
        ]
        
        return {
            "response": full_response,
            "sources": sources,
            "intent": intent,
            "plan": plan,
            "tokens_used": len(full_response.split()),
        }
    
    def get_session_history(self, session_id: str) -> List[Dict]:
        """Retorna histórico formatado para o frontend."""
        state = self._states.get(session_id)
        if not state:
            return []
        
        return [
            {
                "role": msg.role.value,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat(),
                "metadata": msg.metadata
            }
            for msg in state.messages
        ]
    
    def clear_session(self, session_id: str):
        """Limpa memória de uma sessão."""
        if session_id in self._states:
            del self._states[session_id]
            logger.info(f"🧹 Sessão limpa: {session_id}")