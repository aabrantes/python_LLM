from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum

class MessageType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"

class ChatMessage(BaseModel):
    role: MessageType
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Optional[Dict[str, Any]] = None

class ChatRequest(BaseModel):
    session_id: str
    message: str
    context: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    session_id: str
    response: str
    sources: List[Dict[str, Any]] = []
    thinking: Optional[str] = None  # Para mostrar "o que o agente está pensando"
    metadata: Dict[str, Any] = {}

class AgentState(BaseModel):
    session_id: str
    messages: List[ChatMessage] = []
    context_window: List[str] = []
    current_intent: Optional[str] = None
    tools_used: List[str] = []