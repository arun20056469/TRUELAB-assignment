from typing import Literal

from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    sessionId: str = Field(..., min_length=1, description="Session identifier")
    message: str = Field(..., min_length=1, description="User message")

class ChatResponse(BaseModel):
    reply: str
    tokensUsed: int = 0
    retrievedChunks: int = 0
    answerSource: Literal["llm", "retrieval_fallback"] = "llm"
