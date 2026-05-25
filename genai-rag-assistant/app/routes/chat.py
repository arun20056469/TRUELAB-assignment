from fastapi import APIRouter, HTTPException
from app.models.schemas import ChatRequest, ChatResponse
from app.services.rag_service import retrieve_context, build_prompt
from app.services.llm_service import generate
from app.utils.config import MAX_HISTORY
from collections import defaultdict
import logging

router = APIRouter()

sessions = defaultdict(list)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FALLBACK_STATUSES = {"rate_limited", "timeout", "unavailable"}


def build_retrieval_fallback(retrieved):
    top_chunk = retrieved[0]
    text = " ".join(top_chunk["text"].split())
    if len(text) > 700:
        text = text[:697].rsplit(" ", 1)[0] + "..."
    return text


def service_unavailable_detail(status: str):
    if status == "auth_error":
        message = "The assistant is not configured with a valid LLM API key."
        error = "llm_auth_error"
    else:
        message = "The assistant is temporarily unavailable and no reliable retrieved answer was found."
        error = "llm_unavailable"

    return {
        "error": error,
        "message": message,
        "status": status,
    }


@router.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.sessionId.strip():
        raise HTTPException(status_code=400, detail="sessionId is required")
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message field is required")

    session_id = request.sessionId
    message = request.message

    retrieved = retrieve_context(message)
    retrieved_count = len(retrieved)
    logger.info(f"Query: '{message}' | Retrieved {retrieved_count} chunks | Scores: {[r['score'] for r in retrieved]}")

    history = sessions[session_id][-MAX_HISTORY:]
    prompt = build_prompt(retrieved, history, message)
    llm_result = generate(prompt)

    if llm_result.status == "ok":
        reply = llm_result.text
        answer_source = "llm"
    elif llm_result.status in FALLBACK_STATUSES and retrieved:
        reply = build_retrieval_fallback(retrieved)
        answer_source = "retrieval_fallback"
        logger.warning("Using retrieval fallback because LLM status was '%s'", llm_result.status)
    else:
        logger.warning("LLM unavailable without fallback context. Status: %s", llm_result.status)
        raise HTTPException(
            status_code=503,
            detail=service_unavailable_detail(llm_result.status),
        )

    sessions[session_id].append({
        "user": message,
        "assistant": reply
    })

    tokens_used = len(prompt.split()) + len(reply.split())

    return ChatResponse(
        reply=reply,
        tokensUsed=tokens_used,
        retrievedChunks=retrieved_count,
        answerSource=answer_source,
    )

@router.get("/health")
async def health():
    return {"status": "healthy"}
