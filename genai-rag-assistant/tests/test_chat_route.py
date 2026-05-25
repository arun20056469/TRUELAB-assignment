import unittest
import sys
import types
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.services.llm_service import LLMResult

rag_service_stub = types.ModuleType("app.services.rag_service")
rag_service_stub.retrieve_context = lambda message: []
rag_service_stub.build_prompt = lambda retrieved, history, message: message
sys.modules["app.services.rag_service"] = rag_service_stub

from app.routes.chat import sessions
from app.routes.chat import router as chat_router

app = FastAPI()
app.include_router(chat_router)


class ChatRouteTests(unittest.TestCase):
    def setUp(self):
        sessions.clear()
        self.client = TestClient(app)

    def test_rate_limited_llm_uses_retrieval_fallback(self):
        retrieved = [
            {
                "title": "Reset Password",
                "text": "Users can reset their password from Settings > Security.",
                "score": 0.72,
            }
        ]

        with patch("app.routes.chat.retrieve_context", return_value=retrieved):
            with patch("app.routes.chat.generate", return_value=LLMResult(status="rate_limited")):
                response = self.client.post(
                    "/api/chat",
                    json={"sessionId": "session-1", "message": "How do I reset my password?"},
                )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answerSource"], "retrieval_fallback")
        self.assertIn("Settings > Security", body["reply"])
        self.assertEqual(body["retrievedChunks"], 1)

    def test_unavailable_llm_without_context_returns_503(self):
        with patch("app.routes.chat.retrieve_context", return_value=[]):
            with patch("app.routes.chat.generate", return_value=LLMResult(status="unavailable")):
                response = self.client.post(
                    "/api/chat",
                    json={"sessionId": "session-1", "message": "What is the refund window?"},
                )

        self.assertEqual(response.status_code, 503)
        body = response.json()
        self.assertEqual(body["detail"]["error"], "llm_unavailable")
        self.assertIn("temporarily unavailable", body["detail"]["message"])


if __name__ == "__main__":
    unittest.main()
