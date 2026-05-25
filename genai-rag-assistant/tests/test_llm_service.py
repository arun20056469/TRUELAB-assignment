import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APITimeoutError, AuthenticationError, RateLimitError

from app.services import llm_service


def openai_error_response(status_code):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return httpx.Response(status_code, request=request)


def openai_success_response(content):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
            )
        ]
    )


class LLMServiceTests(unittest.TestCase):
    def make_client(self, create):
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create),
            )
        )

    def test_rate_limit_returns_status_without_retrying(self):
        create = Mock(
            side_effect=RateLimitError(
                "rate limited",
                response=openai_error_response(429),
                body=None,
            )
        )

        with patch.object(llm_service, "LLM_PROVIDER", "openai"):
            with patch.object(llm_service, "client", self.make_client(create)):
                result = llm_service.generate("prompt")

        self.assertEqual(result.status, "rate_limited")
        self.assertEqual(create.call_count, 1)

    def test_authentication_error_returns_status(self):
        create = Mock(
            side_effect=AuthenticationError(
                "bad key",
                response=openai_error_response(401),
                body=None,
            )
        )

        with patch.object(llm_service, "LLM_PROVIDER", "openai"):
            with patch.object(llm_service, "client", self.make_client(create)):
                result = llm_service.generate("prompt")

        self.assertEqual(result.status, "auth_error")

    def test_timeout_retries_once_then_succeeds(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        create = Mock(
            side_effect=[
                APITimeoutError(request=request),
                openai_success_response(" recovered "),
            ]
        )

        with patch.object(llm_service, "LLM_PROVIDER", "openai"):
            with patch.object(llm_service, "client", self.make_client(create)):
                with patch("app.services.llm_service.time.sleep") as sleep:
                    result = llm_service.generate("prompt", max_retries=1)

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.text, "recovered")
        self.assertEqual(create.call_count, 2)
        sleep.assert_called_once()


if __name__ == "__main__":
    unittest.main()
