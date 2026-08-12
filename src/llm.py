"""Configurable Gemini/OpenAI chat-model factory."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from src.utils import Settings


class LLMConfigurationError(RuntimeError):
    """Raised when the selected LLM provider is not fully configured."""


class LLMFactory:
    """Create a chat model for the provider selected in environment settings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def create(self, temperature: float) -> BaseChatModel:
        """Return a fresh request-scoped model with the requested temperature."""

        provider = self.settings.ai_provider.lower().strip()
        if provider == "gemini":
            api_key = (self.settings.gemini_api_key or "").strip()
            model_name = (self.settings.gemini_model or "").strip()
            if not api_key:
                raise LLMConfigurationError("Set GEMINI_API_KEY in your .env file before chatting.")
            if not model_name:
                raise LLMConfigurationError("Set GEMINI_MODEL in your .env file before chatting.")
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=temperature,
            )
        if provider == "openai":
            if not self.settings.openai_api_key:
                raise LLMConfigurationError("Set OPENAI_API_KEY in your .env file before chatting.")
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=self.settings.openai_model,
                api_key=self.settings.openai_api_key,
                temperature=temperature,
            )
        raise LLMConfigurationError("AI_PROVIDER must be either 'gemini' or 'openai'.")

    def describe_request_error(self, error: Exception) -> str:
        """Translate common provider failures into safe, actionable chat messages."""

        if self.settings.ai_provider.lower().strip() != "gemini":
            return "The language model is unavailable. Check its configuration and try again."

        detail = str(error).lower()
        if any(token in detail for token in ("api key", "api_key", "unauthenticated", "401", "403", "permission denied")):
            return "Gemini rejected GEMINI_API_KEY. Check the key and its API permissions."
        if any(token in detail for token in ("model not found", "not found", "not supported", "unsupported model")):
            return "Gemini rejected GEMINI_MODEL. Verify the configured model name and API access."
        if any(token in detail for token in ("429", "rate limit", "resource exhausted", "quota")):
            return "Gemini rate limit or quota reached. Wait a moment, then try again."
        if any(token in detail for token in ("timeout", "timed out", "deadline exceeded", "deadline")):
            return "Gemini timed out. Please try the question again."
        return "Gemini could not complete the request. Check GEMINI_API_KEY and GEMINI_MODEL, then try again."
