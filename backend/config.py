"""Configuration for the LLM Council.

This project previously used OpenRouter (single API key). It now supports calling
providers directly with *individual API keys* (OpenAI, Gemini, etc.).

Model identifiers are strings in the format: "<provider>/<model>".
The "<provider>" prefix selects which API client implementation to use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class ProviderConfig:
    """How to call a provider API."""

    # One of: "openai_chat_completions", "gemini_generate_content", "anthropic_messages"
    kind: str
    api_key_env: str
    base_url: str
    extra_headers: Optional[Dict[str, str]] = None


# Provider configurations.
# - You can override base URLs via env vars if you're using a proxy/gateway.
# - "google" and "gemini" are aliases for the Gemini API.
PROVIDERS: Dict[str, ProviderConfig] = {
    "openai": ProviderConfig(
        kind="openai_chat_completions",
        api_key_env="OPENAI_API_KEY",
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    ),
    "google": ProviderConfig(
        kind="gemini_generate_content",
        api_key_env="GEMINI_API_KEY",
        base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    ),
    "gemini": ProviderConfig(
        kind="gemini_generate_content",
        api_key_env="GEMINI_API_KEY",
        base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    ),
    # Optional providers (only used if you add them to COUNCIL_MODELS and set keys):
    "anthropic": ProviderConfig(
        kind="anthropic_messages",
        api_key_env="ANTHROPIC_API_KEY",
        base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
        extra_headers={
            "anthropic-version": os.getenv("ANTHROPIC_VERSION", "2023-06-01"),
        },
    ),
    "x-ai": ProviderConfig(
        kind="openai_chat_completions",  # xAI API is OpenAI-compatible
        api_key_env="XAI_API_KEY",
        base_url=os.getenv("XAI_BASE_URL", "https://api.x.ai/v1"),
    ),
    "xai": ProviderConfig(
        kind="openai_chat_completions",
        api_key_env="XAI_API_KEY",
        base_url=os.getenv("XAI_BASE_URL", "https://api.x.ai/v1"),
    ),
    # Generic OpenAI-compatible gateway (for OSS models via Groq/Together/Fireworks/Ollama/etc.)
    # Example:
    #   OPENAI_COMPAT_BASE_URL=https://api.groq.com/openai/v1
    #   OPENAI_COMPAT_API_KEY=...
    "openai_compatible": ProviderConfig(
        kind="openai_chat_completions",
        api_key_env=os.getenv("OPENAI_COMPAT_API_KEY_ENV", "OPENAI_COMPAT_API_KEY"),
        base_url=os.getenv("OPENAI_COMPAT_BASE_URL", ""),
    ),
}


# Optional per-model overrides.
# Use this if a specific model needs a different API key env var or base URL than
# its provider default.
MODEL_OVERRIDES: Dict[str, Dict[str, object]] = {
    # "openai/gpt-4o": {"api_key_env": "OPENAI_API_KEY_WORK"},
    # "openai_compatible/llama-3.3-70b": {"base_url": "https://api.groq.com/openai/v1", "api_key_env": "GROQ_API_KEY"},
}


# Council members - list of model identifiers in the format "<provider>/<model>".
# Defaults are chosen to work with only OPENAI_API_KEY + GEMINI_API_KEY.
COUNCIL_MODELS = [
    "openai/gpt-4o-mini",
    "google/gemini-1.5-pro",
]

# Chairman model - synthesizes final response
CHAIRMAN_MODEL = "google/gemini-1.5-pro"

# Model used for conversation title generation (fast + cheap)
TITLE_MODEL = "google/gemini-1.5-flash"

# Data directory for conversation storage
DATA_DIR = "data/conversations"
