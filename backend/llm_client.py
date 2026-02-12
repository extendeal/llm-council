"""Provider-agnostic LLM client.

This replaces the prior OpenRouter-only client with direct provider calls
using individual API keys.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import httpx

from .config import MODEL_OVERRIDES, PROVIDERS, ProviderConfig


def _split_model_id(model_id: str) -> Tuple[str, str]:
    """
    Split "<provider>/<model>" into ("<provider>", "<model>").
    """
    if "/" not in model_id:
        raise ValueError(
            f"Invalid model identifier '{model_id}'. Expected '<provider>/<model>'."
        )
    provider, model = model_id.split("/", 1)
    provider = provider.strip().lower()
    model = model.strip()
    if not provider or not model:
        raise ValueError(
            f"Invalid model identifier '{model_id}'. Expected '<provider>/<model>'."
        )
    return provider, model


def _merge_headers(
    base: Optional[Dict[str, str]], override: Optional[Dict[str, str]]
) -> Dict[str, str]:
    merged: Dict[str, str] = {}
    if base:
        merged.update(base)
    if override:
        merged.update(override)
    return merged


def _resolve_call_config(model_id: str) -> Tuple[str, str, str, str, Dict[str, str]]:
    """
    Resolve call configuration for a model id.

    Returns:
        (kind, base_url, api_key_env, provider_model, extra_headers)
    """
    provider_name, provider_model = _split_model_id(model_id)

    provider_cfg: Optional[ProviderConfig] = PROVIDERS.get(provider_name)
    if provider_cfg is None:
        raise ValueError(
            f"Unknown provider prefix '{provider_name}' in model '{model_id}'. "
            f"Known providers: {', '.join(sorted(PROVIDERS.keys()))}"
        )

    override: Dict[str, object] = MODEL_OVERRIDES.get(model_id, {})
    kind = str(override.get("kind", provider_cfg.kind))
    base_url = str(override.get("base_url", provider_cfg.base_url))
    api_key_env = str(override.get("api_key_env", provider_cfg.api_key_env))
    extra_headers = _merge_headers(
        provider_cfg.extra_headers, override.get("extra_headers")  # type: ignore[arg-type]
    )

    return kind, base_url, api_key_env, provider_model, extra_headers


def _get_api_key(api_key_env: str) -> Optional[str]:
    value = os.getenv(api_key_env)
    if not value:
        return None
    return value.strip()


def _truncate(s: str, limit: int = 2000) -> str:
    if len(s) <= limit:
        return s
    return s[: limit - 15] + "...(truncated)"


async def _query_openai_chat_completions(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    timeout: float,
    extra_headers: Dict[str, str],
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **(extra_headers or {}),
    }

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    choice0 = (data.get("choices") or [{}])[0] or {}
    msg = choice0.get("message") or {}
    content = msg.get("content")

    return {
        "content": content if content is not None else "",
        "reasoning_details": msg.get("reasoning_details"),
    }


async def _query_gemini_generate_content(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    timeout: float,
    extra_headers: Dict[str, str],
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Calls the Gemini Generative Language API `models.generateContent`.

    Docs:
      https://ai.google.dev/api/generate-content
    """
    url = f"{base_url.rstrip('/')}/models/{model}:generateContent"

    system_chunks: List[str] = []
    contents: List[Dict[str, Any]] = []
    for m in messages:
        role = (m.get("role") or "").strip().lower()
        text = m.get("content") or ""
        if not text:
            continue
        if role == "system":
            system_chunks.append(text)
            continue

        gem_role = "user" if role == "user" else "model"
        contents.append({"role": gem_role, "parts": [{"text": text}]})

    payload: Dict[str, Any] = {"contents": contents}
    if system_chunks:
        payload["systemInstruction"] = {
            "parts": [{"text": "\n\n".join(system_chunks)}]
        }

    gen_cfg: Dict[str, Any] = {}
    if temperature is not None:
        gen_cfg["temperature"] = temperature
    if max_tokens is not None:
        gen_cfg["maxOutputTokens"] = max_tokens
    if gen_cfg:
        payload["generationConfig"] = gen_cfg

    headers = {"Content-Type": "application/json", **(extra_headers or {})}

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, params={"key": api_key}, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    cand0 = (data.get("candidates") or [{}])[0] or {}
    content = (cand0.get("content") or {}) if isinstance(cand0, dict) else {}
    parts = content.get("parts") or []

    texts: List[str] = []
    for p in parts:
        if isinstance(p, dict) and isinstance(p.get("text"), str):
            texts.append(p["text"])

    return {
        "content": "".join(texts),
        "reasoning_details": None,
    }


async def _query_anthropic_messages(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    timeout: float,
    extra_headers: Dict[str, str],
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/messages"
    headers = {
        "x-api-key": api_key,
        "Content-Type": "application/json",
        **(extra_headers or {}),
    }

    system_chunks: List[str] = []
    anthropic_messages: List[Dict[str, Any]] = []
    for m in messages:
        role = (m.get("role") or "").strip().lower()
        text = m.get("content") or ""
        if not text:
            continue
        if role == "system":
            system_chunks.append(text)
            continue
        if role not in ("user", "assistant"):
            role = "user"
        anthropic_messages.append(
            {"role": role, "content": [{"type": "text", "text": text}]}
        )

    payload: Dict[str, Any] = {
        "model": model,
        "messages": anthropic_messages,
        # Anthropic requires max_tokens.
        "max_tokens": int(max_tokens if max_tokens is not None else 4096),
    }
    if system_chunks:
        payload["system"] = "\n\n".join(system_chunks)
    if temperature is not None:
        payload["temperature"] = temperature

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    content_blocks = data.get("content") or []
    texts: List[str] = []
    for block in content_blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            t = block.get("text")
            if isinstance(t, str):
                texts.append(t)

    return {
        "content": "".join(texts),
        "reasoning_details": None,
    }


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 120.0,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    Query a single model using its provider API.

    Returns:
        Dict with 'content' and optional 'reasoning_details', or None if failed.
    """
    try:
        kind, base_url, api_key_env, provider_model, extra_headers = _resolve_call_config(
            model
        )

        api_key = _get_api_key(api_key_env)
        if not api_key:
            print(
                f"Missing API key: set {api_key_env} to call model '{model}' (provider kind={kind})."
            )
            return None

        if not base_url:
            print(
                f"Missing base_url for model '{model}'. Check backend/config.py PROVIDERS / MODEL_OVERRIDES."
            )
            return None

        if kind == "openai_chat_completions":
            return await _query_openai_chat_completions(
                base_url=base_url,
                api_key=api_key,
                model=provider_model,
                messages=messages,
                timeout=timeout,
                extra_headers=extra_headers,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        if kind == "gemini_generate_content":
            return await _query_gemini_generate_content(
                base_url=base_url,
                api_key=api_key,
                model=provider_model,
                messages=messages,
                timeout=timeout,
                extra_headers=extra_headers,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        if kind == "anthropic_messages":
            return await _query_anthropic_messages(
                base_url=base_url,
                api_key=api_key,
                model=provider_model,
                messages=messages,
                timeout=timeout,
                extra_headers=extra_headers,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        print(
            f"Unsupported provider kind '{kind}' for model '{model}'. "
            "Update backend/config.py PROVIDERS or implement a new client."
        )
        return None

    except httpx.HTTPStatusError as e:
        body = ""
        try:
            body = e.response.text
        except Exception:
            body = "<unavailable>"
        print(
            f"HTTP error querying model '{model}': {e.response.status_code} {e.response.reason_phrase}; "
            f"body={_truncate(body)}"
        )
        return None
    except Exception as e:
        print(f"Error querying model '{model}': {e}")
        return None


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]],
    timeout: float = 120.0,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel.

    Returns:
        Dict mapping model identifier to response dict (or None if failed).
    """
    import asyncio

    tasks = [
        query_model(
            model,
            messages,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        for model in models
    ]
    responses = await asyncio.gather(*tasks)
    return {model: response for model, response in zip(models, responses)}

