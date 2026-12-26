"""Chat models for graph mode, built from the engine's provider documents.

Graph mode uses LangChain's ``ChatOpenAI`` against the same DB-managed
providers as the classic pipeline. Only providers that speak the OpenAI
Chat Completions format with bearer auth are usable here; others are skipped
with a recorded reason instead of being silently replaced.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.core.errors import BadRequestError


async def build_chat_models(project: Dict[str, Any]) -> List[BaseChatModel]:
    """Ordered chat models for a project: pinned provider, else the default chain."""
    from langchain_openai import ChatOpenAI

    from app.agent.gemini import GeminiChatOpenAI
    from app.services_llm_providers import (
        resolve_providers_for_project,
        to_runtime_config,
    )
    from llm.litellm_provider import to_openai_compatible

    llm_config = project.get("llm_config") or {}
    model_override = (llm_config.get("model_override") or "").strip() or None
    docs = await resolve_providers_for_project(project)

    models: List[BaseChatModel] = []
    skipped: List[str] = []
    for doc in docs:
        config = to_runtime_config(doc, model_override=model_override)
        label = doc.get("name") or config.get("provider_id") or config.get("provider")
        api_format = str(config.get("api_format") or "chat-completions")
        auth_type = str(config.get("auth_type") or "bearer").lower()
        if api_format != "chat-completions":
            skipped.append(f"{label}: api_format={api_format} is not supported in graph mode")
            continue
        if auth_type not in {"bearer", ""}:
            skipped.append(f"{label}: auth_type={auth_type} is not supported in graph mode")
            continue
        api_key = (config.get("api_key") or "").strip()
        if not api_key:
            skipped.append(f"{label}: no API key configured")
            continue
        model_id, base_url = to_openai_compatible(
            str(config.get("provider") or ""),
            str(config.get("model") or ""),
            str(config.get("base_url") or ""),
        )
        kwargs: Dict[str, Any] = {
            "model": model_id,
            "api_key": api_key,
            "temperature": float(llm_config.get("temperature", config.get("temperature", 0.4))),
            "timeout": float(config.get("timeout_seconds") or 60),
            "max_retries": 1,
        }
        if base_url:
            kwargs["base_url"] = base_url
        is_gemini = str(config.get("provider") or "").lower() == "gemini"
        models.append((GeminiChatOpenAI if is_gemini else ChatOpenAI)(**kwargs))

    if not models:
        detail = "; ".join(skipped) if skipped else "no active LLM provider is configured"
        raise BadRequestError(
            f"Graph mode needs an OpenAI-compatible provider: {detail}",
            code="graph_mode_no_provider",
        )
    return models


def bind_models(models: Sequence[BaseChatModel], tools: Sequence[Any]) -> Runnable:
    """Bind tools on every model, then chain them as fallbacks.

    Tools must be bound per model first: the fallback wrapper is a plain
    Runnable and has no ``bind_tools`` of its own.
    """
    bound = [model.bind_tools(list(tools)) if tools else model for model in models]
    return bound[0] if len(bound) == 1 else bound[0].with_fallbacks(bound[1:])
