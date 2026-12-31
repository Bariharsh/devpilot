"""Per-task inference policy. Never replay a graph or tool to change provider."""

import asyncio
import os
import time

import groq
from langchain_ollama import ChatOllama

if __package__:
    from . import groq_limits, telemetry
else:
    import groq_limits, telemetry

cooldowns = {}
FALLBACK_SECONDS = 45


class FallbackTimeout(ValueError):
    """The automatic local model exhausted its time budget."""


class BudgetExceeded(ValueError):
    pass


def local_model(coding=False, schema=None, limit=1200, *, fallback=False):
    name = os.getenv("DEVPILOT_CODER_MODEL", "qwen3:8b") if coding else "llama3.2"
    return ChatOllama(
        model=name, callbacks=telemetry.callbacks("ollama", fallback=fallback),
        base_url="http://127.0.0.1:11434",
        temperature=0,
        reasoning=False,
        num_predict=limit,
        **({"format": schema} if schema else {}),
        client_kwargs={"timeout": 300, "trust_env": False},
    )


class Policy:
    def __init__(self, provider, model, log, coding=False):
        self.provider, self.model, self.log = provider, model, log
        self.coding = coding
        self.rate_limited = False
        self.automatic = model in (None, "auto")
        configured = os.getenv("DEVPILOT_TOKEN_BUDGET", "")
        self.remaining = (
            int(configured)
            if configured.isdecimal() and len(configured) <= 9
            else 24000
        )
        self.local = provider == "ollama" or (model == "auto" and coding)

    async def invoke(self, call, request, *, schema=None, limit=1200):
        agent = hasattr(request, "override")
        messages = request.messages if agent else request
        size = sum(len(str(getattr(m, "content", m))) for m in messages)
        if agent:
            size += len(str(request.system_message)) + sum(
                len(str(t.args_schema)) for t in request.tools
            )
        estimate = max(1, size // 3)
        if self.remaining < estimate + 128:
            raise BudgetExceeded(
                "Task token budget reached. Narrow the request or start another turn."
            )
        limit = min(limit, self.remaining - estimate)
        model = request.model if agent else getattr(call, "__self__", None)
        if agent and isinstance(model, ChatOllama):
            request = request.override(
                model=model.model_copy(update={"num_predict": limit})
            )
        elif agent and getattr(model, "max_tokens", None):
            request = request.override(
                model=model.model_copy(
                    update={"max_tokens": min(limit, model.max_tokens)}
                )
            )
        key = getattr(model, "model_name", None) or self.model or "default"
        if (
            self.provider == "groq"
            and self.automatic
            and cooldowns.get(key, 0) > time.monotonic()
        ):
            self.local = self.rate_limited = True
        response = None
        if not self.local or self.provider == "ollama":
            try:
                response = await groq_limits.infer(call, request)
            except groq.RateLimitError as exc:
                cooldowns[key] = time.monotonic() + (groq_limits.retry_after(exc) or 60)
                if not self.automatic:
                    raise
                self.local = self.rate_limited = True
        if response is None:
            fallback = local_model(self.coding, schema, limit, fallback=self.rate_limited)
            self.log(f"↳ Routing inference to local Ollama {fallback.model} "
                     f"(timeout {FALLBACK_SECONDS}s)")
            try:
                async with asyncio.timeout(FALLBACK_SECONDS):
                    response = (
                        await call(request.override(model=fallback))
                        if agent
                        else await fallback.ainvoke(request)
                    )
            except TimeoutError as exc:
                raise FallbackTimeout(
                    f"Groq rate limited. Ollama {fallback.model} did not answer within "
                    f"{FALLBACK_SECONDS}s. Retry later or select Ollama directly for a longer timeout."
                ) from exc
        msg = (
            response.result[-1]
            if agent and getattr(response, "result", None)
            else response
        )
        usage = getattr(msg, "usage_metadata", None) or {}
        self.remaining -= (
            usage.get("total_tokens")
            or estimate + len(str(getattr(msg, "content", ""))) // 3
        )
        return response
