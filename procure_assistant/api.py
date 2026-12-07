"""HTTP API: sign-in proxy, conversations, the streaming chat endpoint, and admin metrics."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Path as PathParam, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .agents.graph import TurnRuntime, build_graph
from .agents.prompts import (
    PROCUREMENT_AGENT_PROMPT, PROMPT_VERSION, QS_AGENT_PROMPT, ROUTER_PROMPT, SYNTHESIZER_PROMPT,
)
from .agents.registry import AGENTS, agents_for
from .auth import Identity, IdentityResolver, require_gateway
from .discovery import EurekaRegistration
from .cache import TTLCache
from .config import Settings, get_settings
from .gateway import GatewayClient, SessionExpired
from .guardrails import Guardrails, Moderator, OpenAIModerator, clean_text, redact_credentials
from .knowledge.index import KnowledgeIndex
from .knowledge.sync import KnowledgeSync
from .limits import LimitExceeded, RateLimiter, TurnBudget
from .llm import Embedder, GenerationParams, LLMError, ModelGateway, OpenAIEmbedder, OpenAIModelGateway
from .store import Store, make_title
from .telemetry import Trace, new_id, request_id_var
from .tools.base import ToolContext

logger = logging.getLogger(__name__)
audit = logging.getLogger("procure_assistant.audit")

_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self' data:; connect-src 'self'; object-src 'none'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)
_HEX_ID = r"^[a-f0-9]{8,64}$"
_MAX_MESSAGES_SHOWN = 400


def hex_id() -> Any:
    """A path parameter that must be a lower-case hex id. One instance per parameter."""
    return PathParam(pattern=_HEX_ID, max_length=64)


_UNGROUNDED_NOTICE = (
    "{count} {noun} in this answer could not be matched to the platform data read for this "
    "question. {pronoun} may be derived or rounded; verify before relying on {object}."
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: str | None = Field(default=None, max_length=64, pattern=_HEX_ID)
    agent: Literal["auto", "qs", "procurement"] = "auto"
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_output_tokens: int | None = Field(default=None, ge=1, le=100_000)

    @field_validator("message")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class FeedbackRequest(BaseModel):
    rating: Literal["up", "down"] | None = None
    comment: str = Field(default="", max_length=500)


class Services:
    """Process-wide collaborators, created once at start-up."""

    def __init__(self, settings: Settings, *, gateway: GatewayClient | None = None,
                 models: ModelGateway | None = None, store: Store | None = None,
                 knowledge: KnowledgeIndex | None = None, moderator: Moderator | None = None,
                 embedder: Embedder | None = None,
                 registration: EurekaRegistration | None = None) -> None:
        self.settings = settings
        self.registration = registration or (EurekaRegistration(settings) if settings.eureka_enabled else None)
        self.gateway = gateway or GatewayClient(settings)
        self.store = store or Store(settings.database_path)
        self.resolver = IdentityResolver(settings, self.gateway)
        self.limiter = RateLimiter(settings)
        self.graph = build_graph()
        self._models = models
        # Moderation calls the provider, so it is created only for the real provider
        # (or when a moderator is injected). A scripted model never triggers it.
        if moderator is None and models is None and settings.moderation_enabled and settings.llm_configured:
            moderator = OpenAIModerator(settings)
        self.guard = Guardrails(
            settings, prompts=(QS_AGENT_PROMPT, PROCUREMENT_AGENT_PROMPT, ROUTER_PROMPT, SYNTHESIZER_PROMPT),
            moderator=moderator,
        )
        self.route_cache: TTLCache = TTLCache(settings.router_cache_seconds, settings.cache_max_entries)
        self.tool_cache: TTLCache = TTLCache(settings.tool_cache_seconds, settings.cache_max_entries)
        if embedder is None and settings.semantic_configured:
            embedder = OpenAIEmbedder(settings)
        # The index exists only when knowledge sync is enabled (or one is injected).
        self.knowledge = knowledge or (
            KnowledgeIndex(settings.database_path, embedder=embedder,
                           min_similarity=settings.kb_semantic_min_similarity)
            if settings.kb_configured else None)
        self.sync = KnowledgeSync(settings, self.gateway, self.knowledge, guard=self.guard) if (
            self.knowledge is not None and settings.kb_configured) else None

    @property
    def models(self) -> ModelGateway | None:
        if self._models is None and self.settings.llm_configured:
            self._models = OpenAIModelGateway(self.settings)
        return self._models


def _sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n".encode()


def _window_history(messages: list[dict[str, Any]], settings: Settings) -> list[dict[str, str]]:
    """Most recent prior messages, bounded by count and by characters."""
    window: list[dict[str, str]] = []
    used = 0
    for message in reversed(messages[-settings.max_history_messages:] if settings.max_history_messages else []):
        content = message["content"]
        if used + len(content) > settings.max_history_chars:
            break
        used += len(content)
        window.append({"role": message["role"], "content": content})
    return list(reversed(window))


def _security_headers(settings: Settings) -> dict[str, str]:
    headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": _CSP,
        "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Resource-Policy": "same-origin",
    }
    if settings.public_origin.startswith("https://"):
        headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return headers


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()
    svc = services or Services(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await svc.store.open()
        purged = await svc.store.purge_expired(settings.conversation_retention_days,
                                               settings.trace_retention_days)
        if purged:
            logger.info("Purged %s expired conversations", purged)
        if not settings.llm_configured and svc.models is None:
            logger.warning("OPENAI_API_KEY is not set: sign-in works, chat is disabled")
        for warning in settings.security_warnings():
            logger.warning("Security review: %s", warning)
        if svc.knowledge is not None:
            await svc.knowledge.open()
        if svc.sync is not None:
            svc.sync.start()
            logger.info("Knowledge sync enabled: polling every %ss", settings.kb_sync_interval_seconds)
        elif settings.kb_enabled:
            logger.warning("KB_ENABLED is set but PLATFORM_CLIENT_ID / PLATFORM_CLIENT_SECRET are missing: sync is off")
        if svc.registration is not None:
            svc.registration.start()
        try:
            yield
        finally:
            if svc.registration is not None:
                await svc.registration.stop()
            if svc.sync is not None:
                await svc.sync.stop()
            if svc.knowledge is not None:
                await svc.knowledge.close()
            await svc.store.close()
            await svc.gateway.aclose()

    app = FastAPI(title="Procure Assistant", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.state.services = svc
    security_headers = _security_headers(settings)

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        request_id = new_id()[:16]
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        try:
            refusal = _refuse(request, settings)
            response = refusal if refusal is not None else await call_next(request)
        finally:
            request_id_var.reset(token)
        for name, value in security_headers.items():
            response.headers.setdefault(name, value)
        response.headers["X-Request-ID"] = request_id
        if request.url.path.startswith(("/api/", "/assistant/")):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # Outermost: a request for a Host this service does not serve is refused before any
    # other processing (defence against DNS rebinding to a locally bound port).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_hosts)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Field locations and reasons only: the submitted values are never echoed back.
        problems = [{"field": ".".join(str(p) for p in error.get("loc", ())[1:]), "reason": error.get("msg", "")}
                    for error in exc.errors()[:5]]
        return JSONResponse({"detail": "The request is not valid.", "problems": problems}, status_code=422)

    async def identity(request: Request) -> Identity:
        require_gateway(request, settings)
        return await svc.resolver.resolve(request)

    async def admin(request: Request, user: Identity = Depends(identity)) -> Identity:
        if not user.has_any(settings.admin_permissions):
            raise HTTPException(status_code=403, detail="Your platform account cannot view assistant metrics.")
        audit.info("admin_read user=%s path=%s", user.user_id, request.url.path)
        return user

    api = APIRouter(prefix="/assistant")

    @api.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "llm_configured": svc.models is not None}

    @api.get("/config")
    async def config(user: Identity = Depends(identity)) -> dict[str, Any]:
        allowed = {spec.id for spec in agents_for(user, settings)}
        usage = await svc.store.usage_today(user.user_id)
        return {
            "user": {"name": user.name},
            "is_admin": user.has_any(settings.admin_permissions),
            "llm_configured": svc.models is not None,
            "agents": [
                {"id": spec.id, "name": spec.name, "description": spec.description,
                 "available": spec.id in allowed, "examples": spec.examples}
                for spec in AGENTS.values()
            ],
            "params": {
                "temperature": {"default": settings.default_temperature, "min": 0.0,
                                "max": settings.max_temperature, "step": 0.05},
                "top_p": {"default": settings.default_top_p, "min": 0.05, "max": 1.0, "step": 0.05},
                "max_output_tokens": {"default": settings.default_max_output_tokens,
                                      "min": settings.min_max_output_tokens,
                                      "max": settings.max_max_output_tokens, "step": 100},
            },
            "limits": {
                "max_prompt_chars": settings.max_prompt_chars,
                "per_minute": settings.rate_limit_per_minute,
                "per_day": settings.rate_limit_per_day,
                "daily_token_budget": settings.daily_token_budget_per_user,
            },
            "usage": {"tokens_today": usage["tokens"], "turns_today": usage["turns"]},
            "knowledge": await _knowledge_summary(svc),
        }

    @api.get("/conversations")
    async def list_conversations(user: Identity = Depends(identity)) -> dict[str, Any]:
        return {"conversations": await svc.store.list_conversations(user.user_id)}

    @api.get("/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str = hex_id(), user: Identity = Depends(identity)) -> dict[str, Any]:
        conversation = await svc.store.get_conversation(user.user_id, conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        messages = await svc.store.list_messages(conversation_id, last=_MAX_MESSAGES_SHOWN)
        return {
            "id": conversation["id"], "title": conversation["title"],
            "project": conversation["context"].get("project"),
            "messages": messages,
        }

    @api.patch("/conversations/{conversation_id}")
    async def rename_conversation(body: RenameRequest, conversation_id: str = hex_id(),
                                  user: Identity = Depends(identity)) -> dict[str, Any]:
        title = " ".join(clean_text(body.title).split())
        if not title or not await svc.store.rename_conversation(user.user_id, conversation_id, title):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"id": conversation_id, "title": title}

    @api.delete("/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str = hex_id(), user: Identity = Depends(identity)) -> dict[str, Any]:
        if not await svc.store.delete_conversation(user.user_id, conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"deleted": True}

    @api.post("/messages/{message_id}/feedback")
    async def feedback(body: FeedbackRequest, message_id: str = hex_id(),
                       user: Identity = Depends(identity)) -> dict[str, Any]:
        comment, _ = redact_credentials(" ".join(clean_text(body.comment).split()))
        if not await svc.store.set_feedback(user.user_id, message_id, body.rating, comment):
            raise HTTPException(status_code=404, detail="Message not found.")
        return {"message_id": message_id, "rating": body.rating}

    @api.post("/chat")
    async def chat(body: ChatRequest, request: Request, user: Identity = Depends(identity)):
        if len(body.message) > settings.max_prompt_chars:
            raise HTTPException(
                status_code=413,
                detail=f"Your message is longer than the {settings.max_prompt_chars}-character limit.",
            )
        trace = Trace(trace_id=request.state.request_id)

        models = svc.models
        if models is None:
            raise HTTPException(
                status_code=503,
                detail="The assistant is not configured yet: the language model key is missing.",
            )
        allowed = [spec.id for spec in agents_for(user, settings)]
        if not allowed:
            raise HTTPException(
                status_code=403,
                detail="Your platform account does not have access to the QS or Procurement agents.",
            )
        if body.agent != "auto" and body.agent not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Your platform account does not have access to the {AGENTS[body.agent].name}.",
            )

        usage = await svc.store.usage_today(user.user_id)
        if usage["turns"] >= settings.rate_limit_per_day:
            raise HTTPException(status_code=429, detail="You have reached today's question limit.")
        if settings.daily_token_budget_per_user and usage["tokens"] >= settings.daily_token_budget_per_user:
            raise HTTPException(status_code=429, detail="You have used today's assistant allowance.")

        conversation: dict[str, Any] | None = None
        if body.conversation_id:
            conversation = await svc.store.get_conversation(user.user_id, body.conversation_id)
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found.")
        elif await svc.store.count_conversations(user.user_id) >= settings.max_conversations_per_user:
            raise HTTPException(
                status_code=409,
                detail="You have reached the conversation limit. Delete an old conversation to start a new one.",
            )

        try:
            svc.limiter.acquire(user.user_id)
        except LimitExceeded as exc:
            headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
            raise HTTPException(status_code=429, detail=exc.message, headers=headers) from exc

        # From here the concurrency slot is held: every exit must release it.
        try:
            # Input checks run behind the rate limiter (so they cannot be used to load
            # the service) and before anything is stored or sent to a model.
            verdict = svc.guard.check_input(body.message)
            if not verdict.allowed:
                await _record_blocked(svc, user, trace, f"input_{verdict.code}", {f"input.{verdict.code}": 1})
                raise HTTPException(status_code=400, detail=verdict.message)
            body.message = verdict.text
            trace.guard("input", {flag: 1 for flag in verdict.flags})
            with trace.span("guardrail", "moderation") as span:
                categories = await svc.guard.moderate(body.message)
                span.set(flagged=bool(categories) or None, enabled=svc.guard.moderator is not None)
            if categories:
                await _record_blocked(svc, user, trace, "input_moderation", {"input.moderation_blocked": 1})
                raise HTTPException(
                    status_code=400,
                    detail="This message was flagged by the content safety check and was not processed.",
                )
            if conversation is None:
                conversation = await svc.store.create_conversation(user.user_id, make_title(body.message))
                conversation["context"] = {}
                prior, created = [], True
            else:
                # Only the window the model will see: a long conversation stays cheap.
                prior = await svc.store.list_messages(conversation["id"], last=settings.max_history_messages)
                created = False
            user_message = await svc.store.add_message(conversation["id"], "user", body.message)
        except BaseException:
            svc.limiter.release(user.user_id)
            raise

        params = GenerationParams.resolve(
            settings, temperature=body.temperature, top_p=body.top_p,
            max_output_tokens=body.max_output_tokens,
        )
        return StreamingResponse(
            _run_turn(svc, user, conversation, created, user_message, prior, body, params,
                      allowed, models, request, trace),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    # ── Admin: usage metrics and traces (counts and timings, never content) ──
    @api.get("/admin/metrics")
    async def admin_metrics(days: int = Query(default=7, ge=1, le=90), _: Identity = Depends(admin)) -> dict[str, Any]:
        metrics = await svc.store.metrics(days)
        metrics["caches"] = {"routing": svc.route_cache.stats(), "tool_reads": svc.tool_cache.stats()}
        metrics["knowledge"] = await _knowledge_summary(svc)
        metrics["security_warnings"] = settings.security_warnings()
        metrics["prompt_version"] = PROMPT_VERSION
        return metrics

    @api.get("/admin/traces")
    async def admin_traces(limit: int = Query(default=50, ge=1, le=200),
                           status: Literal["ok", "error", "stopped", "blocked"] | None = None,
                           _: Identity = Depends(admin)) -> dict[str, Any]:
        return {"traces": await svc.store.list_traces(limit=limit, status=status)}

    @api.get("/admin/traces/{trace_id}")
    async def admin_trace(trace_id: str = hex_id(), _: Identity = Depends(admin)) -> dict[str, Any]:
        trace = await svc.store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="Trace not found.")
        return trace

    @api.get("/admin/feedback")
    async def admin_feedback(rating: Literal["up", "down"] | None = None,
                             limit: int = Query(default=50, ge=1, le=200),
                             _: Identity = Depends(admin)) -> dict[str, Any]:
        return {"feedback": await svc.store.list_feedback(rating=rating, limit=limit)}

    app.include_router(api)
    return app


def _refuse(request: Request, settings: Settings) -> JSONResponse | None:
    """Checks every request must pass before it reaches a route."""
    if request.method not in _UNSAFE_METHODS:
        return None
    # State-changing requests must come from this application's own origin.
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") not in settings.allowed_origins:
        return JSONResponse({"detail": "Origin not allowed."}, status_code=403)
    if request.headers.get("sec-fetch-site", "").lower() == "cross-site":
        return JSONResponse({"detail": "Cross-site requests are not allowed."}, status_code=403)
    # A declared length is required, so an oversized body is refused before it is read.
    length = request.headers.get("content-length")
    if length is None:
        if request.headers.get("transfer-encoding"):
            return JSONResponse({"detail": "A Content-Length header is required."}, status_code=411)
    elif not length.isdigit() or int(length) > settings.max_request_body_bytes:
        return JSONResponse({"detail": "The request is too large."}, status_code=413)
    return None


async def _record_blocked(svc: Services, user: Identity, trace: Trace, code: str,
                          events: dict[str, int]) -> None:
    """Keep a count of refused prompts. The prompt itself is never stored."""
    try:
        await svc.store.record_trace(
            trace_id=trace.trace_id, user_id=user.user_id, conversation_id=None, message_id=None,
            status="blocked", code=code, agents=[], duration_ms=0, spans_json=trace.spans_json(),
            guardrails={**dict(trace.guardrails), **events}, prompt_version=PROMPT_VERSION,
        )
    except Exception:
        logger.exception("Failed to record a blocked prompt")
    logger.info("turn user=%s status=blocked code=%s", user.user_id, code)


def _notice_for(grounding: dict[str, Any]) -> dict[str, Any]:
    count = grounding["unverified_count"]
    plural = count != 1
    return {
        "code": "ungrounded_figures", "figures": grounding["unverified"],
        "message": _UNGROUNDED_NOTICE.format(
            count=count, noun="figures" if plural else "figure",
            pronoun="They" if plural else "It", object="them" if plural else "it"),
    }


async def _run_turn(
    svc: Services, user: Identity, conversation: dict[str, Any], created: bool,
    user_message: dict[str, Any], prior: list[dict[str, Any]], body: ChatRequest,
    params: GenerationParams, allowed: list[str], models: ModelGateway, request: Request,
    trace: Trace,
) -> AsyncIterator[bytes]:
    """Run one turn, streaming events as they happen. Always settles accounting."""
    settings = svc.settings
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    started = time.monotonic()
    budget = TurnBudget(max_tool_calls=settings.max_tool_calls_per_turn)
    answer_parts: list[str] = []
    steps: dict[str, dict[str, Any]] = {}
    notices: list[dict[str, Any]] = []
    route: dict[str, Any] = {"agents": [], "reason": ""}
    context = dict(conversation.get("context") or {})
    history = _window_history(prior, settings)

    async def emit(event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "token":
            answer_parts.append(event["text"])
        elif kind == "answer_reset":
            answer_parts.clear()
        elif kind == "route":
            route.update(agents=event["agents"], reason=event["reason"])
        elif kind == "tool_start":
            steps[event["id"]] = {"agent": event["agent"], "tool": event["tool"],
                                  "label": event["label"], "ok": None}
        elif kind == "tool_end" and event["id"] in steps:
            steps[event["id"]].update(ok=event["ok"], ms=event["ms"], source=event.get("source"))
        await queue.put(event)

    runtime = TurnRuntime(
        settings=settings, models=models,
        tools=ToolContext(svc.gateway, user.creds, settings, knowledge=svc.knowledge),
        params=params, budget=budget, emit=emit, allowed_agents=allowed,
        forced_agent=None if body.agent == "auto" else body.agent, context=context,
        user_id=user.user_id, trace=trace, guard=svc.guard,
        route_cache=svc.route_cache, tool_cache=svc.tool_cache,
    )
    outcome: dict[str, Any] = {"status": "ok", "error": None, "code": None}

    async def check_answer() -> None:
        """Output guardrails, applied to the complete answer before the turn is settled."""
        answer = "".join(answer_parts).strip()
        if not answer:
            return
        with trace.span("guardrail", "output") as span:
            evidence = [*runtime.evidence, body.message, *(m["content"] for m in history)]
            verdict = svc.guard.check_output(answer, evidence)
            trace.guard("output", verdict.events)
            if verdict.changed:
                await emit({"type": "answer_reset"})
                await emit({"type": "token", "text": verdict.text})
            grounding = verdict.grounding
            if grounding:
                span.set(figures_checked=grounding["checked"],
                         figures_unverified=grounding["unverified_count"] or None)
                if grounding["unverified_count"]:
                    notice = _notice_for(grounding)
                    notices.append(notice)
                    await emit({"type": "notice", **notice})

    async def work() -> None:
        try:
            async with asyncio.timeout(settings.turn_timeout_seconds):
                await svc.graph.ainvoke(
                    {"query": body.message, "history": history, "results": []},
                    config={"configurable": {"runtime": runtime}, "recursion_limit": 12},
                )
                await check_answer()
        except SessionExpired as exc:
            outcome.update(status="error", error=exc.user_message, code="session_expired")
        except TimeoutError:
            outcome.update(status="error", code="timeout",
                           error="This question took too long to answer. Please try a narrower question.")
        except LLMError as exc:
            outcome.update(status="error", error=str(exc), code="llm_unavailable")
        except asyncio.CancelledError:
            outcome.update(status="stopped")
            raise
        except Exception:
            logger.exception("Turn failed")
            outcome.update(status="error", code="internal",
                           error="Something went wrong while answering. Please try again.")
        finally:
            await queue.put(None)

    task = asyncio.create_task(work())
    try:
        yield _sse({"type": "meta", "conversation_id": conversation["id"],
                    "title": conversation["title"], "created": created,
                    "user_message_id": user_message["id"], "trace_id": trace.trace_id,
                    "params": {"temperature": params.temperature, "top_p": params.top_p,
                               "max_output_tokens": params.max_output_tokens}})
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    break
                yield b": keep-alive\n\n"
                continue
            if event is None:
                break
            yield _sse(event)
    finally:
        if not task.done():
            task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        final = await asyncio.shield(_settle(
            svc, user, conversation, runtime, budget, route, steps, notices,
            "".join(answer_parts).strip(), outcome, params, started,
        ))
    if outcome["status"] == "error":
        yield _sse({"type": "error", "message": outcome["error"], "code": outcome["code"]})
    yield _sse({"type": "done", **final})


async def _settle(
    svc: Services, user: Identity, conversation: dict[str, Any], runtime: TurnRuntime,
    budget: TurnBudget, route: dict[str, Any], steps: dict[str, dict[str, Any]],
    notices: list[dict[str, Any]], answer: str, outcome: dict[str, Any],
    params: GenerationParams, started: float,
) -> dict[str, Any]:
    """Persist the answer, the conversation memory, the usage record and the trace."""
    duration_ms = int((time.monotonic() - started) * 1000)
    svc.limiter.release(user.user_id)
    trace = runtime.trace
    if outcome["status"] != "ok" and answer:
        # A turn that did not finish never reached the output checks: apply the
        # redaction part now so a partial answer is not stored unexamined.
        answer = svc.guard.check_output(answer, ()).text
    meta = {
        "status": outcome["status"],
        "agents": route["agents"],
        "route_reason": route["reason"],
        "steps": list(steps.values()),
        "sources": _unique_sources(runtime.sources),
        "notices": notices,
        "usage": {"input_tokens": budget.input_tokens, "output_tokens": budget.output_tokens,
                  "cached_tokens": budget.cached_tokens,
                  "llm_calls": budget.llm_calls, "tool_calls": budget.tool_calls,
                  "duration_ms": duration_ms},
        "params": {"temperature": params.temperature, "top_p": params.top_p,
                   "max_output_tokens": params.max_output_tokens},
        "prompt_version": PROMPT_VERSION,
        "trace_id": trace.trace_id,
    }
    message = None
    # Each record is written on its own. Usage comes first: a turn whose conversation
    # was deleted while it ran has still spent tokens and must count against the budget.
    try:
        await svc.store.record_usage(
            user_id=user.user_id, conversation_id=conversation["id"],
            model=",".join(sorted(budget.models)) or runtime.models.agent_model,
            agents=route["agents"], input_tokens=budget.input_tokens,
            output_tokens=budget.output_tokens, llm_calls=budget.llm_calls,
            tool_calls=budget.tool_calls, duration_ms=duration_ms, status=outcome["status"],
            cached_tokens=budget.cached_tokens,
        )
    except Exception:
        logger.exception("Failed to record usage")
    try:
        if answer:
            message = await svc.store.add_message(conversation["id"], "assistant", answer, meta)
        if runtime.context != (conversation.get("context") or {}):
            await svc.store.set_context(user.user_id, conversation["id"], runtime.context)
    except Exception:
        logger.warning("The answer was not saved (the conversation may have been deleted)")
    try:
        await svc.store.record_trace(
            trace_id=trace.trace_id, user_id=user.user_id, conversation_id=conversation["id"],
            message_id=message["id"] if message else None, status=outcome["status"],
            code=outcome["code"], agents=route["agents"], duration_ms=duration_ms,
            input_tokens=budget.input_tokens, output_tokens=budget.output_tokens,
            cached_tokens=budget.cached_tokens, llm_calls=budget.llm_calls,
            tool_calls=budget.tool_calls, spans_json=trace.spans_json(),
            guardrails=dict(trace.guardrails), prompt_version=PROMPT_VERSION,
        )
    except Exception:
        logger.exception("Failed to record trace")
    logger.info(
        "turn trace=%s user=%s conversation=%s status=%s agents=%s llm_calls=%s tool_calls=%s "
        "tokens=%s cached=%s guardrails=%s ms=%s",
        trace.trace_id, user.user_id, conversation["id"], outcome["status"], ",".join(route["agents"]),
        budget.llm_calls, budget.tool_calls, budget.total_tokens, budget.cached_tokens,
        sum(trace.guardrails.values()), duration_ms,
    )
    return {"message_id": message["id"] if message else None, "meta": meta,
            "project": runtime.context.get("project")}


async def _knowledge_summary(svc: Services) -> dict[str, Any]:
    """What the UI shows about the cross-project index. Counts only, no record data."""
    if svc.knowledge is None:
        return {"enabled": False}
    status = await svc.knowledge.status()
    return {"enabled": True, "syncing": svc.sync is not None,
            "semantic": status.get("semantic", False), "vectors": status.get("vectors", 0),
            "projects_indexed": status["projects_indexed"], "projects_known": status["projects_known"],
            "last_cycle_at": status.get("last_cycle_at"), "last_cycle_status": status.get("last_cycle_status")}


def _unique_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    unique = []
    for source in sources:
        key = (source["agent"], source["label"])
        if key not in seen:
            seen.add(key)
            unique.append(source)
    return unique
