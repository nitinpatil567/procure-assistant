"""Orchestration graph: route → specialist agent(s) → synthesise.

    START → orchestrator ──Send──▶ agent (qs)          ─┐
                         └─Send──▶ agent (procurement) ─┴▶ synthesizer → END

The orchestrator dispatches one or both agents in parallel. Each agent runs a bounded
model ⇄ tool loop. The synthesizer merges two answers; with a single agent its answer
is streamed straight to the user and no further model call is made.

All per-turn collaborators (model gateway, platform session, budgets, event sink) travel in
`TurnRuntime`, passed through the graph config, so the graph itself is stateless and
is compiled once.
"""

from __future__ import annotations

import asyncio
import json
import logging
import operator
import time
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Awaitable, Callable, TypedDict

from langchain_core.messages import (
    AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from pydantic import ValidationError

from ..cache import TTLCache, cache_key
from ..config import Settings
from ..gateway import GatewayError, SessionExpired
from ..guardrails import Guardrails
from ..limits import TurnBudget
from ..llm import GenerationParams, LLMError, ModelGateway, usage_of
from ..telemetry import Span, Trace
from ..tools.base import ToolContext, ToolSpec, error_result, render_result
from .prompts import (
    FINAL_ITERATION_NOTICE, PROMPT_VERSION, ROUTER_PROMPT, SYNTHESIZER_PROMPT, context_block,
)
from .registry import AGENTS, AgentSpec

logger = logging.getLogger(__name__)

Emit = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class TurnRuntime:
    settings: Settings
    models: ModelGateway
    tools: ToolContext
    params: GenerationParams
    budget: TurnBudget
    emit: Emit
    #: Agents this user may use, in registry order.
    allowed_agents: list[str]
    #: Agent explicitly chosen in the UI, if any.
    forced_agent: str | None = None
    #: Conversation memory (current project); updated in place as tools resolve it.
    context: dict[str, Any] = field(default_factory=dict)
    #: When a single agent runs, its answer tokens are streamed to the user directly.
    streaming_agent: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    #: Who is asking. Part of every cross-turn cache key, so reads are never shared.
    user_id: str = ""
    trace: Trace = field(default_factory=Trace)
    guard: Guardrails | None = None
    route_cache: TTLCache | None = None
    tool_cache: TTLCache | None = None
    #: Rendered tool results of this turn: what the answer's figures are checked against.
    evidence: list[str] = field(default_factory=list)
    _tool_cache: dict[str, str] = field(default_factory=dict)


class TurnState(TypedDict, total=False):
    query: str
    history: list[dict[str, str]]
    route: list[str]
    route_reason: str
    results: Annotated[list[dict[str, Any]], operator.add]
    answer: str


class AgentInput(TypedDict):
    agent_id: str
    query: str
    history: list[dict[str, str]]


def _runtime(config: RunnableConfig) -> TurnRuntime:
    return config["configurable"]["runtime"]


def _history_messages(history: list[dict[str, str]]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for item in history:
        if item.get("role") == "user":
            out.append(HumanMessage(content=item.get("content", "")))
        elif item.get("role") == "assistant":
            out.append(AIMessage(content=item.get("content", "")))
    return out


def _text(content: Any) -> str:
    """Model content may be a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


# ── Orchestrator ─────────────────────────────────────────────────────────────

async def orchestrator_node(state: TurnState, config: RunnableConfig) -> Command:
    rt = _runtime(config)
    allowed = rt.allowed_agents
    reason: str

    # Deterministic routing wherever the answer is already known: no model call.
    with rt.trace.span("route", "orchestrator") as span:
        if rt.forced_agent and rt.forced_agent in allowed:
            route, reason, method = [rt.forced_agent], "Selected by the user.", "user"
        elif len(allowed) == 1:
            route, reason, method = [allowed[0]], "The only agent available to this account.", "single"
        else:
            route, reason, method = await _llm_route(state, rt, span)
        span.set(method=method, agents=",".join(route))

    rt.streaming_agent = route[0] if len(route) == 1 else None
    await rt.emit({"type": "route", "agents": route, "reason": reason})
    sends = [
        Send("agent", {"agent_id": agent_id, "query": state["query"], "history": state.get("history", [])})
        for agent_id in route
    ]
    return Command(goto=sends, update={"route": route, "route_reason": reason})


async def _llm_route(state: TurnState, rt: TurnRuntime, span: Span) -> tuple[list[str], str, str]:
    allowed = rt.allowed_agents
    recent = state.get("history", [])[-4:]
    # The decision depends only on the question, the recent turns, whether a project is
    # already in context and which agents are available: all of it is in the key.
    key = cache_key("route", PROMPT_VERSION, getattr(rt.models, "router_model", ""), allowed,
                    bool((rt.context.get("project") or {}).get("id")), recent,
                    " ".join(state["query"].lower().split()))
    if rt.route_cache is not None:
        cached = rt.route_cache.get(key)
        if cached is not None:
            return list(cached[0]), cached[1], "cache"
    messages: list[BaseMessage] = [
        SystemMessage(content=ROUTER_PROMPT),
        SystemMessage(content=f"AVAILABLE: {', '.join(allowed)}\n{context_block(rt.context)}"),
        *_history_messages(recent),
        HumanMessage(content=state["query"]),
    ]
    try:
        decision, usage = await rt.models.route(messages)
    except LLMError:
        # Routing is an optimisation, not a dependency: fall back to every allowed agent.
        logger.warning("Routing failed; dispatching all available agents")
        return list(allowed), "Routing was unavailable; consulted every available agent.", "fallback"
    rt.budget.add_llm_usage(usage.model, usage.input_tokens, usage.output_tokens, usage.cached_tokens)
    span.set(model=usage.model, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
    chosen = [a for a in dict.fromkeys(decision.agents) if a in allowed]
    if not chosen:
        chosen = [allowed[0]]
    reason = decision.reasoning.strip()[:240]
    if rt.route_cache is not None:
        rt.route_cache.put(key, (chosen, reason))
    return chosen, reason, "model"


# ── Specialist agent ─────────────────────────────────────────────────────────

async def agent_node(state: AgentInput, config: RunnableConfig) -> dict[str, Any]:
    rt = _runtime(config)
    spec = AGENTS[state["agent_id"]]
    await rt.emit({"type": "agent_start", "agent": spec.id, "name": spec.name})
    try:
        answer = await _run_agent(spec, state, rt)
        status = "ok"
    except SessionExpired:
        raise
    except LLMError as exc:
        answer, status = f"The {spec.name} could not complete this request: {exc}", "error"
    await rt.emit({"type": "agent_end", "agent": spec.id, "status": status})
    return {"results": [{"agent": spec.id, "name": spec.name, "answer": answer, "status": status}]}


async def _run_agent(spec: AgentSpec, state: AgentInput, rt: TurnRuntime) -> str:
    settings = rt.settings
    live = rt.streaming_agent == spec.id
    tool_schemas = [tool.openai_schema() for tool in spec.tools]
    messages: list[BaseMessage] = [
        SystemMessage(content=f"{spec.prompt}\n{context_block(rt.context)}"),
        *_history_messages(state.get("history", [])),
        HumanMessage(content=state["query"]),
    ]

    for iteration in range(settings.max_agent_iterations):
        final_pass = (
            iteration == settings.max_agent_iterations - 1
            or rt.budget.tool_calls >= rt.budget.max_tool_calls
        )
        if final_pass and iteration > 0:
            messages.append(SystemMessage(content=FINAL_ITERATION_NOTICE))

        full: AIMessageChunk | None = None
        streamed = False
        with rt.trace.span("llm", "agent_step", agent=spec.id, iteration=iteration) as span:
            async for chunk in rt.models.stream(messages, [] if final_pass else tool_schemas, rt.params):
                full = chunk if full is None else full + chunk
                piece = _text(chunk.content)
                if piece and live:
                    streamed = True
                    await rt.emit({"type": "token", "text": piece})
            if full is None:
                raise LLMError("The language model returned no response.")
            usage = usage_of(rt.models.agent_model, full)
            rt.budget.add_llm_usage(usage.model, usage.input_tokens, usage.output_tokens, usage.cached_tokens)
            tool_calls = [] if final_pass else list(full.tool_calls or [])
            span.set(model=usage.model, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                     cached_tokens=usage.cached_tokens or None, tool_calls=len(tool_calls) or None)

        if not tool_calls:
            return _text(full.content).strip()

        # Any text streamed before a tool call was a preamble, not the answer.
        if streamed:
            await rt.emit({"type": "answer_reset"})
        messages.append(AIMessage(content=_text(full.content), tool_calls=tool_calls))
        results = await asyncio.gather(*(_execute_tool(spec, call, rt) for call in tool_calls))
        for call, content in zip(tool_calls, results):
            messages.append(ToolMessage(content=content, tool_call_id=call["id"]))

    return ""  # unreachable: the final pass always returns


async def _execute_tool(spec: AgentSpec, call: dict[str, Any], rt: TurnRuntime) -> str:
    name = call.get("name", "")
    tool: ToolSpec | None = spec.tool_map.get(name)
    if tool is None:
        with rt.trace.span("tool", str(name)[:60] or "unknown", agent=spec.id) as span:
            span.status = "rejected"
        return error_result(f"Unknown tool '{name}'.")
    try:
        args = tool.args_model.model_validate(call.get("args") or {})
    except ValidationError as exc:
        with rt.trace.span("tool", name, agent=spec.id) as span:
            span.status = "rejected"
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:4])
        return error_result(f"Invalid arguments: {problems}")

    # The agent is part of the key: two agents may expose a tool of the same name with
    # different data scopes, and one must never be answered with the other's result.
    arg_key = json.dumps(args.model_dump(mode="json"), sort_keys=True)
    turn_key = f"{spec.id}:{name}:{arg_key}"
    # Identical calls within a turn are answered from memory: no platform call, no budget.
    if turn_key in rt._tool_cache:
        return rt._tool_cache[turn_key]

    event_id = uuid.uuid4().hex[:10]
    started = time.monotonic()

    def elapsed() -> int:
        return int((time.monotonic() - started) * 1000)

    # A read this user made moments ago is reused. Keyed by user, so never shared.
    user_key = cache_key("tool", rt.user_id, spec.id, name, arg_key)
    cached = rt.tool_cache.get(user_key) if (rt.tool_cache is not None and rt.user_id) else None
    if cached is not None:
        with rt.trace.span("tool", name, agent=spec.id, cache_hit=True):
            await rt.emit({"type": "tool_start", "id": event_id, "agent": spec.id, "tool": name,
                           "label": tool.activity})
            await _remember(spec, name, cached["content"], cached["source"], cached["project"], rt, turn_key)
            await rt.emit({"type": "tool_end", "id": event_id, "ok": True, "source": cached["source"],
                           "ms": elapsed()})
        return cached["content"]

    if not rt.budget.take_tool_call():
        return error_result("The tool-call allowance for this question is used up.")

    await rt.emit({"type": "tool_start", "id": event_id, "agent": spec.id, "tool": name,
                   "label": tool.activity})
    ok, content, source = False, "", None
    with rt.trace.span("tool", name, agent=spec.id) as span:
        try:
            output = await tool.handler(rt.tools, args)
            project = None
            if rt.guard is not None:
                # Platform record text is untrusted: scrub it before the model reads it, and
                # before a project name can reach the system prompt as context.
                data, computed = rt.guard.scrub(output.data), rt.guard.scrub(output.computed)
                output.data, output.computed = data.value, computed.value
                output.source = rt.guard.scrub_text(output.source)[:160]
                rt.trace.guard("tool", data.events + computed.events)
            if output.project and output.project.get("id"):
                project = {"id": str(output.project["id"])}
                if output.project.get("name"):
                    raw_name = str(output.project["name"])
                    project["name"] = (rt.guard.scrub_text(raw_name) if rt.guard else raw_name)[:120]
            content = render_result(output, rt.settings)
            ok, source = True, output.source
            await _remember(spec, name, content, source, project, rt, turn_key)
            if rt.tool_cache is not None and rt.user_id:
                rt.tool_cache.put(user_key, {"content": content, "source": source, "project": project})
        except SessionExpired:
            await rt.emit({"type": "tool_end", "id": event_id, "ok": False, "ms": elapsed()})
            raise
        except GatewayError as exc:
            span.status = "error"
            span.set(error=type(exc).__name__, http_status=exc.status)
            content = error_result(exc.user_message)
        except Exception:  # a defect in a tool must not take the whole turn down
            logger.exception("Tool %s failed unexpectedly", name)
            span.status = "error"
            span.set(error="unexpected")
            content = error_result("This lookup failed unexpectedly.")
    await rt.emit({"type": "tool_end", "id": event_id, "ok": ok, "source": source, "ms": elapsed()})
    return content


async def _remember(spec: AgentSpec, name: str, content: str, source: str | None,
                    project: dict[str, Any] | None, rt: TurnRuntime, turn_key: str) -> None:
    """Record a successful read: conversation context, provenance, evidence, turn cache."""
    if project:
        rt.context["project"] = project
        # A project someone is working on is worth refreshing early in the index.
        if rt.tools.knowledge is not None:
            try:
                await rt.tools.knowledge.mark_dirty(project["id"])
            except Exception:
                logger.debug("Could not flag project for refresh", exc_info=True)
    rt.sources.append({"agent": spec.id, "tool": name, "label": source})
    rt.evidence.append(content)
    rt._tool_cache[turn_key] = content


# ── Synthesizer ──────────────────────────────────────────────────────────────

async def synthesizer_node(state: TurnState, config: RunnableConfig) -> dict[str, Any]:
    rt = _runtime(config)
    order = {agent_id: index for index, agent_id in enumerate(state.get("route", []))}
    results = sorted(state.get("results", []), key=lambda r: order.get(r["agent"], 99))
    answered = [r for r in results if r.get("answer")]

    if not answered:
        answer = "I could not find an answer to that. Please try rephrasing the question."
        await rt.emit({"type": "token", "text": answer})
        return {"answer": answer}
    if len(answered) == 1:
        answer = answered[0]["answer"]
        # Already streamed live when it was the only agent dispatched.
        if rt.streaming_agent != answered[0]["agent"]:
            await rt.emit({"type": "token", "text": answer})
        return {"answer": answer}

    combined = "\n\n".join(f"[{r['name']}]\n{r['answer']}" for r in answered)
    messages = [
        SystemMessage(content=SYNTHESIZER_PROMPT),
        HumanMessage(content=f"User question:\n{state['query']}\n\nAgent answers:\n{combined}"),
    ]
    await rt.emit({"type": "synthesis_start"})
    full: AIMessageChunk | None = None
    try:
        with rt.trace.span("synthesis", "synthesizer") as span:
            async for chunk in rt.models.stream(messages, [], rt.params):
                full = chunk if full is None else full + chunk
                piece = _text(chunk.content)
                if piece:
                    await rt.emit({"type": "token", "text": piece})
            if full is not None:
                used = usage_of(rt.models.agent_model, full)
                span.set(model=used.model, input_tokens=used.input_tokens, output_tokens=used.output_tokens)
    except LLMError:
        full = None
    if full is None or not _text(full.content).strip():
        # Degrade gracefully: present both answers verbatim rather than fail the turn.
        answer = "\n\n".join(f"**{r['name']}**\n\n{r['answer']}" for r in answered)
        await rt.emit({"type": "answer_reset"})
        await rt.emit({"type": "token", "text": answer})
        return {"answer": answer}
    usage = usage_of(rt.models.agent_model, full)
    rt.budget.add_llm_usage(usage.model, usage.input_tokens, usage.output_tokens, usage.cached_tokens)
    return {"answer": _text(full.content).strip()}


def build_graph():
    builder = StateGraph(TurnState)
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("agent", agent_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_edge(START, "orchestrator")
    builder.add_edge("agent", "synthesizer")
    builder.add_edge("synthesizer", END)
    return builder.compile()
