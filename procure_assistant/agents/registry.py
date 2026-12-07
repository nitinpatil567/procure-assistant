"""Agent registry: what each agent is for, what it may call, and who may use it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..config import Settings
from ..tools import common, procurement, qs
from ..tools.knowledge import make_knowledge_tools
from ..tools.base import ToolSpec
from .prompts import PROCUREMENT_AGENT_PROMPT, QS_AGENT_PROMPT

if TYPE_CHECKING:
    from ..auth import Identity


@dataclass(frozen=True)
class AgentSpec:
    id: str
    name: str
    description: str
    prompt: str
    tools: tuple[ToolSpec, ...]
    examples: tuple[str, ...]
    tool_map: dict[str, ToolSpec] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate tool names in agent '{self.id}'")
        object.__setattr__(self, "tool_map", {tool.name: tool for tool in self.tools})


QS_AGENT = AgentSpec(
    id="qs",
    name="QS Agent",
    description="Project details, inputs, headcount, eCatalog and estimation.",
    prompt=QS_AGENT_PROMPT,
    tools=(
        common.SEARCH_PROJECTS, common.GET_PROJECT, qs.GET_HEADCOUNT, qs.GET_ROOM_HEADCOUNT,
        qs.LIST_ESTIMATION_REVISIONS, qs.GET_ESTIMATION_SUMMARY, qs.GET_PROJECT_INPUTS,
        common.LIST_MATERIAL_CATEGORIES, qs.GET_CATALOG_SELECTION, qs.SEARCH_SKUS, qs.GET_SKU,
        # The QS agent may search project cards only; procurement records are not in its scope.
        *make_knowledge_tools(("shared",)),
    ),
    examples=(
        "What is the estimation total for the published revision?",
        "Show the estimation breakdown by floor.",
        "Which revisions are awaiting approval?",
        "What is the headcount and carpet area?",
    ),
)

PROCUREMENT_AGENT = AgentSpec(
    id="procurement",
    name="Procurement Agent",
    description="BOQ, packages, sourcing events, purchase requisitions and SAP status.",
    prompt=PROCUREMENT_AGENT_PROMPT,
    tools=(
        common.SEARCH_PROJECTS, common.GET_PROJECT, procurement.GET_BOQ_SUMMARY,
        procurement.GET_BOQ_ITEMS, procurement.LIST_PACKAGES,
        procurement.LIST_PURCHASE_REQUISITIONS, procurement.GET_PACKAGE,
        procurement.GET_PACKAGE_OVERVIEW, procurement.GET_ACTUAL_COGS, procurement.LIST_EVENTS,
        procurement.GET_EVENT, procurement.GET_SAP_SYNC_STATUS, common.LIST_MATERIAL_CATEGORIES,
        *make_knowledge_tools(("shared", "procurement")),
    ),
    examples=(
        "Which PRs are still awaiting approval?",
        "How much of the BOQ is not yet packaged?",
        "Which packages have a SAP PO number?",
        "Are there any SAP sync errors on the BOQ?",
    ),
)

AGENTS: dict[str, AgentSpec] = {QS_AGENT.id: QS_AGENT, PROCUREMENT_AGENT.id: PROCUREMENT_AGENT}


def agents_for(user: "Identity", settings: Settings) -> list[AgentSpec]:
    """Agents this user may use, decided from their platform permission slugs."""
    allowed: list[AgentSpec] = []
    if user.has_any(settings.qs_agent_permissions):
        allowed.append(QS_AGENT)
    if user.has_any(settings.procurement_agent_permissions):
        allowed.append(PROCUREMENT_AGENT)
    return allowed
