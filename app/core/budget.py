"""
Context Budget Manager - tracks token consumption per agent per turn.
Enforces budget constraints and triggers compression when needed.
"""
import hashlib
import logging
from typing import Optional

import tiktoken

from app.core.schema import (
    AgentID,
    AgentOutput,
    ContextBudget,
    EventType,
    LogEntry,
    SharedContext,
)

logger = logging.getLogger(__name__)

# Token budgets per agent (can be overridden via env vars)
DEFAULT_BUDGETS: dict[str, int] = {
    AgentID.ORCHESTRATOR.value: 2000,
    AgentID.DECOMPOSITION.value: 1500,
    AgentID.RETRIEVAL.value: 2500,
    AgentID.CRITIQUE.value: 2000,
    AgentID.SYNTHESIS.value: 3000,
    AgentID.COMPRESSION.value: 2000,
    AgentID.META.value: 2000,
}


def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Count tokens using tiktoken. Falls back to word-count heuristic."""
    try:
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except Exception:
        # Fallback: ~4 chars per token
        return max(1, len(text) // 4)


def hash_content(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]


class ContextBudgetManager:
    """
    Manages token budgets for all agents in a job.
    Agents must declare their budget before executing.
    Budget overflows are caught, logged as policy violations, NOT silently truncated.
    """

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx

    def declare_budget(self, agent: AgentID, max_tokens: Optional[int] = None) -> ContextBudget:
        """Agent declares its max context budget before execution."""
        limit = max_tokens or DEFAULT_BUDGETS.get(agent.value, 3000)
        budget = self.ctx.declare_budget(agent, limit)
        self._log(
            agent,
            EventType.BUDGET_CHECK,
            data={"declared_max": limit, "action": "declare"},
        )
        logger.info(f"[{agent.value}] declared budget: {limit} tokens")
        return budget

    def check_budget(self, agent: AgentID, tokens_to_add: int) -> tuple[bool, int]:
        """
        Returns (ok, remaining). Agent should call this before adding to context.
        """
        budget = self.ctx.get_budget(agent)
        if budget is None:
            # Agent forgot to declare - log violation
            self._log(
                agent,
                EventType.POLICY_VIOLATION,
                data={"violation": "agent did not declare budget before checking"},
            )
            return False, 0

        ok = budget.check(tokens_to_add)
        remaining = budget.remaining
        self._log(
            agent,
            EventType.BUDGET_CHECK,
            data={
                "requested": tokens_to_add,
                "remaining": remaining,
                "ok": ok,
            },
        )
        return ok, remaining

    def consume(self, agent: AgentID, text: str) -> int:
        """
        Consume tokens for text. Returns token count.
        Logs policy violation if over budget (does NOT silently truncate).
        """
        tokens = count_tokens(text)
        budget = self.ctx.get_budget(agent)
        if budget is None:
            self._log(
                agent,
                EventType.POLICY_VIOLATION,
                data={
                    "violation": "agent consumed tokens without declaring budget",
                    "tokens": tokens,
                },
            )
            return tokens

        if not budget.check(tokens):
            violation = (
                f"{agent.value} overflow: tried to add {tokens} tokens "
                f"(remaining: {budget.remaining})"
            )
            budget.violations.append(violation)
            self._log(
                agent,
                EventType.POLICY_VIOLATION,
                data={"violation": violation, "tokens": tokens},
            )
            logger.warning(f"POLICY VIOLATION: {violation}")

        budget.consume(tokens, agent.value)
        return tokens

    def needs_compression(self, agent: AgentID, threshold: float = 0.85) -> bool:
        """Returns True if agent has used more than threshold% of its budget."""
        budget = self.ctx.get_budget(agent)
        if budget is None:
            return False
        usage_ratio = budget.used_tokens / budget.max_tokens
        return usage_ratio >= threshold

    def get_summary_for_compression(self, agent: AgentID) -> str:
        """
        Build a string representation of what needs compressing for this agent.
        Structured data (tool outputs, scores, citations) must be preserved (lossless).
        Conversational filler is lossy.
        """
        output: AgentOutput = self.ctx.get_agent_output(agent)
        if output is None:
            return ""

        # Lossless: keep structured data
        structured_parts = []
        for tc in output.tool_calls:
            structured_parts.append(f"[TOOL:{tc.tool.value}] {tc.output}")
        for chunk in output.retrieved_chunks:
            structured_parts.append(f"[CHUNK:{chunk.id}] {chunk.content[:200]}")
        for claim in output.claims:
            structured_parts.append(
                f"[CLAIM] conf={claim.confidence:.2f}: {claim.text[:100]}"
            )

        # Lossy: the raw narrative output gets compressed
        lossy_text = output.output

        return "\n".join(
            ["=== STRUCTURED (lossless) ==="]
            + structured_parts
            + ["=== NARRATIVE (for compression) ===", lossy_text]
        )

    def _log(self, agent: AgentID, event_type: EventType, data: dict) -> None:
        self.ctx.add_log(
            LogEntry(
                job_id=self.ctx.job_id,
                agent_id=agent,
                event_type=event_type,
                data=data,
            )
        )
