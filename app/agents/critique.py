"""
Critique Agent
Reviews outputs of every other agent, assigns structured confidence scores per claim,
and flags specific spans of text (not the whole output).
"""
import logging
import time
from typing import Any

from app.core.budget import ContextBudgetManager, count_tokens
from app.core.llm import complete_json
from app.core.schema import (
    AgentID,
    AgentOutput,
    Claim,
    EventType,
    LogEntry,
    SharedContext,
)

logger = logging.getLogger(__name__)

CRITIQUE_SYSTEM = """You are a Critique Agent. You review outputs from other AI agents with rigorous skepticism.

For each agent output you review:
1. Identify specific claims (sentences or phrases) - not the whole text.
2. Assign a confidence score (0.0-1.0) to each claim.
3. Flag any claim you disagree with, citing the EXACT SPAN of text and your reason.
4. Do NOT flag entire outputs - only specific claims.
5. Identify contradictions between different agents.

Output JSON:
{
  "reviewed_agents": ["decomposition", "retrieval"],
  "claim_reviews": [
    {
      "agent": "retrieval",
      "original_text": "...",
      "claim_text": "exact span being reviewed",
      "confidence": 0.85,
      "flagged": false,
      "flag_reason": null
    },
    {
      "agent": "retrieval",
      "original_text": "...",
      "claim_text": "specific span I disagree with",
      "confidence": 0.2,
      "flagged": true,
      "flag_reason": "This contradicts [source/reason]"
    }
  ],
  "inter_agent_contradictions": [
    {
      "agent_a": "decomposition",
      "claim_a": "...",
      "agent_b": "retrieval",
      "claim_b": "...",
      "contradiction_description": "..."
    }
  ],
  "overall_assessment": "...",
  "agreement_rate": 0.75
}"""


async def run_critique_agent(ctx: SharedContext) -> AgentOutput:
    """
    Critiques all prior agent outputs with per-claim confidence scoring and span-level flagging.
    """
    t0 = time.time()
    budget_mgr = ContextBudgetManager(ctx)
    budget = budget_mgr.declare_budget(AgentID.CRITIQUE, max_tokens=2000)

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.CRITIQUE,
        event_type=EventType.AGENT_START,
        data={"reviewing_agents": list(ctx.agent_outputs.keys())},
    ))

    # Assemble all prior outputs for review
    outputs_for_review = []
    for agent_id, agent_output in ctx.agent_outputs.items():
        outputs_for_review.append(
            f"=== Agent: {agent_id.upper()} ===\n{agent_output.output}\n"
            f"Claims ({len(agent_output.claims)}): "
            + " | ".join(c.text[:80] for c in agent_output.claims[:5])
        )

    review_context = "\n\n".join(outputs_for_review)
    budget_mgr.consume(AgentID.CRITIQUE, review_context)

    ok, remaining = budget_mgr.check_budget(AgentID.CRITIQUE, count_tokens(review_context))
    if not ok:
        logger.warning(f"[CRITIQUE] Budget tight, truncating review context")
        review_context = review_context[:remaining * 4]

    try:
        critique_data = await complete_json(
            system=CRITIQUE_SYSTEM,
            messages=[{
                "role": "user",
                "content": (
                    f"Original query: {ctx.original_query}\n\n"
                    f"Agent outputs to critique:\n{review_context}\n\n"
                    "Provide per-claim critique with confidence scores and specific span flagging."
                )
            }],
            max_tokens=800,
        )
    except Exception as e:
        logger.error(f"[CRITIQUE] LLM error: {e}")
        critique_data = {
            "reviewed_agents": list(ctx.agent_outputs.keys()),
            "claim_reviews": [],
            "inter_agent_contradictions": [],
            "overall_assessment": f"Critique failed: {e}",
            "agreement_rate": 1.0,
        }

    # Process claim reviews - update claims with critique confidence
    reviewed_claims: list[Claim] = []
    for review in critique_data.get("claim_reviews", []):
        agent_str = review.get("agent", "")
        try:
            agent_id = AgentID(agent_str)
        except ValueError:
            agent_id = AgentID.ORCHESTRATOR

        claim = Claim(
            text=review.get("claim_text", ""),
            confidence=review.get("confidence", 0.5),
            source_agent=agent_id,
            flagged=review.get("flagged", False),
            flag_reason=review.get("flag_reason"),
        )
        reviewed_claims.append(claim)

    # Store contradictions in context
    contradictions = critique_data.get("inter_agent_contradictions", [])
    ctx.contradictions.extend(contradictions)

    output_text = (
        f"Critique complete. Reviewed {len(critique_data.get('reviewed_agents', []))} agents.\n"
        f"Agreement rate: {critique_data.get('agreement_rate', 0):.1%}\n"
        f"Flagged claims: {sum(1 for r in reviewed_claims if r.flagged)}/{len(reviewed_claims)}\n"
        f"Contradictions found: {len(contradictions)}\n\n"
        f"Assessment: {critique_data.get('overall_assessment', '')}"
    )

    budget_mgr.consume(AgentID.CRITIQUE, output_text)
    latency = (time.time() - t0) * 1000

    output = AgentOutput(
        agent=AgentID.CRITIQUE,
        output=output_text,
        claims=reviewed_claims,
        token_count=budget.used_tokens,
        latency_ms=latency,
    )

    ctx.set_agent_output(output)
    ctx.all_claims.extend(reviewed_claims)

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.CRITIQUE,
        event_type=EventType.AGENT_END,
        latency_ms=latency,
        token_count=budget.used_tokens,
        policy_violations=budget.violations,
        data={
            "flagged_claims": sum(1 for c in reviewed_claims if c.flagged),
            "total_claims": len(reviewed_claims),
            "contradictions": len(contradictions),
            "agreement_rate": critique_data.get("agreement_rate", 1.0),
        },
    ))

    return output
