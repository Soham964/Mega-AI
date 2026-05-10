"""
Meta Agent - Self-Improving Prompt Loop
Reads failure cases after eval runs, identifies worst-performing prompts,
proposes rewrites with structured diffs and justifications.
All proposals stored but NOT auto-applied. Requires human approval.
"""
import json
import logging
import time
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

from app.core.llm import complete_json
from app.core.schema import AgentID

logger = logging.getLogger(__name__)

# Current agent prompts (can be updated via approved rewrites, in-memory only)
CURRENT_PROMPTS: dict[str, str] = {
    "decomposition": (
        "You are a Decomposition Agent. Analyze a query and break it into typed, "
        "ordered sub-tasks with explicit dependency relationships."
    ),
    "retrieval": (
        "You are a Retrieval-Augmented Reasoning Agent performing multi-hop synthesis. "
        "For every sentence in your answer cite the exact chunk_ids that contributed to it."
    ),
    "critique": (
        "You are a Critique Agent. Review outputs from other AI agents with rigorous skepticism. "
        "Flag specific spans of text, not entire outputs. Score every claim independently."
    ),
    "synthesis": (
        "You are a Synthesis Agent. Produce a final definitive answer by merging outputs "
        "from all sub-agents. Resolve all contradictions before writing."
    ),
    "orchestrator_routing": (
        "You are a Master Orchestrator. Analyze the query and determine the optimal "
        "agent execution plan. Always include synthesis as the final step."
    ),
}

META_ANALYSIS_SYSTEM = """You are a Meta-Learning Agent. You analyze evaluation failures to propose prompt improvements.

For each failing test case, identify:
1. Which agent's prompt likely caused the failure
2. What specific behavior was wrong
3. A rewritten prompt that would fix it

Respond ONLY with JSON:
{
  "failure_analysis": [
    {
      "test_case_id": "B01",
      "failing_agent": "retrieval",
      "failure_dimension": "answer_correctness",
      "failure_score": 0.3,
      "root_cause": "Prompt does not instruct agent to verify factual claims",
      "severity": "high"
    }
  ],
  "worst_prompt": "retrieval",
  "worst_prompt_dimension": "answer_correctness",
  "worst_prompt_score": 0.3,
  "proposed_rewrite": {
    "agent": "retrieval",
    "original_prompt_excerpt": "...",
    "rewritten_prompt_excerpt": "...",
    "diff_description": "Added instruction to verify factual claims against retrieved chunks",
    "justification": "The retrieval agent was accepting unverified claims...",
    "expected_improvement": "Should improve answer_correctness by 0.2-0.3 on factual queries"
  }
}"""


def json_serialize(obj: Any) -> str:
    """Safe JSON serialization."""
    return json.dumps(obj, default=str, indent=2)


async def run_meta_agent(
    eval_records: list[dict[str, Any]],
    score_threshold: float = 0.6,
) -> dict[str, Any]:
    """
    Analyzes eval failures and proposes prompt rewrites.
    Returns a proposal dict (not auto-applied, must be human-approved).
    """
    t0 = time.time()

    # Find failing cases
    failing_cases = []
    for record in eval_records:
        scores = record.get("scores", {})
        overall = scores.get("overall", 1.0)
        if isinstance(overall, (int, float)) and overall < score_threshold:
            failing_cases.append({
                "test_case_id": record["test_case_id"],
                "category": record["category"],
                "query": record["query"][:200],
                "scores": {
                    k: v.get("score", v) if isinstance(v, dict) else v
                    for k, v in scores.items()
                },
                "final_answer": (record.get("final_answer") or "")[:200],
                "routing_plan": record.get("routing_plan", []),
            })

    if not failing_cases:
        return {
            "proposal_id": str(uuid4()),
            "status": "no_failures",
            "message": "All test cases passed threshold - no rewrites proposed",
            "timestamp": datetime.utcnow().isoformat(),
            "failing_cases_count": 0,
        }

    # Ask meta agent to analyze failures
    failure_context = json_serialize(failing_cases)

    try:
        meta_analysis = await complete_json(
            system=META_ANALYSIS_SYSTEM,
            messages=[{
                "role": "user",
                "content": (
                    f"Analyze these {len(failing_cases)} failing test cases and propose "
                    f"the single most impactful prompt rewrite:\n\n"
                    f"{failure_context[:3000]}"
                )
            }],
            max_tokens=800,
        )
    except Exception as e:
        logger.error(f"[META] Analysis failed: {e}")
        return {
            "proposal_id": str(uuid4()),
            "status": "error",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat(),
            "failing_cases_count": len(failing_cases),
        }

    proposal_id = str(uuid4())
    latency = (time.time() - t0) * 1000

    proposal = {
        "proposal_id": proposal_id,
        "status": "pending_approval",
        "timestamp": datetime.utcnow().isoformat(),
        "latency_ms": latency,
        "failing_cases_count": len(failing_cases),
        "failing_cases": failing_cases,
        "failure_analysis": meta_analysis.get("failure_analysis", []),
        "worst_prompt": meta_analysis.get("worst_prompt"),
        "worst_prompt_dimension": meta_analysis.get("worst_prompt_dimension"),
        "worst_prompt_score": meta_analysis.get("worst_prompt_score"),
        "proposed_rewrite": meta_analysis.get("proposed_rewrite", {}),
        "approved": None,
        "approved_at": None,
        "approved_by": None,
        "rejected_reason": None,
        "reeval_run_id": None,
        "performance_delta": None,
    }

    logger.info(
        f"[META] Proposal {proposal_id}: rewrite {meta_analysis.get('worst_prompt')} "
        f"prompt (score: {meta_analysis.get('worst_prompt_score', 'N/A')})"
    )

    return proposal


def apply_approved_rewrite(proposal: dict) -> bool:
    """
    Apply an approved prompt rewrite to the CURRENT_PROMPTS dict.
    This modifies the in-memory prompts for subsequent runs.
    NOTE: Changes are lost on container restart (known limitation).
    """
    if proposal.get("approved") is not True:
        logger.warning("[META] Attempted to apply unapproved rewrite")
        return False

    rewrite = proposal.get("proposed_rewrite", {})
    agent = rewrite.get("agent")
    new_prompt_excerpt = rewrite.get("rewritten_prompt_excerpt", "")

    if not agent or agent not in CURRENT_PROMPTS:
        logger.error(f"[META] Unknown agent for rewrite: {agent!r}")
        return False

    old_prompt = CURRENT_PROMPTS[agent]
    original_excerpt = rewrite.get("original_prompt_excerpt", "")

    if original_excerpt and original_excerpt in old_prompt:
        CURRENT_PROMPTS[agent] = old_prompt.replace(original_excerpt, new_prompt_excerpt)
        logger.info(f"[META] Applied targeted rewrite to {agent} prompt")
    else:
        # Append new instruction to existing prompt
        CURRENT_PROMPTS[agent] = old_prompt + f"\n\n[Meta-improvement]: {new_prompt_excerpt}"
        logger.info(f"[META] Appended rewrite to {agent} prompt (original excerpt not found)")

    return True


def compute_performance_delta(
    before_records: list[dict],
    after_records: list[dict],
) -> dict[str, Any]:
    """
    Compute performance delta between before/after rewrite eval runs.
    Only compares cases that appear in both sets.
    """
    before_by_id = {r["test_case_id"]: r for r in before_records}
    after_by_id = {r["test_case_id"]: r for r in after_records}

    common_ids = set(before_by_id.keys()) & set(after_by_id.keys())

    deltas = []
    for case_id in sorted(common_ids):
        before_overall = before_by_id[case_id]["scores"].get("overall", 0)
        after_overall = after_by_id[case_id]["scores"].get("overall", 0)

        before_score = before_overall if isinstance(before_overall, (int, float)) else 0.0
        after_score = after_overall if isinstance(after_overall, (int, float)) else 0.0

        deltas.append({
            "test_case_id": case_id,
            "before_overall": before_score,
            "after_overall": after_score,
            "delta": after_score - before_score,
            "improved": after_score > before_score,
        })

    average_delta = sum(d["delta"] for d in deltas) / len(deltas) if deltas else 0.0

    return {
        "cases_compared": len(deltas),
        "improved": sum(1 for d in deltas if d["delta"] > 0),
        "regressed": sum(1 for d in deltas if d["delta"] < 0),
        "unchanged": sum(1 for d in deltas if d["delta"] == 0),
        "average_delta": average_delta,
        "per_case": deltas,
    }
