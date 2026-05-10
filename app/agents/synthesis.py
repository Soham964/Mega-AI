"""
Synthesis Agent
Merges outputs from all sub-agents, resolves contradictions flagged by critique agent,
and produces a final answer with a provenance map linking each sentence to its source.
"""
import logging
import time

from app.core.budget import ContextBudgetManager, count_tokens
from app.core.llm import complete_json
from app.core.schema import (
    AgentID,
    AgentOutput,
    Claim,
    EventType,
    LogEntry,
    ProvenanceEntry,
    SharedContext,
)

logger = logging.getLogger(__name__)

SYNTHESIS_SYSTEM = """You are a Synthesis Agent. Your job is to produce a final, definitive answer by:
1. Merging outputs from all sub-agents (decomposition, retrieval, critique).
2. Resolving contradictions identified by the critique agent - do NOT surface them to the user.
3. Producing a provenance map: every sentence in your final answer must be linked to its source agent(s) and source chunk(s).
4. If the critique agent flagged a claim, either exclude it or note the corrected version.

Output JSON:
{
  "final_answer": "The complete, coherent answer to the original query.",
  "provenance_map": [
    {
      "sentence": "Exact sentence from final_answer",
      "source_agents": ["retrieval"],
      "source_chunk_ids": ["hop1_c1", "hop2_c1"],
      "confidence": 0.92
    }
  ],
  "contradictions_resolved": [
    {
      "contradiction": "...",
      "resolution": "...",
      "resolution_rationale": "..."
    }
  ],
  "synthesis_confidence": 0.88,
  "excluded_claims": ["claim text if excluded due to critique flagging"]
}"""


async def run_synthesis_agent(ctx: SharedContext) -> AgentOutput:
    """
    Synthesizes all agent outputs into a final answer with provenance tracking.
    """
    t0 = time.time()
    budget_mgr = ContextBudgetManager(ctx)
    budget = budget_mgr.declare_budget(AgentID.SYNTHESIS, max_tokens=3000)

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.SYNTHESIS,
        event_type=EventType.AGENT_START,
        data={"contradictions_to_resolve": len(ctx.contradictions)},
    ))

    # Assemble synthesis context
    parts = [f"ORIGINAL QUERY: {ctx.original_query}\n"]

    # Decomposition output
    decomp = ctx.get_agent_output(AgentID.DECOMPOSITION)
    if decomp:
        parts.append(f"DECOMPOSITION:\n{decomp.output[:800]}")

    # Retrieval output
    retrieval = ctx.get_agent_output(AgentID.RETRIEVAL)
    if retrieval:
        parts.append(f"RETRIEVAL:\n{retrieval.output[:1000]}")
        if retrieval.retrieved_chunks:
            chunk_refs = "\n".join(
                f"  [{c.id}] {c.content[:100]}... (url: {c.source_url or 'n/a'})"
                for c in retrieval.retrieved_chunks[:5]
            )
            parts.append(f"RETRIEVED CHUNKS:\n{chunk_refs}")

    # Critique output + flagged claims
    critique = ctx.get_agent_output(AgentID.CRITIQUE)
    if critique:
        flagged = [c for c in critique.claims if c.flagged]
        parts.append(
            f"CRITIQUE:\n{critique.output[:800]}\n"
            f"FLAGGED CLAIMS ({len(flagged)}): "
            + "; ".join(f.text[:60] for f in flagged[:5])
        )

    # Contradictions
    if ctx.contradictions:
        contradiction_text = "\n".join(
            f"- {c.get('contradiction_description', str(c))}"
            for c in ctx.contradictions[:5]
        )
        parts.append(f"CONTRADICTIONS TO RESOLVE:\n{contradiction_text}")

    synthesis_context = "\n\n".join(parts)
    budget_mgr.consume(AgentID.SYNTHESIS, synthesis_context)

    ok, remaining = budget_mgr.check_budget(AgentID.SYNTHESIS, count_tokens(synthesis_context))
    if not ok:
        logger.warning(f"[SYNTHESIS] Budget tight, truncating context")
        synthesis_context = synthesis_context[:remaining * 4]

    try:
        synthesis_data = await complete_json(
            system=SYNTHESIS_SYSTEM,
            messages=[{
                "role": "user",
                "content": synthesis_context
            }],
            max_tokens=800,
        )
    except Exception as e:
        logger.error(f"[SYNTHESIS] LLM error: {e}")
        # Fallback: use retrieval output directly
        retrieval_text = (retrieval.output if retrieval else "No information retrieved.")
        synthesis_data = {
            "final_answer": retrieval_text,
            "provenance_map": [],
            "contradictions_resolved": [],
            "synthesis_confidence": 0.5,
            "excluded_claims": [],
        }

    final_answer = synthesis_data.get("final_answer", "")
    contradictions_resolved = synthesis_data.get("contradictions_resolved", [])
    confidence = synthesis_data.get("synthesis_confidence", 0.8)

    # Build provenance map
    provenance_entries: list[ProvenanceEntry] = []
    for entry in synthesis_data.get("provenance_map", []):
        try:
            source_agents = [AgentID(a) for a in entry.get("source_agents", [])]
        except ValueError:
            source_agents = [AgentID.RETRIEVAL]

        provenance_entries.append(ProvenanceEntry(
            sentence=entry.get("sentence", ""),
            source_agent=source_agents[0] if source_agents else AgentID.RETRIEVAL,
            source_chunk_ids=entry.get("source_chunk_ids", []),
            claims=[
                Claim(
                    text=entry.get("sentence", ""),
                    confidence=entry.get("confidence", confidence),
                    source_agent=source_agents[0] if source_agents else AgentID.RETRIEVAL,
                    source_chunk_ids=entry.get("source_chunk_ids", []),
                )
            ],
        ))

    ctx.final_answer = final_answer
    ctx.provenance_map = provenance_entries

    output_text = (
        f"{final_answer}\n\n"
        f"---\n"
        f"Synthesis confidence: {confidence:.1%}\n"
        f"Contradictions resolved: {len(contradictions_resolved)}\n"
        f"Provenance entries: {len(provenance_entries)}\n"
        f"Excluded claims: {len(synthesis_data.get('excluded_claims', []))}"
    )

    budget_mgr.consume(AgentID.SYNTHESIS, output_text)
    latency = (time.time() - t0) * 1000

    # Final claims
    synthesis_claims = [
        Claim(
            text=e.sentence,
            confidence=e.claims[0].confidence if e.claims else confidence,
            source_agent=e.source_agent,
            source_chunk_ids=e.source_chunk_ids,
        )
        for e in provenance_entries
    ]

    output = AgentOutput(
        agent=AgentID.SYNTHESIS,
        output=output_text,
        claims=synthesis_claims,
        provenance=provenance_entries,
        token_count=budget.used_tokens,
        latency_ms=latency,
    )

    ctx.set_agent_output(output)
    ctx.all_claims.extend(synthesis_claims)

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.SYNTHESIS,
        event_type=EventType.AGENT_END,
        latency_ms=latency,
        token_count=budget.used_tokens,
        policy_violations=budget.violations,
        data={
            "provenance_entries": len(provenance_entries),
            "contradictions_resolved": len(contradictions_resolved),
            "confidence": confidence,
        },
    ))

    return output
