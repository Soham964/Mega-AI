"""
Retrieval-Augmented Agent
Performs multi-hop reasoning across at least two retrieved chunks.
Cites which chunk contributed to which part of the answer.
"""
import logging
import time
from typing import Any

from app.core.budget import ContextBudgetManager, count_tokens
from app.core.llm import complete_json, stream_complete
from app.core.schema import (
    AgentID,
    AgentOutput,
    Claim,
    EventType,
    FailureMode,
    LogEntry,
    RetrievedChunk,
    SharedContext,
    ToolCall,
    ToolName,
)
from app.tools.tools import call_tool

logger = logging.getLogger(__name__)

RETRIEVAL_SYSTEM = """You are a Retrieval-Augmented Reasoning Agent. You MUST perform multi-hop reasoning.

Your process:
1. Use web_search to retrieve initial information (hop 1).
2. Based on what you learn, formulate a follow-up query and search again (hop 2). This MUST be a different, more specific query.
3. Synthesize both hops into a coherent answer.
4. For every sentence in your answer, explicitly cite which chunk(s) it came from.

Output JSON:
{
  "hop1_query": "...",
  "hop2_query": "...",
  "chunks_used": [
    {"chunk_id": "c1", "content": "...", "source_url": "...", "relevance": 0.9},
    {"chunk_id": "c2", "content": "...", "source_url": "...", "relevance": 0.85}
  ],
  "answer": "...",
  "citations": [
    {"sentence": "...", "chunk_ids": ["c1", "c2"], "contribution_note": "This sentence draws on ..."}
  ],
  "confidence": 0.85
}"""

FOLLOWUP_SYSTEM = """You are determining the best follow-up search query for multi-hop retrieval.
Based on the initial search results, what specific aspect needs further investigation?
Respond ONLY with a JSON: {"follow_up_query": "...", "reason": "..."}"""


async def run_retrieval_agent(ctx: SharedContext) -> AgentOutput:
    """
    Multi-hop RAG agent. Retrieves at least 2 chunks, performs multi-hop reasoning,
    cites chunk contributions per sentence.
    """
    t0 = time.time()
    budget_mgr = ContextBudgetManager(ctx)
    budget = budget_mgr.declare_budget(AgentID.RETRIEVAL, max_tokens=2500)
    tool_calls: list[ToolCall] = []
    all_chunks: list[RetrievedChunk] = []

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.RETRIEVAL,
        event_type=EventType.AGENT_START,
        data={"query": ctx.original_query},
    ))

    # ------------------------------------------------------------------ HOP 1
    hop1_query = ctx.original_query
    hop1_result, hop1_attempts = await call_tool(
        ToolName.WEB_SEARCH,
        {"query": hop1_query},
    )

    tc1 = ToolCall(
        tool=ToolName.WEB_SEARCH,
        input={"query": hop1_query},
        output=hop1_result,
        latency_ms=hop1_result.get("latency_ms"),
        retry_count=len(hop1_attempts) - 1,
        accepted=hop1_result["success"],
    )
    tool_calls.append(tc1)

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.RETRIEVAL,
        event_type=EventType.TOOL_CALL,
        latency_ms=tc1.latency_ms,
        data={"tool": "web_search", "attempt": "hop1", "success": tc1.accepted},
    ))

    if not hop1_result["success"]:
        # Handle failure: empty / timeout / malformed
        failure_mode = hop1_result.get("failure_mode")
        logger.warning(f"[RETRIEVAL] Hop 1 failed: {failure_mode}")
        tc1.rejection_reason = f"Tool failed with mode: {failure_mode}"
        # Still continue - we'll note limited retrieval in the output
        hop1_data = {"results": []}
    else:
        hop1_data = hop1_result["data"]

    # Convert hop1 results to chunks
    for i, r in enumerate(hop1_data.get("results", [])[:3]):
        chunk = RetrievedChunk(
            id=f"hop1_c{i+1}",
            content=r.get("snippet", ""),
            source_url=r.get("url"),
            relevance_score=r.get("relevance", 0.5),
        )
        all_chunks.append(chunk)

    # ------------------------------------------------------------------ HOP 2
    # Determine follow-up query based on hop1 results
    hop1_summary = "\n".join(
        f"- {r.get('snippet','')}" for r in hop1_data.get("results", [])[:3]
    )
    budget_mgr.consume(AgentID.RETRIEVAL, hop1_summary)

    try:
        followup_data = await complete_json(
            system=FOLLOWUP_SYSTEM,
            messages=[{
                "role": "user",
                "content": (
                    f"Original query: {ctx.original_query}\n\n"
                    f"Hop 1 results:\n{hop1_summary}\n\n"
                    "What specific follow-up query would deepen our understanding?"
                )
            }],
            max_tokens=200,
        )
        hop2_query = followup_data.get("follow_up_query", f"{ctx.original_query} detailed analysis")
    except Exception as e:
        hop2_query = f"{ctx.original_query} in depth"
        logger.warning(f"[RETRIEVAL] Follow-up query generation failed: {e}")

    hop2_result, hop2_attempts = await call_tool(
        ToolName.WEB_SEARCH,
        {"query": hop2_query},
    )

    tc2 = ToolCall(
        tool=ToolName.WEB_SEARCH,
        input={"query": hop2_query},
        output=hop2_result,
        latency_ms=hop2_result.get("latency_ms"),
        retry_count=len(hop2_attempts) - 1,
        accepted=hop2_result["success"],
    )
    tool_calls.append(tc2)

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.RETRIEVAL,
        event_type=EventType.TOOL_CALL,
        latency_ms=tc2.latency_ms,
        data={"tool": "web_search", "attempt": "hop2", "query": hop2_query, "success": tc2.accepted},
    ))

    if hop2_result["success"]:
        hop2_data = hop2_result["data"]
        for i, r in enumerate(hop2_data.get("results", [])[:3]):
            chunk = RetrievedChunk(
                id=f"hop2_c{i+1}",
                content=r.get("snippet", ""),
                source_url=r.get("url"),
                relevance_score=r.get("relevance", 0.5),
            )
            all_chunks.append(chunk)

    # ---------------------------------------------------------------- SYNTHESIZE
    chunks_context = "\n\n".join(
        f"[{c.id}] (relevance={c.relevance_score:.2f}) {c.content}\nSource: {c.source_url or 'unknown'}"
        for c in all_chunks
    )
    budget_mgr.consume(AgentID.RETRIEVAL, chunks_context)

    ok, remaining = budget_mgr.check_budget(AgentID.RETRIEVAL, count_tokens(chunks_context))
    if not ok:
        # Need to compress - truncate older chunks
        chunks_context = chunks_context[:remaining * 4]  # rough token→char conversion

    try:
        answer_data = await complete_json(
            system=RETRIEVAL_SYSTEM,
            messages=[{
                "role": "user",
                "content": (
                    f"Query: {ctx.original_query}\n\n"
                    f"Retrieved chunks:\n{chunks_context}\n\n"
                    f"Hop 1 query: {hop1_query}\nHop 2 query: {hop2_query}\n\n"
                    "Now perform multi-hop synthesis with full citations."
                )
            }],
            max_tokens=800,
        )
    except Exception as e:
        logger.error(f"[RETRIEVAL] Synthesis failed: {e}")
        answer_data = {
            "answer": f"Retrieved information about: {ctx.original_query}. See chunks for details.",
            "citations": [],
            "confidence": 0.5,
            "chunks_used": [],
        }

    # Mark chunks as used with contribution notes
    used_chunk_ids = set()
    claims: list[Claim] = []
    for citation in answer_data.get("citations", []):
        chunk_ids = citation.get("chunk_ids", [])
        used_chunk_ids.update(chunk_ids)
        claims.append(Claim(
            text=citation.get("sentence", ""),
            confidence=answer_data.get("confidence", 0.7),
            source_agent=AgentID.RETRIEVAL,
            source_chunk_ids=chunk_ids,
        ))

    for chunk in all_chunks:
        if chunk.id in used_chunk_ids:
            chunk.used_in_answer = True
            # Find contribution note from citations
            for citation in answer_data.get("citations", []):
                if chunk.id in citation.get("chunk_ids", []):
                    chunk.contribution_note = citation.get("contribution_note", "")

    # Write to context
    ctx.retrieved_chunks.extend(all_chunks)
    ctx.all_claims.extend(claims)

    output_text = answer_data.get("answer", "")
    budget_mgr.consume(AgentID.RETRIEVAL, output_text)
    latency = (time.time() - t0) * 1000

    output = AgentOutput(
        agent=AgentID.RETRIEVAL,
        output=output_text,
        claims=claims,
        tool_calls=tool_calls,
        retrieved_chunks=all_chunks,
        token_count=budget.used_tokens,
        latency_ms=latency,
    )

    ctx.set_agent_output(output)
    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.RETRIEVAL,
        event_type=EventType.AGENT_END,
        latency_ms=latency,
        token_count=budget.used_tokens,
        policy_violations=budget.violations,
        data={
            "chunks_retrieved": len(all_chunks),
            "chunks_used": len(used_chunk_ids),
            "hops": 2,
            "hop1_query": hop1_query,
            "hop2_query": hop2_query,
        },
    ))

    return output
