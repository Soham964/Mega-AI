"""
Compression Agent
Compresses context when budget is exceeded.
Lossless for structured data (tool outputs, scores, citations).
Lossy only for conversational filler.
"""
import logging
import time

from app.core.budget import ContextBudgetManager
from app.core.llm import complete
from app.core.schema import (
    AgentID,
    AgentOutput,
    EventType,
    LogEntry,
    SharedContext,
)

logger = logging.getLogger(__name__)

COMPRESSION_SYSTEM = """You are a Context Compression Agent. Compress the NARRATIVE section of context to reduce tokens while preserving all factual content.

Rules:
1. NEVER remove or modify structured data (tool outputs, scores, citations, chunk IDs).
2. Remove conversational filler, hedging, and redundant explanations.
3. Convert verbose prose to concise bullet points where possible.
4. Preserve all numbers, dates, URLs, and proper nouns exactly.
5. Output a compressed version. Aim to reduce length by 50% without information loss.
"""


async def run_compression_agent(
    ctx: SharedContext,
    target_agent: AgentID,
    content_to_compress: str,
) -> str:
    """
    Compresses content for a target agent that has exceeded budget.
    Returns compressed text.
    """
    t0 = time.time()
    budget_mgr = ContextBudgetManager(ctx)
    budget_mgr.declare_budget(AgentID.COMPRESSION, max_tokens=2000)

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.COMPRESSION,
        event_type=EventType.CONTEXT_OVERFLOW,
        data={
            "target_agent": target_agent.value,
            "original_length": len(content_to_compress),
        },
    ))

    # Separate structured vs narrative sections
    lines = content_to_compress.split("\n")
    structured_lines = []
    narrative_lines = []

    for line in lines:
        # Heuristic: lines with [TOOL:], [CHUNK:], [CLAIM] are structured
        is_structured = any(
            marker in line
            for marker in ["[TOOL:", "[CHUNK:", "[CLAIM]", "=== STRUCTURED", "chunk_id", "relevance=", "conf="]
        )
        if is_structured:
            structured_lines.append(line)
        else:
            narrative_lines.append(line)

    narrative_text = "\n".join(narrative_lines)

    if not narrative_text.strip():
        logger.info("[COMPRESSION] No narrative to compress")
        return content_to_compress

    try:
        compressed_narrative, _ = await complete(
            system=COMPRESSION_SYSTEM,
            messages=[{
                "role": "user",
                "content": f"Compress this narrative context:\n\n{narrative_text}"
            }],
            max_tokens=800,
        )
    except Exception as e:
        logger.error(f"[COMPRESSION] Failed: {e}")
        # Fallback: truncate narrative
        compressed_narrative = narrative_text[:len(narrative_text)//2] + "\n[...compressed...]"

    # Reassemble: keep all structured data, use compressed narrative
    result = "\n".join(structured_lines) + "\n\n" + compressed_narrative
    latency = (time.time() - t0) * 1000

    reduction = (1 - len(result) / len(content_to_compress)) * 100
    logger.info(f"[COMPRESSION] Reduced context by {reduction:.0f}% for {target_agent.value}")

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.COMPRESSION,
        event_type=EventType.AGENT_END,
        latency_ms=latency,
        data={
            "target_agent": target_agent.value,
            "original_chars": len(content_to_compress),
            "compressed_chars": len(result),
            "reduction_pct": reduction,
        },
    ))

    # Mark compression in the target agent's budget
    target_budget = ctx.get_budget(target_agent)
    if target_budget:
        target_budget.compressed_at.append(target_budget.used_tokens)

    return result
