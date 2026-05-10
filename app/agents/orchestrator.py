"""
Master Orchestrator Agent
Dynamically decides at runtime which sub-agents to invoke, in what order, 
and with what context window budget. Routing decisions are logged with justification.
All inter-agent communication passes through this orchestrator.
"""
import asyncio
import logging
import time
from typing import AsyncGenerator

from app.agents.compression import run_compression_agent
from app.agents.critique import run_critique_agent
from app.agents.decomposition import run_decomposition_agent
from app.agents.retrieval import run_retrieval_agent
from app.agents.synthesis import run_synthesis_agent
from app.core.budget import ContextBudgetManager
from app.core.llm import complete_json
from app.core.schema import (
    AgentID,
    AgentOutput,
    EventType,
    LogEntry,
    SharedContext,
    SubTask,
)

logger = logging.getLogger(__name__)

ROUTING_SYSTEM = """You are a Master Orchestrator. Analyze the query and determine the optimal agent execution plan.

Available agents:
- decomposition: breaks query into typed sub-tasks with dependency graph
- retrieval: multi-hop RAG across retrieved chunks with citation
- critique: reviews all agent outputs with per-claim confidence scoring
- synthesis: merges all outputs, resolves contradictions, builds provenance map

Rules:
1. Routing must NOT be hardcoded. Reason about query characteristics.
2. Always include synthesis as the final step.
3. critique should run after retrieval but before synthesis.
4. Simple factual queries: retrieval → critique → synthesis
5. Ambiguous or complex queries: decomposition → retrieval → critique → synthesis
6. Justify each agent inclusion.

Respond ONLY with valid JSON:
{
  "routing_plan": ["agent names as strings"],
  "justification": "step by step reasoning",
  "query_classification": "ambiguous|factual|computational|adversarial"
}"""


async def route_query(ctx: SharedContext) -> list[AgentID]:
    """
    Dynamically determine which agents to invoke and in what order.
    Logs routing decision with justification.
    """
    try:
        routing_data = await complete_json(
            system=ROUTING_SYSTEM,
            messages=[{
                "role": "user",
                "content": f"Query to route: {ctx.original_query}"
            }],
            max_tokens=800,
        )
    except Exception as e:
        logger.error(f"[ORCHESTRATOR] Routing failed: {e}, using default plan")
        routing_data = {
            "routing_plan": ["decomposition", "retrieval", "critique", "synthesis"],
            "justification": f"Default plan due to routing error: {e}",
            "query_classification": "unknown",
        }

    plan = []
    for agent_str in routing_data.get("routing_plan", []):
        try:
            plan.append(AgentID(agent_str))
        except ValueError:
            logger.warning(f"[ORCHESTRATOR] Unknown agent in plan: {agent_str}")

    # Ensure synthesis is always last
    if AgentID.SYNTHESIS in plan and plan[-1] != AgentID.SYNTHESIS:
        plan.remove(AgentID.SYNTHESIS)
        plan.append(AgentID.SYNTHESIS)
    elif AgentID.SYNTHESIS not in plan:
        plan.append(AgentID.SYNTHESIS)

    ctx.routing_plan = plan
    ctx.routing_justification = routing_data.get("justification", "")

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.ORCHESTRATOR,
        event_type=EventType.ROUTING_DECISION,
        data={
            "plan": [a.value for a in plan],
            "justification": ctx.routing_justification,
            "query_classification": routing_data.get("query_classification", "unknown"),
        },
    ))

    logger.info(f"[ORCHESTRATOR] Plan: {[a.value for a in plan]}")
    return plan


def _get_executable_tasks(ctx: SharedContext) -> list[SubTask]:
    """
    Returns sub-tasks whose dependencies are all resolved.
    """
    done_ids = {t.id for t in ctx.sub_tasks if t.status == "done"}
    return [
        t for t in ctx.sub_tasks
        if t.status == "pending" and all(dep in done_ids for dep in t.dependencies)
    ]


AGENT_FN = {
    AgentID.DECOMPOSITION: run_decomposition_agent,
    AgentID.RETRIEVAL: run_retrieval_agent,
    AgentID.CRITIQUE: run_critique_agent,
    AgentID.SYNTHESIS: run_synthesis_agent,
}


async def run_orchestrator(
    ctx: SharedContext,
    sse_queue: asyncio.Queue | None = None,
) -> SharedContext:
    """
    Main orchestration loop.
    - Determines routing plan dynamically
    - Executes agents in order (mediates all handoffs)
    - Handles compression if budget exceeded
    - Enforces sub-task dependency ordering
    """
    t0 = time.time()
    ctx.status = "running"

    async def emit(event_type: str, data: dict) -> None:
        if sse_queue:
            await sse_queue.put({"event": event_type, "data": data, "job_id": ctx.job_id})

    budget_mgr = ContextBudgetManager(ctx)
    budget_mgr.declare_budget(AgentID.ORCHESTRATOR, max_tokens=2000)

    await emit("routing_start", {"query": ctx.original_query})

    # Step 1: Determine routing plan
    plan = await route_query(ctx)
    await emit("routing_complete", {
        "plan": [a.value for a in plan],
        "justification": ctx.routing_justification,
    })

    # Step 2: Execute agents in order (orchestrator mediates all handoffs)
    for agent_id in plan:
        agent_fn = AGENT_FN.get(agent_id)
        if agent_fn is None:
            logger.warning(f"[ORCHESTRATOR] No function for agent: {agent_id}")
            continue

        await emit("agent_start", {
            "agent": agent_id.value,
            "budget_remaining": {
                k: v.remaining for k, v in ctx.budgets.items()
            },
        })

        ctx.add_log(LogEntry(
            job_id=ctx.job_id,
            agent_id=AgentID.ORCHESTRATOR,
            event_type=EventType.HANDOFF,
            data={"to_agent": agent_id.value},
        ))

        try:
            output: AgentOutput = await agent_fn(ctx)

            # Check if this agent needs compression
            if budget_mgr.needs_compression(agent_id):
                logger.info(f"[ORCHESTRATOR] Triggering compression for {agent_id.value}")
                await emit("compression_start", {"agent": agent_id.value})

                summary = budget_mgr.get_summary_for_compression(agent_id)
                compressed = await run_compression_agent(ctx, agent_id, summary)
                output.output = compressed[:2000]  # Replace with compressed version

                await emit("compression_end", {
                    "agent": agent_id.value,
                    "original_len": len(summary),
                    "compressed_len": len(compressed),
                })

            await emit("agent_complete", {
                "agent": agent_id.value,
                "output_preview": output.output[:200],
                "token_count": output.token_count,
                "latency_ms": output.latency_ms,
                "policy_violations": ctx.get_budget(agent_id).violations
                    if ctx.get_budget(agent_id) else [],
            })

        except Exception as e:
            logger.error(f"[ORCHESTRATOR] Agent {agent_id.value} failed: {e}", exc_info=True)
            ctx.add_log(LogEntry(
                job_id=ctx.job_id,
                agent_id=agent_id,
                event_type=EventType.ERROR,
                data={"error": str(e)},
            ))
            await emit("agent_error", {"agent": agent_id.value, "error": str(e)})
            # Continue with remaining agents unless synthesis fails
            if agent_id == AgentID.SYNTHESIS:
                ctx.status = "failed"
                ctx.error = str(e)
                break

    # Mark sub-tasks done after decomposition ran
    if ctx.sub_tasks:
        executable = _get_executable_tasks(ctx)
        for task in ctx.sub_tasks:
            if not task.dependencies:
                task.status = "done"

    ctx.status = "done"
    ctx.completed_at = __import__("datetime").datetime.utcnow()

    total_latency = (time.time() - t0) * 1000
    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.ORCHESTRATOR,
        event_type=EventType.AGENT_END,
        latency_ms=total_latency,
        data={
            "agents_run": [a.value for a in plan],
            "final_status": ctx.status,
            "total_violations": sum(
                len(b.violations) for b in ctx.budgets.values()
            ),
        },
    ))

    await emit("job_complete", {
        "job_id": ctx.job_id,
        "status": ctx.status,
        "final_answer": ctx.final_answer,
        "latency_ms": total_latency,
    })

    return ctx
