"""
Decomposition Agent
Breaks ambiguous queries into typed sub-tasks with explicit dependency graphs.
Dependent sub-tasks must not execute until their dependencies resolve.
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
    SubTask,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a Decomposition Agent. Your sole responsibility is to analyze a query and break it into typed, ordered sub-tasks with explicit dependency relationships.

Rules:
1. Each sub-task must have a unique id, description, task_type, and list of dependency ids.
2. A sub-task with dependencies MUST NOT execute before ALL its dependencies are done.
3. Task types: information_retrieval | computation | comparison | synthesis | validation
4. Produce a dependency graph where dependent tasks list their prerequisite task ids.
5. Be exhaustive: every logical step needed to answer the query must be a separate task.

Respond ONLY with valid JSON matching this schema:
{
  "sub_tasks": [
    {
      "id": "t1",
      "description": "...",
      "task_type": "information_retrieval",
      "dependencies": []
    },
    {
      "id": "t2",
      "description": "...",
      "task_type": "comparison",
      "dependencies": ["t1"]
    }
  ],
  "decomposition_rationale": "Why you structured it this way"
}"""


async def run_decomposition_agent(ctx: SharedContext) -> AgentOutput:
    """
    Decomposes the original query into sub-tasks with dependency graph.
    """
    t0 = time.time()
    budget_mgr = ContextBudgetManager(ctx)
    budget = budget_mgr.declare_budget(AgentID.DECOMPOSITION, max_tokens=1500)

    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.DECOMPOSITION,
        event_type=EventType.AGENT_START,
        data={"query": ctx.original_query},
    ))

    # Check budget before building prompt
    prompt_text = f"Query to decompose:\n{ctx.original_query}"
    prompt_tokens = count_tokens(prompt_text)
    ok, remaining = budget_mgr.check_budget(AgentID.DECOMPOSITION, prompt_tokens)
    if not ok:
        logger.warning(f"[DECOMPOSITION] Budget check failed: {remaining} remaining")

    budget_mgr.consume(AgentID.DECOMPOSITION, prompt_text)

    # Call LLM
    try:
        result = await complete_json(
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt_text}],
            max_tokens=800,
        )
    except (ValueError, Exception) as e:
        logger.error(f"[DECOMPOSITION] LLM error: {e}")
        result = {
            "sub_tasks": [
                {
                    "id": "t1",
                    "description": ctx.original_query,
                    "task_type": "information_retrieval",
                    "dependencies": [],
                }
            ],
            "decomposition_rationale": f"Fallback: single task due to error: {e}",
        }

    # Parse sub-tasks
    sub_tasks = []
    for raw_task in result.get("sub_tasks", []):
        sub_tasks.append(SubTask(
            id=raw_task.get("id", f"t{len(sub_tasks)+1}"),
            description=raw_task.get("description", ""),
            task_type=raw_task.get("task_type", "information_retrieval"),
            dependencies=raw_task.get("dependencies", []),
            status="pending",
        ))

    # Write sub-tasks to shared context
    ctx.sub_tasks = sub_tasks

    rationale = result.get("decomposition_rationale", "")
    output_text = (
        f"Decomposed into {len(sub_tasks)} sub-tasks.\n"
        f"Rationale: {rationale}\n\n"
        + "\n".join(
            f"[{t.id}] ({t.task_type}) {t.description} "
            f"[deps: {t.dependencies or 'none'}]"
            for t in sub_tasks
        )
    )

    budget_mgr.consume(AgentID.DECOMPOSITION, output_text)
    latency = (time.time() - t0) * 1000

    # Build output
    output = AgentOutput(
        agent=AgentID.DECOMPOSITION,
        output=output_text,
        sub_tasks=sub_tasks,
        claims=[
            Claim(
                text=f"Query decomposes into {len(sub_tasks)} sub-tasks with dependency graph",
                confidence=0.90,
                source_agent=AgentID.DECOMPOSITION,
            )
        ],
        token_count=budget.used_tokens,
        latency_ms=latency,
    )

    ctx.set_agent_output(output)
    ctx.add_log(LogEntry(
        job_id=ctx.job_id,
        agent_id=AgentID.DECOMPOSITION,
        event_type=EventType.AGENT_END,
        latency_ms=latency,
        token_count=budget.used_tokens,
        policy_violations=budget.violations,
        data={
            "sub_task_count": len(sub_tasks),
            "rationale": rationale,
        },
    ))

    return output
