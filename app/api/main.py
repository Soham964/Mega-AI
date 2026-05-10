"""
FastAPI Application
Five endpoints as specified:
1. POST /query - Submit query, receive SSE stream
2. GET /jobs/{job_id}/trace - Full execution trace
3. GET /eval/latest - Latest eval run summary
4. POST /proposals/{proposal_id}/decision - Approve/reject prompt rewrite
5. POST /eval/rerun - Re-run eval on failed cases
"""
import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Optional
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.agents.orchestrator import run_orchestrator
from app.core.db import (
    get_execution_trace,
    get_job,
    get_latest_eval_run,
    get_pending_proposals,
    get_eval_records_for_run,
    init_db,
    save_job,
    save_logs,
    save_eval_run,
    save_prompt_proposal,
    update_proposal_decision,
)
from app.core.schema import SharedContext
from app.evaluation.eval import ALL_TEST_CASES, build_eval_record, score_test_case
from app.evaluation.meta import (
    apply_approved_rewrite,
    compute_performance_delta,
    run_meta_agent,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# In-memory job queue (production would use Redis/Celery)
_job_queues: dict[str, asyncio.Queue] = {}
_job_contexts: dict[str, SharedContext] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    await init_db()
    logger.info("Database initialized")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Mega AI - Multi-Agent LLM Orchestration System",
    description="Production-grade multi-agent system with self-improving evaluation loop",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Error Response Model
# ---------------------------------------------------------------------------

def error_response(code: str, message: str, job_id: Optional[str] = None, status_code: int = 400):
    content = {"error_code": code, "message": message}
    if job_id:
        content["job_id"] = job_id
    return JSONResponse(content=content, status_code=status_code)


# ---------------------------------------------------------------------------
# Endpoint 1: Submit Query → SSE Stream
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    stream: bool = True


async def _run_job_background(job_id: str, query: str) -> None:
    """Background task: runs orchestrator and saves results."""
    queue = _job_queues.get(job_id)
    ctx = SharedContext(job_id=job_id, original_query=query)
    _job_contexts[job_id] = ctx

    try:
        completed_ctx = await run_orchestrator(ctx, sse_queue=queue)
        _job_contexts[job_id] = completed_ctx

        # Save to DB
        ctx_dict = completed_ctx.model_dump(mode="json")
        await save_job(ctx_dict)
        await save_logs(job_id, [log.model_dump(mode="json") for log in completed_ctx.logs])

    except Exception as e:
        logger.error(f"Job {job_id} failed: {e}", exc_info=True)
        if queue:
            await queue.put({"event": "error", "data": {"error": str(e)}, "job_id": job_id})
    finally:
        if queue:
            await queue.put(None)  # Sentinel: end of stream


async def _sse_generator(job_id: str) -> AsyncGenerator[str, None]:
    queue = _job_queues.get(job_id)
    if queue is None:
        yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
        return

    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=60.0)
        except asyncio.TimeoutError:
            yield f"data: {json.dumps({'event': 'keepalive', 'job_id': job_id})}\n\n"
            continue

        if item is None:
            yield f"data: {json.dumps({'event': 'stream_end', 'job_id': job_id})}\n\n"
            break

        yield f"data: {json.dumps(item)}\n\n"


@app.post(
    "/query",
    summary="Submit a query and receive real-time SSE stream",
    response_description="Server-Sent Events stream with agent activity",
)
async def submit_query(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Submit a query to the multi-agent pipeline.
    Returns a streaming SSE response with real-time agent activity:
    - Which agent is currently writing
    - Tool calls in flight
    - Current context budget remaining
    - Final answer when complete

    Error codes:
    - EMPTY_QUERY: query is empty
    - INTERNAL_ERROR: unexpected server error
    """
    if not request.query or not request.query.strip():
        return error_response("EMPTY_QUERY", "Query must be non-empty", status_code=400)

    job_id = str(uuid4())
    queue: asyncio.Queue = asyncio.Queue(maxsize=100)
    _job_queues[job_id] = queue

    background_tasks.add_task(_run_job_background, job_id, request.query.strip())

    if request.stream:
        return StreamingResponse(
            _sse_generator(job_id),
            media_type="text/event-stream",
            headers={
                "X-Job-ID": job_id,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        # Non-streaming: wait for completion (max 120s)
        try:
            events = []
            async for chunk in _sse_generator(job_id):
                if chunk.startswith("data:"):
                    try:
                        events.append(json.loads(chunk[5:].strip()))
                    except json.JSONDecodeError:
                        pass
            ctx = _job_contexts.get(job_id)
            return {
                "job_id": job_id,
                "status": ctx.status if ctx else "unknown",
                "final_answer": ctx.final_answer if ctx else None,
                "events": events,
            }
        except Exception as e:
            return error_response("INTERNAL_ERROR", str(e), job_id=job_id, status_code=500)


# ---------------------------------------------------------------------------
# Endpoint 2: Execution Trace
# ---------------------------------------------------------------------------

@app.get(
    "/jobs/{job_id}/trace",
    summary="Retrieve full execution trace for a completed job",
)
async def get_trace(job_id: str):
    """
    Returns the complete execution trace for a job, in chronological order:
    - All agent decisions with justifications
    - All tool calls with inputs, outputs, latency, retry count
    - All handoffs between agents
    - Budget check events
    - Policy violations

    Error codes:
    - JOB_NOT_FOUND: job_id does not exist
    """
    job = await get_job(job_id)
    if job is None:
        # Check in-memory
        ctx = _job_contexts.get(job_id)
        if ctx is None:
            return error_response("JOB_NOT_FOUND", f"No job found with ID: {job_id}", job_id=job_id, status_code=404)
        # Return in-memory trace
        return {
            "job_id": job_id,
            "status": ctx.status,
            "query": ctx.original_query,
            "routing_plan": [a.value for a in ctx.routing_plan],
            "routing_justification": ctx.routing_justification,
            "final_answer": ctx.final_answer,
            "trace": [log.model_dump(mode="json") for log in ctx.logs],
            "budgets": {k: v.model_dump() for k, v in ctx.budgets.items()},
        }

    trace = await get_execution_trace(job_id)
    return {
        "job_id": job_id,
        "status": job["status"],
        "query": job["query"],
        "routing_plan": job["routing_plan"],
        "routing_justification": job["routing_justification"],
        "final_answer": job["final_answer"],
        "created_at": job["created_at"],
        "completed_at": job["completed_at"],
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Endpoint 3: Latest Eval Summary
# ---------------------------------------------------------------------------

@app.get(
    "/eval/latest",
    summary="Retrieve latest eval run summary by category and scoring dimension",
)
async def get_eval_summary():
    """
    Returns the latest evaluation run summary:
    - Scores broken down by test category (baseline, ambiguous, adversarial)
    - Scores broken down by scoring dimension
    - Overall pass/fail counts
    - Timestamp

    Error codes:
    - NO_EVAL_RUNS: no evaluation runs have been completed yet
    """
    run = await get_latest_eval_run()
    if run is None:
        return error_response("NO_EVAL_RUNS", "No evaluation runs found. POST /eval/run to trigger one.", status_code=404)

    return {
        "run_id": run["run_id"],
        "timestamp": run["timestamp"],
        "summary": {
            "total_cases": run["total_cases"],
            "passed": run["passed"],
            "failed": run["failed"],
            "pass_rate": run["passed"] / max(1, run["total_cases"]),
            "avg_overall_score": run["avg_overall_score"],
        },
        "by_category": run["scores_by_category"],
        "by_dimension": run["scores_by_dimension"],
        "triggered_by": run["triggered_by"],
    }


# ---------------------------------------------------------------------------
# Endpoint 4: Approve/Reject Prompt Proposal
# ---------------------------------------------------------------------------

class ProposalDecision(BaseModel):
    approved: bool
    approved_by: str = "human_reviewer"
    rejected_reason: Optional[str] = None


@app.post(
    "/proposals/{proposal_id}/decision",
    summary="Approve or reject a pending prompt rewrite proposal",
)
async def decide_proposal(proposal_id: str, decision: ProposalDecision):
    """
    Submit a human approval or rejection for a pending prompt rewrite.
    If approved, the rewrite is staged for use in the next eval run.
    All decisions are stored with timestamps and are queryable.

    Error codes:
    - PROPOSAL_NOT_FOUND: proposal_id does not exist
    - PROPOSAL_ALREADY_DECIDED: proposal has already been approved or rejected
    """
    result = await update_proposal_decision(
        proposal_id=proposal_id,
        approved=decision.approved,
        approved_by=decision.approved_by,
        rejected_reason=decision.rejected_reason,
    )
    if result is None:
        return error_response(
            "PROPOSAL_NOT_FOUND",
            f"No proposal found with ID: {proposal_id}",
            status_code=404,
        )

    # Apply the rewrite if approved
    if decision.approved:
        # Load full proposal from DB to apply
        from sqlalchemy import select
        from app.core.db import AsyncSessionFactory, PromptProposalModel
        async with AsyncSessionFactory() as session:
            model = await session.get(PromptProposalModel, proposal_id)
            if model and model.full_proposal:
                full_proposal = model.full_proposal
                full_proposal["approved"] = True
                apply_approved_rewrite(full_proposal)

    return {
        "proposal_id": proposal_id,
        "decision": "approved" if decision.approved else "rejected",
        "approved_by": decision.approved_by,
        "message": (
            "Prompt rewrite applied and ready for next eval run."
            if decision.approved
            else f"Proposal rejected: {decision.rejected_reason or 'no reason given'}"
        ),
    }


# ---------------------------------------------------------------------------
# Endpoint 5: Trigger Re-evaluation on Failed Cases
# ---------------------------------------------------------------------------

@app.post(
    "/eval/rerun",
    summary="Trigger targeted re-eval on previously failed cases using latest approved prompts",
)
async def rerun_eval(background_tasks: BackgroundTasks):
    """
    Runs evaluation only on the test cases that failed in the last eval run.
    Uses the latest approved prompt rewrites.
    Stores a new eval run record and computes performance delta.

    Error codes:
    - NO_EVAL_RUNS: no previous eval run to compare against
    - NO_FAILED_CASES: all cases passed - nothing to re-run
    """
    latest = await get_latest_eval_run()
    if latest is None:
        return error_response("NO_EVAL_RUNS", "No previous eval runs found", status_code=404)

    prev_records = await get_eval_records_for_run(latest["run_id"])
    failed_records = [
        r for r in prev_records
        if isinstance(r["scores"].get("overall", 1.0), (int, float))
        and r["scores"].get("overall", 1.0) < 0.6
    ]

    if not failed_records:
        return error_response("NO_FAILED_CASES", "No failed cases in latest run", status_code=400)

    failed_case_ids = {r["test_case_id"] for r in failed_records}
    failed_test_cases = [tc for tc in ALL_TEST_CASES if tc["id"] in failed_case_ids]
    rerun_id = str(uuid4())

    background_tasks.add_task(
        _run_eval_background,
        rerun_id,
        failed_test_cases,
        "reeval",
        prev_records,
    )

    return {
        "rerun_id": rerun_id,
        "message": f"Re-eval started for {len(failed_test_cases)} previously failed cases",
        "test_cases": [tc["id"] for tc in failed_test_cases],
        "status": "running",
    }


async def _run_eval_background(
    run_id: str,
    test_cases: list[dict],
    triggered_by: str = "manual",
    prev_records: Optional[list[dict]] = None,
) -> None:
    """Background eval runner."""
    records = []
    for tc in test_cases:
        try:
            ctx = SharedContext(original_query=tc["query"])
            await run_orchestrator(ctx)
            scores = await score_test_case(tc, ctx)
            record = build_eval_record(run_id, tc, ctx, scores)
            records.append(record)
            logger.info(f"[EVAL] {tc['id']} scored {scores.get('overall', 0):.2f}")
        except Exception as e:
            logger.error(f"[EVAL] Failed on {tc['id']}: {e}", exc_info=True)
            records.append({
                "run_id": run_id,
                "test_case_id": tc["id"],
                "category": tc.get("category", "unknown"),
                "query": tc["query"],
                "scores": {"overall": 0.0},
                "error": str(e),
            })

    await save_eval_run(run_id, records, triggered_by)

    # Run meta-agent after eval
    try:
        proposal = await run_meta_agent(records)
        if proposal.get("status") == "pending_approval":
            proposal["eval_run_id"] = run_id
            await save_prompt_proposal(proposal)
            logger.info(f"[META] Saved proposal {proposal['proposal_id']}")
    except Exception as e:
        logger.error(f"[META] Failed: {e}", exc_info=True)

    # Compute delta if this is a re-run
    if prev_records:
        delta = compute_performance_delta(prev_records, records)
        logger.info(f"[EVAL] Performance delta: avg={delta['average_delta']:.3f}, improved={delta['improved']}")

    logger.info(f"[EVAL] Run {run_id} complete: {len(records)} cases")


# ---------------------------------------------------------------------------
# Bonus endpoints for convenience
# ---------------------------------------------------------------------------

@app.post(
    "/eval/run",
    summary="Trigger a full evaluation run (all 15 test cases)",
)
async def run_full_eval(background_tasks: BackgroundTasks):
    run_id = str(uuid4())
    background_tasks.add_task(_run_eval_background, run_id, ALL_TEST_CASES, "manual")
    return {
        "run_id": run_id,
        "message": f"Evaluation started for {len(ALL_TEST_CASES)} test cases",
        "test_cases": [tc["id"] for tc in ALL_TEST_CASES],
        "status": "running",
    }


@app.get("/proposals/pending", summary="List pending prompt proposals")
async def list_proposals():
    return await get_pending_proposals()


@app.get("/health", summary="Health check")
async def health():
    return {"status": "ok", "service": "mega-ai"}
