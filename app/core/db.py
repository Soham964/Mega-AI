"""
Database layer using SQLAlchemy async with PostgreSQL.
Stores: jobs, eval runs, eval records, prompt proposals, logs.
All eval runs are fully reproducible.
"""
import json
import os
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, mapped_column

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://mega_ai:mega_ai_pass@db:5432/mega_ai",
)


class Base(DeclarativeBase):
    pass


class JobModel(Base):
    __tablename__ = "jobs"

    id = Column(String, primary_key=True)
    query = Column(Text, nullable=False)
    status = Column(String, default="pending")
    routing_plan = Column(JSON, default=list)
    routing_justification = Column(Text, default="")
    final_answer = Column(Text, nullable=True)
    context_snapshot = Column(JSON, nullable=True)  # full SharedContext for reproducibility
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    error = Column(Text, nullable=True)


class LogEntryModel(Base):
    __tablename__ = "log_entries"

    id = Column(String, primary_key=True)
    job_id = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    agent_id = Column(String, nullable=False)
    event_type = Column(String, nullable=False)
    input_hash = Column(String, nullable=True)
    output_hash = Column(String, nullable=True)
    latency_ms = Column(Float, nullable=True)
    token_count = Column(Integer, nullable=True)
    policy_violations = Column(JSON, default=list)
    data = Column(JSON, default=dict)


class EvalRunModel(Base):
    __tablename__ = "eval_runs"

    id = Column(String, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    total_cases = Column(Integer, default=0)
    passed = Column(Integer, default=0)
    failed = Column(Integer, default=0)
    avg_overall_score = Column(Float, default=0.0)
    scores_by_category = Column(JSON, default=dict)
    scores_by_dimension = Column(JSON, default=dict)
    triggered_by = Column(String, default="manual")  # manual | auto | reeval


class EvalRecordModel(Base):
    __tablename__ = "eval_records"

    id = Column(String, primary_key=True)
    run_id = Column(String, nullable=False, index=True)
    test_case_id = Column(String, nullable=False)
    category = Column(String, nullable=False)
    query = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    job_id = Column(String, nullable=True)
    final_answer = Column(Text, nullable=True)
    routing_plan = Column(JSON, default=list)
    routing_justification = Column(Text, default="")
    agent_outputs = Column(JSON, default=dict)
    tool_calls = Column(JSON, default=list)
    scores = Column(JSON, default=dict)
    budget_violations = Column(JSON, default=dict)
    contradictions = Column(JSON, default=list)
    input_hash = Column(String, nullable=True)
    output_hash = Column(String, nullable=True)


class PromptProposalModel(Base):
    __tablename__ = "prompt_proposals"

    id = Column(String, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    eval_run_id = Column(String, nullable=True)
    status = Column(String, default="pending_approval")  # pending_approval | approved | rejected
    failing_cases_count = Column(Integer, default=0)
    worst_prompt = Column(String, nullable=True)
    worst_prompt_dimension = Column(String, nullable=True)
    worst_prompt_score = Column(Float, nullable=True)
    proposed_rewrite = Column(JSON, default=dict)
    failure_analysis = Column(JSON, default=list)
    approved = Column(Boolean, nullable=True)
    approved_at = Column(DateTime, nullable=True)
    approved_by = Column(String, nullable=True)
    rejected_reason = Column(Text, nullable=True)
    reeval_run_id = Column(String, nullable=True)
    performance_delta = Column(JSON, nullable=True)
    full_proposal = Column(JSON, default=dict)  # complete proposal for auditability


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

engine = create_async_engine(DATABASE_URL, echo=False, pool_pre_ping=True)
AsyncSessionFactory = async_sessionmaker(engine, expire_on_commit=False)


async def init_db() -> None:
    """Create all tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_session() -> AsyncSession:
    async with AsyncSessionFactory() as session:
        yield session


# ---------------------------------------------------------------------------
# Repository functions
# ---------------------------------------------------------------------------

async def save_job(ctx_dict: dict) -> None:
    async with AsyncSessionFactory() as session:
        job = JobModel(
            id=ctx_dict["job_id"],
            query=ctx_dict["original_query"],
            status=ctx_dict["status"],
            routing_plan=ctx_dict.get("routing_plan", []),
            routing_justification=ctx_dict.get("routing_justification", ""),
            final_answer=ctx_dict.get("final_answer"),
            context_snapshot=ctx_dict,
            completed_at=ctx_dict.get("completed_at"),
            error=ctx_dict.get("error"),
        )
        session.add(job)
        await session.commit()


async def save_logs(job_id: str, logs: list[dict]) -> None:
    async with AsyncSessionFactory() as session:
        for log in logs:
            entry = LogEntryModel(
                id=log.get("id", job_id + "_" + str(len(logs))),
                job_id=job_id,
                agent_id=log.get("agent_id", ""),
                event_type=log.get("event_type", ""),
                input_hash=log.get("input_hash"),
                output_hash=log.get("output_hash"),
                latency_ms=log.get("latency_ms"),
                token_count=log.get("token_count"),
                policy_violations=log.get("policy_violations", []),
                data=log.get("data", {}),
                timestamp=log.get("timestamp", datetime.utcnow()),
            )
            session.add(entry)
        await session.commit()


async def get_job(job_id: str) -> Optional[dict]:
    async with AsyncSessionFactory() as session:
        result = await session.get(JobModel, job_id)
        if result is None:
            return None
        return {
            "job_id": result.id,
            "query": result.query,
            "status": result.status,
            "routing_plan": result.routing_plan,
            "routing_justification": result.routing_justification,
            "final_answer": result.final_answer,
            "created_at": result.created_at.isoformat() if result.created_at else None,
            "completed_at": result.completed_at.isoformat() if result.completed_at else None,
            "error": result.error,
        }


async def get_execution_trace(job_id: str) -> list[dict]:
    """Returns all log entries for a job in chronological order."""
    from sqlalchemy import select
    async with AsyncSessionFactory() as session:
        stmt = (
            select(LogEntryModel)
            .where(LogEntryModel.job_id == job_id)
            .order_by(LogEntryModel.timestamp)
        )
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                "agent_id": r.agent_id,
                "event_type": r.event_type,
                "latency_ms": r.latency_ms,
                "token_count": r.token_count,
                "policy_violations": r.policy_violations,
                "data": r.data,
            }
            for r in rows
        ]


async def save_eval_run(
    run_id: str,
    records: list[dict],
    triggered_by: str = "manual",
) -> None:
    async with AsyncSessionFactory() as session:
        # Compute aggregate stats
        all_scores = [r["scores"].get("overall", 0) for r in records]
        valid_scores = [s for s in all_scores if isinstance(s, (int, float))]
        avg_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0

        # Scores by category
        by_category: dict[str, list[float]] = {}
        for r in records:
            cat = r.get("category", "unknown")
            score = r["scores"].get("overall", 0)
            if isinstance(score, (int, float)):
                by_category.setdefault(cat, []).append(score)
        scores_by_category = {k: sum(v)/len(v) for k, v in by_category.items()}

        # Scores by dimension
        dimensions = ["answer_correctness", "citation_accuracy", "contradiction_resolution",
                      "tool_efficiency", "budget_compliance", "critique_agreement"]
        by_dimension: dict[str, list[float]] = {d: [] for d in dimensions}
        for r in records:
            for d in dimensions:
                dim_data = r["scores"].get(d, {})
                dim_score = dim_data.get("score", dim_data) if isinstance(dim_data, dict) else dim_data
                if isinstance(dim_score, (int, float)):
                    by_dimension[d].append(dim_score)
        scores_by_dimension = {k: sum(v)/len(v) for k, v in by_dimension.items() if v}

        threshold = 0.6
        run_model = EvalRunModel(
            id=run_id,
            total_cases=len(records),
            passed=sum(1 for s in valid_scores if s >= threshold),
            failed=sum(1 for s in valid_scores if s < threshold),
            avg_overall_score=avg_score,
            scores_by_category=scores_by_category,
            scores_by_dimension=scores_by_dimension,
            triggered_by=triggered_by,
        )
        session.add(run_model)

        for record in records:
            record_model = EvalRecordModel(
                id=str(__import__("uuid").uuid4()),
                run_id=run_id,
                test_case_id=record["test_case_id"],
                category=record["category"],
                query=record["query"],
                job_id=record.get("job_id"),
                final_answer=record.get("final_answer"),
                routing_plan=record.get("routing_plan", []),
                routing_justification=record.get("routing_justification", ""),
                agent_outputs=record.get("agent_outputs", {}),
                tool_calls=record.get("tool_calls", []),
                scores=record.get("scores", {}),
                budget_violations=record.get("budget_violations", {}),
                contradictions=record.get("contradictions", []),
                input_hash=record.get("input_hash"),
                output_hash=record.get("output_hash"),
            )
            session.add(record_model)

        await session.commit()


async def get_latest_eval_run() -> Optional[dict]:
    from sqlalchemy import select
    async with AsyncSessionFactory() as session:
        stmt = select(EvalRunModel).order_by(EvalRunModel.timestamp.desc()).limit(1)
        result = await session.execute(stmt)
        run = result.scalar_one_or_none()
        if run is None:
            return None
        return {
            "run_id": run.id,
            "timestamp": run.timestamp.isoformat() if run.timestamp else None,
            "total_cases": run.total_cases,
            "passed": run.passed,
            "failed": run.failed,
            "avg_overall_score": run.avg_overall_score,
            "scores_by_category": run.scores_by_category,
            "scores_by_dimension": run.scores_by_dimension,
            "triggered_by": run.triggered_by,
        }


async def save_prompt_proposal(proposal: dict) -> None:
    async with AsyncSessionFactory() as session:
        model = PromptProposalModel(
            id=proposal["proposal_id"],
            status=proposal.get("status", "pending_approval"),
            failing_cases_count=proposal.get("failing_cases_count", 0),
            worst_prompt=proposal.get("worst_prompt"),
            worst_prompt_dimension=proposal.get("worst_prompt_dimension"),
            worst_prompt_score=proposal.get("worst_prompt_score"),
            proposed_rewrite=proposal.get("proposed_rewrite", {}),
            failure_analysis=proposal.get("failure_analysis", []),
            full_proposal=proposal,
        )
        session.add(model)
        await session.commit()


async def update_proposal_decision(
    proposal_id: str,
    approved: bool,
    approved_by: str,
    rejected_reason: Optional[str] = None,
) -> Optional[dict]:
    async with AsyncSessionFactory() as session:
        model = await session.get(PromptProposalModel, proposal_id)
        if model is None:
            return None
        model.approved = approved
        model.approved_at = datetime.utcnow()
        model.approved_by = approved_by
        model.status = "approved" if approved else "rejected"
        if rejected_reason:
            model.rejected_reason = rejected_reason
        await session.commit()
        return {"proposal_id": proposal_id, "approved": approved, "status": model.status}


async def get_pending_proposals() -> list[dict]:
    from sqlalchemy import select
    async with AsyncSessionFactory() as session:
        stmt = select(PromptProposalModel).where(
            PromptProposalModel.status == "pending_approval"
        ).order_by(PromptProposalModel.timestamp.desc())
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [
            {
                "proposal_id": r.id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                "status": r.status,
                "worst_prompt": r.worst_prompt,
                "worst_prompt_score": r.worst_prompt_score,
                "proposed_rewrite": r.proposed_rewrite,
            }
            for r in rows
        ]


async def get_eval_records_for_run(run_id: str) -> list[dict]:
    from sqlalchemy import select
    async with AsyncSessionFactory() as session:
        stmt = select(EvalRecordModel).where(EvalRecordModel.run_id == run_id)
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [
            {
                "test_case_id": r.test_case_id,
                "category": r.category,
                "query": r.query,
                "scores": r.scores,
                "final_answer": r.final_answer,
                "routing_plan": r.routing_plan,
                "agent_outputs": r.agent_outputs,
                "tool_calls": r.tool_calls,
                "input_hash": r.input_hash,
                "output_hash": r.output_hash,
            }
            for r in rows
        ]
