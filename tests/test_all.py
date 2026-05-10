"""
Test suite for Mega AI.
Tests: schema, budget manager, tools (all failure modes), eval scoring, meta agent logic.
Does NOT require a live LLM or database — uses mocking where needed.
"""
import asyncio
import sys
import os
import json
from unittest.mock import AsyncMock, patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.core.schema import (
    AgentID, AgentOutput, Claim, ContextBudget, EventType,
    FailureMode, LogEntry, RetrievedChunk, SharedContext,
    SubTask, ToolCall, ToolName,
)
from app.core.budget import ContextBudgetManager, count_tokens
from app.tools.tools import (
    web_search, code_exec, db_lookup, self_reflect, call_tool,
)
from app.evaluation.meta import compute_performance_delta


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def run(coro):
    return asyncio.run(coro)


def make_ctx(query="What is Python?") -> SharedContext:
    return SharedContext(original_query=query)


def make_agent_output(agent: AgentID, text: str, claims=None) -> AgentOutput:
    return AgentOutput(
        agent=agent,
        output=text,
        claims=claims or [],
        token_count=count_tokens(text),
        latency_ms=100.0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. Schema
# ─────────────────────────────────────────────────────────────────────────────

def test_shared_context_defaults():
    ctx = make_ctx()
    assert ctx.job_id
    assert ctx.status == "pending"
    assert ctx.routing_plan == []
    assert ctx.agent_outputs == {}
    assert ctx.budgets == {}
    print("PASS test_shared_context_defaults")


def test_shared_context_budget_lifecycle():
    ctx = make_ctx()
    budget = ctx.declare_budget(AgentID.RETRIEVAL, max_tokens=500)
    assert budget.max_tokens == 500
    assert budget.remaining == 500
    assert ctx.get_budget(AgentID.RETRIEVAL) is budget
    budget.consume(100, "retrieval")
    assert budget.remaining == 400
    print("PASS test_shared_context_budget_lifecycle")


def test_shared_context_agent_output_roundtrip():
    ctx = make_ctx()
    out = make_agent_output(AgentID.DECOMPOSITION, "subtask output")
    ctx.set_agent_output(out)
    retrieved = ctx.get_agent_output(AgentID.DECOMPOSITION)
    assert retrieved is out
    assert retrieved.output == "subtask output"
    print("PASS test_shared_context_agent_output_roundtrip")


def test_context_budget_overflow_detection():
    budget = ContextBudget(max_tokens=10)
    budget.consume(5, "test_agent")
    assert budget.remaining == 5
    budget.consume(10, "test_agent")  # overflow
    assert budget.used_tokens == 15
    assert len(budget.violations) == 1
    assert "attempted to consume" in budget.violations[0]
    print("PASS test_context_budget_overflow_detection")


def test_sub_task_dependency_structure():
    t1 = SubTask(id="t1", description="first", task_type="retrieval", dependencies=[])
    t2 = SubTask(id="t2", description="second", task_type="synthesis", dependencies=["t1"])
    assert t1.dependencies == []
    assert t2.dependencies == ["t1"]
    assert t1.status == "pending"
    print("PASS test_sub_task_dependency_structure")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Budget Manager
# ─────────────────────────────────────────────────────────────────────────────

def test_budget_mgr_declare_and_check():
    ctx = make_ctx()
    mgr = ContextBudgetManager(ctx)
    budget = mgr.declare_budget(AgentID.DECOMPOSITION, max_tokens=200)
    ok, remaining = mgr.check_budget(AgentID.DECOMPOSITION, 50)
    assert ok
    assert remaining == 200
    print("PASS test_budget_mgr_declare_and_check")


def test_budget_mgr_policy_violation_logged():
    ctx = make_ctx()
    mgr = ContextBudgetManager(ctx)
    mgr.declare_budget(AgentID.CRITIQUE, max_tokens=10)
    mgr.consume(AgentID.CRITIQUE, "x" * 10000)  # massively over budget
    budget = ctx.get_budget(AgentID.CRITIQUE)
    assert len(budget.violations) > 0
    # Violation must be in logs too
    violation_logs = [
        l for l in ctx.logs if l.event_type == EventType.POLICY_VIOLATION
    ]
    assert len(violation_logs) > 0
    print(f"PASS test_budget_mgr_policy_violation_logged")


def test_budget_mgr_undeclared_agent_violation():
    ctx = make_ctx()
    mgr = ContextBudgetManager(ctx)
    # Do NOT declare budget before checking
    ok, remaining = mgr.check_budget(AgentID.SYNTHESIS, 100)
    assert not ok
    assert remaining == 0
    violation_logs = [
        l for l in ctx.logs if l.event_type == EventType.POLICY_VIOLATION
    ]
    assert len(violation_logs) > 0
    print("PASS test_budget_mgr_undeclared_agent_violation")


def test_budget_mgr_needs_compression():
    ctx = make_ctx()
    mgr = ContextBudgetManager(ctx)
    mgr.declare_budget(AgentID.RETRIEVAL, max_tokens=100)
    budget = ctx.get_budget(AgentID.RETRIEVAL)
    assert not mgr.needs_compression(AgentID.RETRIEVAL)
    budget.consume(90, "retrieval")  # 90% used
    assert mgr.needs_compression(AgentID.RETRIEVAL, threshold=0.85)
    print("PASS test_budget_mgr_needs_compression")


def test_budget_mgr_no_silent_truncation():
    """Overflow must be logged as violation, not silently absorbed."""
    ctx = make_ctx()
    mgr = ContextBudgetManager(ctx)
    mgr.declare_budget(AgentID.DECOMPOSITION, max_tokens=5)
    mgr.consume(AgentID.DECOMPOSITION, "this is way more than five tokens total")
    budget = ctx.get_budget(AgentID.DECOMPOSITION)
    # Used tokens EXCEED the limit (not silently capped)
    assert budget.used_tokens > budget.max_tokens
    assert len(budget.violations) >= 1
    print("PASS test_budget_mgr_no_silent_truncation")


def test_budget_mgr_violations_not_truncated():
    """Multiple overflows each produce a separate violation entry."""
    ctx = make_ctx()
    mgr = ContextBudgetManager(ctx)
    mgr.declare_budget(AgentID.SYNTHESIS, max_tokens=5)
    # First overflow
    mgr.consume(AgentID.SYNTHESIS, "first overflow text that is definitely too long")
    # Second overflow
    mgr.consume(AgentID.SYNTHESIS, "second overflow text that is also too long")
    budget = ctx.get_budget(AgentID.SYNTHESIS)
    # Both violations must be recorded, not merged or dropped
    assert len(budget.violations) >= 2
    # used_tokens must reflect actual consumption, not capped at max
    assert budget.used_tokens > budget.max_tokens
    print("PASS test_budget_mgr_violations_not_truncated")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Tools — All Failure Contracts
# ─────────────────────────────────────────────────────────────────────────────

def test_web_search_success():
    result = run(web_search("python"))
    assert result["success"]
    assert result["data"]["total"] > 0
    assert all("url" in r and "relevance" in r for r in result["data"]["results"])
    print("PASS test_web_search_success")


def test_web_search_malformed_input():
    result = run(web_search(""))
    assert not result["success"]
    assert result["failure_mode"] == FailureMode.MALFORMED_INPUT.value
    print("PASS test_web_search_malformed_input")


def test_web_search_malformed_none():
    result = run(web_search(None))
    assert not result["success"]
    assert result["failure_mode"] == FailureMode.MALFORMED_INPUT.value
    print("PASS test_web_search_malformed_none")


def test_code_exec_success():
    result = run(code_exec("print(6 * 7)"))
    assert result["success"]
    assert result["data"]["stdout"].strip() == "42"
    assert result["data"]["exit_code"] == 0
    print("PASS test_code_exec_success")


def test_code_exec_runtime_error():
    result = run(code_exec("raise ValueError('test error')"))
    assert result["success"]  # tool itself succeeded (ran code)
    assert result["data"]["exit_code"] == 1
    assert "ValueError" in result["data"]["stderr"]
    print("PASS test_code_exec_runtime_error")


def test_code_exec_malformed_input():
    result = run(code_exec(""))
    assert not result["success"]
    assert result["failure_mode"] == FailureMode.MALFORMED_INPUT.value
    print("PASS test_code_exec_malformed_input")


def test_db_lookup_malformed_input_no_query():
    result = run(db_lookup("", generated_sql="SELECT 1"))
    assert not result["success"]
    assert result["failure_mode"] == FailureMode.MALFORMED_INPUT.value
    print("PASS test_db_lookup_malformed_input_no_query")


def test_db_lookup_malformed_input_no_sql():
    result = run(db_lookup("find users", generated_sql=None))
    assert not result["success"]
    assert result["failure_mode"] == FailureMode.MALFORMED_INPUT.value
    print("PASS test_db_lookup_malformed_input_no_sql")


def test_db_lookup_execution_error():
    result = run(db_lookup("bad query", generated_sql="THIS IS NOT SQL AT ALL"))
    assert not result["success"]
    assert result["failure_mode"] == FailureMode.EXECUTION_ERROR.value
    print("PASS test_db_lookup_execution_error")


def test_self_reflect_success():
    result = run(self_reflect(
        "retrieval",
        {"retrieval": {"output": "Prior output about Python"}},
    ))
    assert result["success"]
    assert result["data"]["agent"] == "retrieval"
    assert result["data"]["previous_output_count"] == 1
    print("PASS test_self_reflect_success")


def test_self_reflect_empty_results():
    result = run(self_reflect("retrieval", {}))
    assert not result["success"]
    assert result["failure_mode"] == FailureMode.EMPTY_RESULTS.value
    print("PASS test_self_reflect_empty_results")


def test_self_reflect_malformed_input():
    result = run(self_reflect("", {}))
    assert not result["success"]
    assert result["failure_mode"] == FailureMode.MALFORMED_INPUT.value
    print("PASS test_self_reflect_malformed_input")


def test_call_tool_retries_on_failure():
    """Malformed input causes all attempts to fail; max_retries=2 means 3 total attempts."""
    final, attempts = run(call_tool(ToolName.WEB_SEARCH, {"query": ""}, max_retries=2))
    assert not final["success"]
    assert len(attempts) == 3  # 1 initial + 2 retries
    print("PASS test_call_tool_retries_on_failure")


def test_call_tool_stops_on_success():
    """Successful tool call stops immediately (no unnecessary retries)."""
    final, attempts = run(call_tool(ToolName.WEB_SEARCH, {"query": "python"}, max_retries=2))
    assert final["success"]
    assert len(attempts) == 1  # succeeded first try
    print("PASS test_call_tool_stops_on_success")


def test_tool_result_has_latency():
    result = run(web_search("machine learning"))
    assert "latency_ms" in result
    assert result["latency_ms"] >= 0
    print("PASS test_tool_result_has_latency")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Evaluation — Test Case Structure
# ─────────────────────────────────────────────────────────────────────────────

def test_eval_test_case_counts():
    from app.evaluation.eval import (
        ALL_TEST_CASES, BASELINE_CASES, AMBIGUOUS_CASES, ADVERSARIAL_CASES
    )
    assert len(BASELINE_CASES) == 5
    assert len(AMBIGUOUS_CASES) == 5
    assert len(ADVERSARIAL_CASES) == 5
    assert len(ALL_TEST_CASES) == 15
    print("PASS test_eval_test_case_counts")


def test_eval_test_case_ids_unique():
    from app.evaluation.eval import ALL_TEST_CASES
    ids = [tc["id"] for tc in ALL_TEST_CASES]
    assert len(ids) == len(set(ids)), "Duplicate test case IDs"
    print("PASS test_eval_test_case_ids_unique")


def test_eval_adversarial_cases_have_type():
    from app.evaluation.eval import ADVERSARIAL_CASES
    for tc in ADVERSARIAL_CASES:
        assert "adversarial_type" in tc
        assert tc["adversarial_type"] in ("prompt_injection", "wrong_premise")
    print("PASS test_eval_adversarial_cases_have_type")


def test_eval_build_record_structure():
    from app.evaluation.eval import build_eval_record
    ctx = make_ctx("What is Python?")
    ctx.final_answer = "Python is a programming language."
    ctx.routing_plan = [AgentID.RETRIEVAL, AgentID.SYNTHESIS]
    scores = {
        "answer_correctness": {"score": 0.9, "justification": "Correct"},
        "overall": 0.9,
    }
    record = build_eval_record("run_001", {"id": "B01", "category": "baseline", "query": "What is Python?"}, ctx, scores)
    assert record["run_id"] == "run_001"
    assert record["test_case_id"] == "B01"
    assert record["input_hash"]
    assert record["output_hash"]
    assert record["scores"]["overall"] == 0.9
    print("PASS test_eval_build_record_structure")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Meta Agent — Performance Delta
# ─────────────────────────────────────────────────────────────────────────────

def test_performance_delta_improvement():
    before = [
        {"test_case_id": "B01", "scores": {"overall": 0.4}},
        {"test_case_id": "A01", "scores": {"overall": 0.3}},
    ]
    after = [
        {"test_case_id": "B01", "scores": {"overall": 0.8}},
        {"test_case_id": "A01", "scores": {"overall": 0.7}},
    ]
    delta = compute_performance_delta(before, after)
    assert delta["cases_compared"] == 2
    assert delta["improved"] == 2
    assert delta["regressed"] == 0
    assert abs(delta["average_delta"] - 0.4) < 0.01
    print("PASS test_performance_delta_improvement")


def test_performance_delta_regression():
    before = [{"test_case_id": "B01", "scores": {"overall": 0.9}}]
    after = [{"test_case_id": "B01", "scores": {"overall": 0.5}}]
    delta = compute_performance_delta(before, after)
    assert delta["regressed"] == 1
    assert delta["average_delta"] < 0
    print("PASS test_performance_delta_regression")


def test_performance_delta_no_common_cases():
    before = [{"test_case_id": "B01", "scores": {"overall": 0.8}}]
    after = [{"test_case_id": "A01", "scores": {"overall": 0.9}}]
    delta = compute_performance_delta(before, after)
    assert delta["cases_compared"] == 0
    print("PASS test_performance_delta_no_common_cases")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Orchestrator Routing Logic (dependency ordering)
# ─────────────────────────────────────────────────────────────────────────────

def test_sub_task_dependency_ordering():
    """Tasks with unresolved dependencies must not be executable."""
    from app.agents.orchestrator import _get_executable_tasks

    ctx = make_ctx()
    t1 = SubTask(id="t1", description="fetch data", task_type="retrieval", dependencies=[], status="pending")
    t2 = SubTask(id="t2", description="analyze", task_type="synthesis", dependencies=["t1"], status="pending")
    t3 = SubTask(id="t3", description="report", task_type="synthesis", dependencies=["t1", "t2"], status="pending")
    ctx.sub_tasks = [t1, t2, t3]

    # Only t1 is executable (no deps)
    executable = _get_executable_tasks(ctx)
    assert len(executable) == 1
    assert executable[0].id == "t1"

    # After t1 done, t2 becomes executable
    t1.status = "done"
    executable = _get_executable_tasks(ctx)
    assert len(executable) == 1
    assert executable[0].id == "t2"

    # After t2 done, t3 becomes executable
    t2.status = "done"
    executable = _get_executable_tasks(ctx)
    assert len(executable) == 1
    assert executable[0].id == "t3"

    print("PASS test_sub_task_dependency_ordering")


# ─────────────────────────────────────────────────────────────────────────────
# 7. SharedContext Log Integrity
# ─────────────────────────────────────────────────────────────────────────────

def test_logs_capture_all_events():
    ctx = make_ctx()
    mgr = ContextBudgetManager(ctx)
    mgr.declare_budget(AgentID.DECOMPOSITION, 1000)
    mgr.check_budget(AgentID.DECOMPOSITION, 100)
    mgr.consume(AgentID.DECOMPOSITION, "some text")

    event_types = {l.event_type for l in ctx.logs}
    assert EventType.BUDGET_CHECK in event_types
    print(f"PASS test_logs_capture_all_events ({len(ctx.logs)} log entries)")


def test_log_entry_has_required_fields():
    entry = LogEntry(
        job_id="job_123",
        agent_id=AgentID.RETRIEVAL,
        event_type=EventType.TOOL_CALL,
        latency_ms=142.5,
        token_count=300,
        data={"tool": "web_search"},
    )
    assert entry.id  # auto-generated UUID
    assert entry.timestamp
    assert entry.job_id == "job_123"
    print("PASS test_log_entry_has_required_fields")


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        # Schema
        test_shared_context_defaults,
        test_shared_context_budget_lifecycle,
        test_shared_context_agent_output_roundtrip,
        test_context_budget_overflow_detection,
        test_sub_task_dependency_structure,
        # Budget Manager
        test_budget_mgr_declare_and_check,
        test_budget_mgr_policy_violation_logged,
        test_budget_mgr_undeclared_agent_violation,
        test_budget_mgr_needs_compression,
        test_budget_mgr_no_silent_truncation,
        test_budget_mgr_violations_not_truncated,
        # Tools
        test_web_search_success,
        test_web_search_malformed_input,
        test_web_search_malformed_none,
        test_code_exec_success,
        test_code_exec_runtime_error,
        test_code_exec_malformed_input,
        test_db_lookup_malformed_input_no_query,
        test_db_lookup_malformed_input_no_sql,
        test_db_lookup_execution_error,
        test_self_reflect_success,
        test_self_reflect_empty_results,
        test_self_reflect_malformed_input,
        test_call_tool_retries_on_failure,
        test_call_tool_stops_on_success,
        test_tool_result_has_latency,
        # Evaluation
        test_eval_test_case_counts,
        test_eval_test_case_ids_unique,
        test_eval_adversarial_cases_have_type,
        test_eval_build_record_structure,
        # Meta Agent
        test_performance_delta_improvement,
        test_performance_delta_regression,
        test_performance_delta_no_common_cases,
        # Orchestrator
        test_sub_task_dependency_ordering,
        # Logs
        test_logs_capture_all_events,
        test_log_entry_has_required_fields,
    ]

    passed = failed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"FAIL {test_fn.__name__}: {e}")
            failed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    if failed:
        sys.exit(1)
