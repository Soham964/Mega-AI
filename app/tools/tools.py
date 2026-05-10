"""
Four tools with defined failure contracts.
Each tool returns a structured result even on failure.
Failure modes: timeout, empty_results, malformed_input, execution_error.
"""
import asyncio
import io
import logging
import os
import sqlite3
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Optional
from uuid import uuid4

from app.core.schema import FailureMode, ToolName

logger = logging.getLogger(__name__)

DB_PATH = os.environ.get("SQLITE_DB_PATH", "/data/mega_ai.db")
TOOL_TIMEOUT_SECONDS = int(os.environ.get("TOOL_TIMEOUT_SECONDS", "10"))


class ToolResult(dict):
    """Structured tool result with consistent schema."""

    @classmethod
    def success(cls, tool: ToolName, data: Any, latency_ms: float) -> "ToolResult":
        return cls(
            tool=tool.value,
            success=True,
            data=data,
            failure_mode=None,
            latency_ms=latency_ms,
        )

    @classmethod
    def failure(
        cls, tool: ToolName, mode: FailureMode, message: str, latency_ms: float
    ) -> "ToolResult":
        return cls(
            tool=tool.value,
            success=False,
            data=None,
            failure_mode=mode.value,
            error_message=message,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# Tool 1: Web Search Stub
# ---------------------------------------------------------------------------

_STUB_SEARCH_DB = {
    "python": [
        {
            "title": "Python Official Docs",
            "url": "https://docs.python.org/3/",
            "snippet": "Python 3.12 documentation and tutorials.",
            "relevance": 0.95,
        },
        {
            "title": "Real Python",
            "url": "https://realpython.com",
            "snippet": "Python tutorials for all skill levels.",
            "relevance": 0.82,
        },
    ],
    "machine learning": [
        {
            "title": "Scikit-learn",
            "url": "https://scikit-learn.org",
            "snippet": "Machine learning in Python.",
            "relevance": 0.93,
        },
        {
            "title": "Papers With Code",
            "url": "https://paperswithcode.com",
            "snippet": "Latest ML research with code.",
            "relevance": 0.88,
        },
    ],
    "default": [
        {
            "title": "Wikipedia",
            "url": "https://en.wikipedia.org",
            "snippet": "Encyclopedia article on the topic.",
            "relevance": 0.60,
        }
    ],
}


async def web_search(query: str, max_results: int = 5) -> ToolResult:
    """
    Web search stub. Returns structured results with source URLs and relevance scores.
    Failure contract:
    - malformed_input: query is empty or not a string
    - empty_results: no results found
    - timeout: simulated timeout (query contains 'TIMEOUT')
    """
    t0 = time.time()

    # Failure: malformed input
    if not query or not isinstance(query, str) or len(query.strip()) == 0:
        return ToolResult.failure(
            ToolName.WEB_SEARCH,
            FailureMode.MALFORMED_INPUT,
            "Query must be a non-empty string",
            (time.time() - t0) * 1000,
        )

    # Failure: simulated timeout
    if "TIMEOUT" in query.upper():
        await asyncio.sleep(TOOL_TIMEOUT_SECONDS + 1)  # will be cut by caller
        return ToolResult.failure(
            ToolName.WEB_SEARCH,
            FailureMode.TIMEOUT,
            f"Search timed out after {TOOL_TIMEOUT_SECONDS}s",
            (time.time() - t0) * 1000,
        )

    # Simulate network latency
    await asyncio.sleep(0.1)

    # Find best matching category
    q_lower = query.lower()
    results = _STUB_SEARCH_DB["default"]
    for key, entries in _STUB_SEARCH_DB.items():
        if key != "default" and key in q_lower:
            results = entries
            break

    results = results[:max_results]

    if not results:
        return ToolResult.failure(
            ToolName.WEB_SEARCH,
            FailureMode.EMPTY_RESULTS,
            f"No results found for query: {query!r}",
            (time.time() - t0) * 1000,
        )

    return ToolResult.success(
        ToolName.WEB_SEARCH,
        {"query": query, "results": results, "total": len(results)},
        (time.time() - t0) * 1000,
    )


# ---------------------------------------------------------------------------
# Tool 2: Code Execution Sandbox
# ---------------------------------------------------------------------------

async def code_exec(code: str, timeout: int = TOOL_TIMEOUT_SECONDS) -> ToolResult:
    """
    Runs Python snippets in a restricted sandbox.
    Returns stdout, stderr, exit_code.
    Failure contract:
    - malformed_input: code is empty
    - timeout: execution exceeded limit
    - execution_error: runtime exception
    """
    t0 = time.time()

    if not code or not isinstance(code, str) or len(code.strip()) == 0:
        return ToolResult.failure(
            ToolName.CODE_EXEC,
            FailureMode.MALFORMED_INPUT,
            "Code must be a non-empty string",
            (time.time() - t0) * 1000,
        )

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    exit_code = 0

    # Restricted globals - no file system, no network, no os
    _ALLOWED_BUILTINS = [
        "print", "len", "range", "enumerate", "zip", "map", "filter",
        "sorted", "reversed", "sum", "min", "max", "abs", "round",
        "int", "float", "str", "bool", "list", "dict", "set", "tuple",
        "type", "isinstance", "hasattr", "getattr", "repr", "format",
    ]
    import builtins as _builtins_module
    restricted_globals = {
        "__builtins__": {
            name: getattr(_builtins_module, name)
            for name in _ALLOWED_BUILTINS
            if hasattr(_builtins_module, name)
        }
    }

    try:
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(  # noqa: S102
                compile(code, "<sandbox>", "exec"),
                restricted_globals,
            )
    except TimeoutError:
        return ToolResult.failure(
            ToolName.CODE_EXEC,
            FailureMode.TIMEOUT,
            f"Execution timed out after {timeout}s",
            (time.time() - t0) * 1000,
        )
    except Exception as e:
        exit_code = 1
        stderr_buf.write(traceback.format_exc())

    return ToolResult.success(
        ToolName.CODE_EXEC,
        {
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "exit_code": exit_code,
        },
        (time.time() - t0) * 1000,
    )


# ---------------------------------------------------------------------------
# Tool 3: Structured Data Lookup (NL → SQL)
# ---------------------------------------------------------------------------

async def db_lookup(natural_language_query: str, generated_sql: Optional[str] = None) -> ToolResult:
    """
    Query local SQLite database via natural language (SQL generated by calling agent).
    Failure contract:
    - malformed_input: empty query
    - empty_results: no rows returned
    - execution_error: SQL syntax error
    """
    t0 = time.time()

    if not natural_language_query:
        return ToolResult.failure(
            ToolName.DB_LOOKUP,
            FailureMode.MALFORMED_INPUT,
            "Natural language query is required",
            (time.time() - t0) * 1000,
        )

    # The agent provides SQL; we execute it against our DB
    if not generated_sql:
        return ToolResult.failure(
            ToolName.DB_LOOKUP,
            FailureMode.MALFORMED_INPUT,
            "Agent must provide generated_sql for database execution",
            (time.time() - t0) * 1000,
        )

    try:
        # Ensure the directory exists (for /data/mega_ai.db in Docker)
        db_dir = os.path.dirname(DB_PATH)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(generated_sql)
        rows = [dict(r) for r in cursor.fetchall()]
        conn.close()
    except sqlite3.Error as e:
        return ToolResult.failure(
            ToolName.DB_LOOKUP,
            FailureMode.EXECUTION_ERROR,
            f"SQL error: {e}",
            (time.time() - t0) * 1000,
        )

    if not rows:
        return ToolResult.failure(
            ToolName.DB_LOOKUP,
            FailureMode.EMPTY_RESULTS,
            f"No rows returned for query: {natural_language_query!r}",
            (time.time() - t0) * 1000,
        )

    return ToolResult.success(
        ToolName.DB_LOOKUP,
        {
            "nl_query": natural_language_query,
            "sql": generated_sql,
            "rows": rows,
            "count": len(rows),
        },
        (time.time() - t0) * 1000,
    )


# ---------------------------------------------------------------------------
# Tool 4: Self-Reflection
# ---------------------------------------------------------------------------

async def self_reflect(
    agent_id: str,
    session_outputs: dict[str, Any],
    look_for: str = "contradictions",
) -> ToolResult:
    """
    Agent re-reads its own previous outputs to identify contradictions or gaps.
    Failure contract:
    - malformed_input: agent_id missing
    - empty_results: no previous outputs found
    """
    t0 = time.time()

    if not agent_id:
        return ToolResult.failure(
            ToolName.SELF_REFLECT,
            FailureMode.MALFORMED_INPUT,
            "agent_id is required",
            (time.time() - t0) * 1000,
        )

    own_outputs = [
        v for k, v in session_outputs.items() if k == agent_id
    ]

    if not own_outputs:
        return ToolResult.failure(
            ToolName.SELF_REFLECT,
            FailureMode.EMPTY_RESULTS,
            f"No previous outputs found for agent {agent_id!r}",
            (time.time() - t0) * 1000,
        )

    # Build a simple diff/analysis of prior output
    combined = "\n---\n".join(
        str(o.get("output", o)) for o in own_outputs if isinstance(o, dict)
    )

    analysis = {
        "agent": agent_id,
        "look_for": look_for,
        "previous_output_count": len(own_outputs),
        "combined_summary": combined[:1000],  # truncate for safety
        "note": "Agent should review this for self-identified contradictions",
    }

    return ToolResult.success(
        ToolName.SELF_REFLECT,
        analysis,
        (time.time() - t0) * 1000,
    )


# ---------------------------------------------------------------------------
# Tool dispatcher with retry logic
# ---------------------------------------------------------------------------

TOOL_FN = {
    ToolName.WEB_SEARCH: web_search,
    ToolName.CODE_EXEC: code_exec,
    ToolName.DB_LOOKUP: db_lookup,
    ToolName.SELF_REFLECT: self_reflect,
}


async def call_tool(
    tool: ToolName,
    kwargs: dict[str, Any],
    max_retries: int = 2,
) -> tuple[ToolResult, list[ToolResult]]:
    """
    Calls a tool with up to max_retries retries.
    Returns (final_result, all_attempts).
    The calling agent decides whether to accept or reject the result.
    """
    fn = TOOL_FN[tool]
    attempts: list[ToolResult] = []

    for attempt in range(max_retries + 1):
        try:
            result = await asyncio.wait_for(fn(**kwargs), timeout=TOOL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            result = ToolResult.failure(
                tool,
                FailureMode.TIMEOUT,
                f"Tool {tool.value} timed out (attempt {attempt + 1})",
                TOOL_TIMEOUT_SECONDS * 1000,
            )

        attempts.append(result)
        if result["success"]:
            break
        if attempt < max_retries:
            logger.info(f"Tool {tool.value} failed (attempt {attempt + 1}), retrying...")

    return attempts[-1], attempts
