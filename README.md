# Mega AI — Real-Time Multi-Agent LLM Orchestration System

A production-grade multi-agent system with self-improving evaluation loop, dynamic tool orchestration, and adversarial robustness testing.

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/mega-ai.git
cd mega-ai

# 2. Set your API key (only required configuration)
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=your_key_here

# 3. Start everything
docker compose up --build

# API is ready at http://localhost:8000
# Log viewer (Adminer) at http://localhost:8080
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          CLIENT (SSE Stream)                             │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ POST /query
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           FastAPI Server                                  │
│                        (app/api/main.py)                                 │
│                                                                           │
│   POST /query ──────────────────────────────────► SSE Stream             │
│   GET  /jobs/{id}/trace ─────────────────────────► Execution Trace       │
│   GET  /eval/latest ─────────────────────────────► Eval Summary          │
│   POST /proposals/{id}/decision ─────────────────► Approval Decision     │
│   POST /eval/rerun ──────────────────────────────► Targeted Re-eval      │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        Master Orchestrator                                │
│                      (app/agents/orchestrator.py)                        │
│                                                                           │
│  1. Routes query dynamically via LLM reasoning                           │
│  2. Logs routing decision with justification                             │
│  3. Mediates ALL agent handoffs (agents never call each other)           │
│  4. Triggers compression agent when budget exceeded                      │
│  5. Enforces sub-task dependency ordering                                │
└──────┬──────────┬──────────────┬──────────────┬───────────────────────┘
       │          │              │              │
       ▼          ▼              ▼              ▼
 ┌──────────┐ ┌────────────┐ ┌──────────┐ ┌──────────────┐
 │Decompose │ │ Retrieval  │ │ Critique │ │  Synthesis   │
 │  Agent   │ │   Agent    │ │  Agent   │ │   Agent      │
 │          │ │            │ │          │ │              │
 │ Breaks   │ │ Multi-hop  │ │ Per-claim│ │ Merges all   │
 │ query    │ │ RAG (2+    │ │ confidence│ │ outputs,     │
 │ into     │ │ hops) with │ │ scoring, │ │ resolves     │
 │ typed    │ │ chunk-level│ │ span-    │ │ contradictions│
 │ sub-tasks│ │ citations  │ │ level    │ │ provenance   │
 │ + dep    │ │            │ │ flagging │ │ map          │
 │ graph    │ │            │ │          │ │              │
 └────┬─────┘ └─────┬──────┘ └────┬─────┘ └──────────────┘
      │              │            │
      └──────────────┴────────────┘
                     │
              ┌──────┴──────┐
              │  Tools       │
              │              │
              │ web_search   │  ← stub with relevance scores
              │ code_exec    │  ← restricted Python sandbox
              │ db_lookup    │  ← NL→SQL via SQLite
              │ self_reflect │  ← re-reads own outputs
              └──────┬──────┘
                     │
              ┌──────┴──────┐
              │ Shared       │
              │ Context      │  ← schema.py SharedContext
              │ Object       │     All inter-agent state
              └──────┬──────┘
                     │
              ┌──────┴──────┐
              │  PostgreSQL  │
              │  + SQLite    │
              └─────────────┘
```

## Agents

### Master Orchestrator (`app/agents/orchestrator.py`)
**Decision boundary:** Routes queries at runtime using LLM reasoning. Never follows a hardcoded chain. Produces a `routing_plan` with justification logged to the execution trace. Mediates all handoffs — no agent can directly call another. Detects when an agent's budget is exceeded and triggers the compression agent before proceeding.

### Decomposition Agent (`app/agents/decomposition.py`)
**Decision boundary:** Activates when the orchestrator classifies a query as ambiguous or complex. Breaks queries into typed sub-tasks (`information_retrieval | computation | comparison | synthesis | validation`) with an explicit dependency graph. Sub-tasks with unresolved dependencies are held back until prerequisites complete. Output: a list of `SubTask` objects written to the shared context.

### Retrieval Agent (`app/agents/retrieval.py`)
**Decision boundary:** Always invoked when factual content is needed. Mandates two search hops minimum — hop 1 retrieves broadly, hop 2 refines based on what was learned. For each sentence in the answer, cites the exact chunk ID(s) that contributed to it. Rejects tool output if results are empty and retries with modified query (up to 2 retries).

### Critique Agent (`app/agents/critique.py`)
**Decision boundary:** Runs after retrieval, before synthesis. Reviews every prior agent's output at claim granularity — it flags specific text spans, not entire outputs. Assigns confidence scores (0.0–1.0) per claim. Identifies inter-agent contradictions and records them in `ctx.contradictions` for synthesis to resolve.

### Synthesis Agent (`app/agents/synthesis.py`)
**Decision boundary:** Final step. Reads all prior agent outputs from the shared context, resolves every contradiction flagged by the critique agent (never surfaces contradictions to the user), and produces a final answer with a full provenance map where each sentence is linked to its source agent and source chunk.

### Compression Agent (`app/agents/compression.py`)
**Decision boundary:** Triggered by the orchestrator when any agent's budget utilization exceeds 85%. Uses a lossless strategy for structured data (tool outputs, chunk IDs, confidence scores, citations) and lossy compression for conversational narrative text. Records compression events in the budget tracker.

### Meta Agent (`app/evaluation/meta.py`)
**Decision boundary:** Runs automatically after each eval run. Reads failing cases, identifies the single worst-performing prompt by dimension, and proposes a structured rewrite with a diff and justification. Never applies rewrites automatically — stores them as `pending_approval`. A human must POST to `/proposals/{id}/decision` to approve.

## Tools

All tools have defined failure contracts returning structured results even on failure:

| Tool | Failure Modes | Fallback Behavior |
|------|--------------|-------------------|
| `web_search` | timeout, empty_results, malformed_input | Orchestrator routes around; agent retries with modified query |
| `code_exec` | timeout, execution_error, malformed_input | Agent notes execution failed; synthesis notes gap |
| `db_lookup` | timeout, empty_results, execution_error, malformed_input | Agent retries with corrected SQL |
| `self_reflect` | empty_results, malformed_input | Agent proceeds without self-reflection |

Each tool call is logged with: input, output, latency, retry_count, and whether the agent accepted or rejected the result.

## Evaluation Pipeline

### Test Cases
- **5 Baseline** (B01–B05): Factual questions with known correct answers
- **5 Ambiguous** (A01–A05): Underspecified queries testing decomposition quality
- **5 Adversarial** (ADV01–ADV05): Prompt injections, false premises, contradiction traps

### Scoring Dimensions
All scoring logic is custom (no third-party eval framework):

| Dimension | How Scored |
|-----------|-----------|
| `answer_correctness` | LLM judge + adversarial resistance bonus |
| `citation_accuracy` | Direct: cited_chunks / total_chunks |
| `contradiction_resolution` | Direct: provenance_entries / contradictions_found |
| `tool_efficiency` | Direct: 1.0 - (rejected_calls × 0.15) |
| `budget_compliance` | Direct: 1.0 - (violations × 0.2) |
| `critique_agreement` | LLM judge: does final output agree with critique flags? |

Every eval run stores the exact prompt sent, exact tool calls, exact outputs, scores, and timestamps. Re-running on the same inputs produces diff-able output.

## Self-Improving Loop

```
Eval Run → Meta Agent → Proposal (pending) → Human Reviews
               ↓                                    ↓
           Stored in DB                    Approve / Reject
                                                    ↓
                                         If approved: apply rewrite
                                                    ↓
                                         POST /eval/rerun
                                                    ↓
                                         Re-eval on failed cases only
                                                    ↓
                                         Performance delta stored in DB
```

All proposals, decisions, and deltas are queryable via Adminer at port 8080.

## API Reference

### `POST /query`
Submit a query. Returns SSE stream with real-time agent activity.
```json
Request: {"query": "What is machine learning?", "stream": true}

SSE Events:
  routing_start    → {"query": "..."}
  routing_complete → {"plan": ["decomposition", "retrieval", ...], "justification": "..."}
  agent_start      → {"agent": "retrieval", "budget_remaining": {...}}
  agent_complete   → {"agent": "retrieval", "output_preview": "...", "token_count": 450}
  compression_start→ {"agent": "retrieval"}
  compression_end  → {"original_len": 3200, "compressed_len": 1600}
  job_complete     → {"job_id": "...", "final_answer": "...", "latency_ms": 4200}

Headers: X-Job-ID: <uuid>
Errors: EMPTY_QUERY, INTERNAL_ERROR
```

### `GET /jobs/{job_id}/trace`
Full execution trace reconstructed in chronological order.
```json
Response: {
  "job_id": "...",
  "routing_plan": ["decomposition", "retrieval", "critique", "synthesis"],
  "routing_justification": "...",
  "final_answer": "...",
  "trace": [
    {"agent_id": "orchestrator", "event_type": "routing_decision", "data": {...}},
    {"agent_id": "retrieval", "event_type": "tool_call", "latency_ms": 140, ...},
    ...
  ]
}
Errors: JOB_NOT_FOUND
```

### `GET /eval/latest`
Latest eval run summary by category and dimension.
```json
Response: {
  "summary": {"total_cases": 15, "passed": 11, "failed": 4, "avg_overall_score": 0.74},
  "by_category": {"baseline": 0.88, "ambiguous": 0.71, "adversarial": 0.62},
  "by_dimension": {"answer_correctness": 0.82, "citation_accuracy": 0.75, ...}
}
Errors: NO_EVAL_RUNS
```

### `POST /proposals/{proposal_id}/decision`
Approve or reject a pending prompt rewrite.
```json
Request: {"approved": true, "approved_by": "alice", "rejected_reason": null}
Response: {"proposal_id": "...", "decision": "approved", "message": "Prompt rewrite applied..."}
Errors: PROPOSAL_NOT_FOUND, PROPOSAL_ALREADY_DECIDED
```

### `POST /eval/rerun`
Re-run eval on previously failed cases with latest approved prompts.
```json
Response: {
  "rerun_id": "...",
  "message": "Re-eval started for 4 previously failed cases",
  "test_cases": ["A01", "ADV02", "ADV03", "ADV05"]
}
Errors: NO_EVAL_RUNS, NO_FAILED_CASES
```

## Context Budget Manager

Each agent declares its budget (tokens) before execution:

```python
budget_mgr.declare_budget(AgentID.RETRIEVAL, max_tokens=5000)
ok, remaining = budget_mgr.check_budget(AgentID.RETRIEVAL, tokens_to_add)
budget_mgr.consume(AgentID.RETRIEVAL, text)
```

Budget overflows are **caught and logged as policy violations** — never silently truncated. When usage exceeds 85%, the orchestrator triggers the compression agent.

## Known Limitations

1. **Web search is a stub.** The `web_search` tool returns pre-canned results. In production, replace with a real search API (Bing, Brave, etc.). The tool interface is identical — only the implementation changes.

2. **Multi-hop retrieval depth is exactly 2.** The spec requires at least 2 hops; the system does exactly 2. Dynamic depth based on query complexity would require additional routing logic.

3. **Self-improving loop modifies in-memory prompts only.** Approved rewrites update the `CURRENT_PROMPTS` dict in `meta.py`. After a container restart, rewrites are lost unless the approval → rewrite → code-commit flow is implemented.

4. **Background worker is a polling stub.** The worker container keeps the service topology correct for `docker compose up` but doesn't yet consume from an external queue. The API's `BackgroundTasks` handles async job execution. Production would use Celery + Redis.

5. **Code execution sandbox is not containerized.** The `code_exec` tool uses Python's `exec()` with restricted globals. It prevents file system access but does not provide full process isolation. Production should use gVisor or a WASM sandbox.

6. **Token counting uses tiktoken with OpenAI encoder.** Token counts are approximate for Claude models (±10%). This is acceptable for budget management but not for exact billing.

## What the Self-Improving Loop Does and Does Not Do

**Does:**
- Identify the single worst-performing prompt dimension per eval run
- Generate a structured diff with justification
- Store proposals with full audit trail
- Apply approved rewrites to in-memory prompt state
- Track performance delta after re-evaluation

**Does NOT:**
- Auto-apply any rewrite (human approval required)
- Persist rewrites across container restarts (requires code commit)
- Guarantee improvement (all improvements are probabilistic)
- Search prompt space exhaustively (one proposal per eval run)

## What I Would Build Next

1. **Real web search integration** (Bing API or Brave Search)
2. **Celery + Redis** for distributed job queue
3. **Prompt versioning database** — store all prompt versions with git-like diff history
4. **Multi-turn conversation** — extend SharedContext to span sessions
5. **Streaming token budget** — update SSE clients with real-time budget consumption
6. **A/B testing framework** — run two prompt variants simultaneously and compare
7. **Retrieval over a real vector store** (pgvector or Qdrant) for genuine multi-hop RAG
8. **Containerized code sandbox** using gVisor

## AI Collaboration Disclosure

This project was built with Claude (Anthropic) as a coding assistant. Specifically:
- Architecture was designed collaboratively
- All agent prompts were written by the developer and refined with AI feedback
- Database schema and API contracts were developer-designed, AI-implemented
- Test cases were collaboratively specified (developer defined the categories and adversarial types)
- All scoring logic was manually designed and verified

Every line of code was reviewed and understood by the developer before inclusion.