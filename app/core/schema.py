"""
Shared context schema for inter-agent communication.
All agents communicate exclusively through this schema via the orchestrator.
"""
from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class AgentID(str, Enum):
    ORCHESTRATOR = "orchestrator"
    DECOMPOSITION = "decomposition"
    RETRIEVAL = "retrieval"
    CRITIQUE = "critique"
    SYNTHESIS = "synthesis"
    COMPRESSION = "compression"
    META = "meta"


class EventType(str, Enum):
    AGENT_START = "agent_start"
    AGENT_END = "agent_end"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    CONTEXT_OVERFLOW = "context_overflow"
    POLICY_VIOLATION = "policy_violation"
    HANDOFF = "handoff"
    TOKEN_STREAM = "token_stream"
    BUDGET_CHECK = "budget_check"
    ROUTING_DECISION = "routing_decision"
    ERROR = "error"


class ToolName(str, Enum):
    WEB_SEARCH = "web_search"
    CODE_EXEC = "code_exec"
    DB_LOOKUP = "db_lookup"
    SELF_REFLECT = "self_reflect"


class FailureMode(str, Enum):
    TIMEOUT = "timeout"
    EMPTY_RESULTS = "empty_results"
    MALFORMED_INPUT = "malformed_input"
    EXECUTION_ERROR = "execution_error"
    RETRY_EXHAUSTED = "retry_exhausted"


class ToolCall(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    tool: ToolName
    input: dict[str, Any]
    output: Optional[dict[str, Any]] = None
    failure_mode: Optional[FailureMode] = None
    latency_ms: Optional[float] = None
    accepted: Optional[bool] = None
    rejection_reason: Optional[str] = None
    retry_count: int = 0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class Claim(BaseModel):
    """A single claim from an agent output that can be evaluated"""
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    source_agent: AgentID
    source_chunk_ids: list[str] = Field(default_factory=list)
    flagged: bool = False
    flag_reason: Optional[str] = None


class SubTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    description: str
    task_type: str
    dependencies: list[str] = Field(default_factory=list)
    status: str = "pending"  # pending | running | done | failed
    result: Optional[str] = None


class RetrievedChunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    source_url: Optional[str] = None
    relevance_score: float = Field(ge=0.0, le=1.0)
    used_in_answer: bool = False
    contribution_note: Optional[str] = None


class ProvenanceEntry(BaseModel):
    sentence: str
    source_agent: AgentID
    source_chunk_ids: list[str] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)


class ContextBudget(BaseModel):
    max_tokens: int
    used_tokens: int = 0
    compressed_at: list[int] = Field(default_factory=list)  # token counts when compression happened
    violations: list[str] = Field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.max_tokens - self.used_tokens

    def check(self, tokens_to_add: int) -> bool:
        return (self.used_tokens + tokens_to_add) <= self.max_tokens

    def consume(self, tokens: int, agent: str) -> None:
        if not self.check(tokens):
            self.violations.append(
                f"{agent} attempted to consume {tokens} tokens (remaining: {self.remaining})"
            )
        self.used_tokens += tokens


class AgentOutput(BaseModel):
    agent: AgentID
    output: str
    claims: list[Claim] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    sub_tasks: list[SubTask] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    provenance: list[ProvenanceEntry] = Field(default_factory=list)
    token_count: int = 0
    latency_ms: float = 0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class LogEntry(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    job_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    agent_id: AgentID
    event_type: EventType
    input_hash: Optional[str] = None
    output_hash: Optional[str] = None
    latency_ms: Optional[float] = None
    token_count: Optional[int] = None
    policy_violations: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)


class SharedContext(BaseModel):
    """
    The single shared context object that all agents read from and write to.
    Agents never call each other directly - the orchestrator mediates all
    reads/writes to this object.
    """
    job_id: str = Field(default_factory=lambda: str(uuid4()))
    original_query: str
    routing_plan: list[AgentID] = Field(default_factory=list)
    routing_justification: str = ""
    agent_outputs: dict[str, AgentOutput] = Field(default_factory=dict)
    sub_tasks: list[SubTask] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    all_claims: list[Claim] = Field(default_factory=list)
    contradictions: list[dict[str, Any]] = Field(default_factory=list)
    final_answer: Optional[str] = None
    provenance_map: list[ProvenanceEntry] = Field(default_factory=list)
    budgets: dict[str, ContextBudget] = Field(default_factory=dict)
    logs: list[LogEntry] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    status: str = "pending"  # pending | running | done | failed
    error: Optional[str] = None

    def get_budget(self, agent: AgentID) -> Optional[ContextBudget]:
        return self.budgets.get(agent.value)

    def declare_budget(self, agent: AgentID, max_tokens: int) -> ContextBudget:
        budget = ContextBudget(max_tokens=max_tokens)
        self.budgets[agent.value] = budget
        return budget

    def add_log(self, entry: LogEntry) -> None:
        self.logs.append(entry)

    def get_agent_output(self, agent: AgentID) -> Optional[AgentOutput]:
        return self.agent_outputs.get(agent.value)

    def set_agent_output(self, output: AgentOutput) -> None:
        self.agent_outputs[output.agent.value] = output
