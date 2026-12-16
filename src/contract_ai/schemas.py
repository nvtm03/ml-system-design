"""Pydantic v2 schemas for contract decomposition, risk analysis, LLM responses, and API contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DocType = Literal["consent", "privacy", "terms", "unknown"]
Severity = Literal["low", "medium", "high", "critical"]
AnalysisMode = Literal["local", "llm"]


class Block(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    block_type: str
    title: str
    summary: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str


class Edge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source_id: str
    target_id: str
    relation: Literal["contradiction", "potential_conflict", "dependency", "exception", "cross_reference"]
    description: str


class DecisionChecks(BaseModel):
    model_config = ConfigDict(extra="forbid")

    applies_to_block: bool
    explicit_adverse_trigger: bool
    not_mitigated_by_supplied_exception: bool
    context_sufficient: bool
    quote_includes_action_and_trigger: bool


class LegalNormRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    law_code: str
    article: str
    part: str
    edition_date: str
    fine_range: str


class RiskFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    block_id: str
    criterion_id: str
    category: str
    severity: Severity
    quote: str
    quote_start: int = Field(ge=0)
    quote_end: int = Field(ge=0)
    reason: str
    safe_alternative: str
    legal_norm: LegalNormRef
    decision_checks: DecisionChecks
    related_block_ids: list[str] = Field(default_factory=list)


class OpenQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    block_id: str
    criterion_id: str
    category: str
    quote: str
    missing_fact: str
    question_for_lawyer: str


class LLMBlockRiskItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    block_id: str
    criterion_id: str
    severity: Severity
    quote: str = Field(min_length=5)
    reason: str = Field(min_length=5)
    safe_alternative: str = Field(min_length=5)


class LLMOpenQuestionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    block_id: str
    criterion_id: str
    quote: str = Field(min_length=3)
    missing_fact: str = Field(min_length=5)
    question_for_lawyer: str = Field(min_length=5)


class LLMBlockAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risks: list[LLMBlockRiskItem] = Field(default_factory=list)
    open_questions: list[LLMOpenQuestionItem] = Field(default_factory=list)


class CuadPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str
    score: float
    threshold: float


class DecomposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=20, max_length=120_000)
    doc_type: DocType = "unknown"
    mask_pii_data: bool = True
    include_cuad_tags: bool = False

    @field_validator("text")
    @classmethod
    def check_meaningful(cls, value: str) -> str:
        if len(value.strip()) < 20:
            raise ValueError("Текст договора должен содержать не менее 20 непробельных символов.")
        return value


class DecomposeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    doc_type: DocType
    methodology_version: str
    cached: bool = False
    pii_masked_count: int = 0
    lossless_coverage: bool = True
    blocks: list[Block]
    missing_blocks: list[str]
    edges: list[Edge]
    cuad_tags: list[CuadPrediction] = Field(default_factory=list)
    latency_ms: float = 0.0


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=20, max_length=120_000)
    doc_type: DocType = "unknown"
    mode: AnalysisMode = "local"
    fallback: bool = True
    mask_pii_data: bool = True
    include_cuad_tags: bool = False

    @field_validator("text")
    @classmethod
    def check_meaningful(cls, value: str) -> str:
        if len(value.strip()) < 20:
            raise ValueError("Текст договора должен содержать не менее 20 непробельных символов.")
        return value


class AnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    doc_type: DocType
    mode_requested: AnalysisMode
    mode_used: str
    methodology_version: str
    cached: bool = False
    pii_masked_count: int = 0
    blocks: list[Block]
    missing_blocks: list[str]
    edges: list[Edge]
    risks: list[RiskFinding]
    open_questions: list[OpenQuestion]
    cuad_tags: list[CuadPrediction] = Field(default_factory=list)
    disclaimer: str
    latency_ms: float = 0.0
