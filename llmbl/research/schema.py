"""The common template every finding must fit (pain point P2), plus the record
that carries a finding and its provenance through the pipeline (P3)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

CATEGORIES = ("demand_revenue", "margins_costs", "liquidity_leverage", "legal_regulatory", "competition",
              "operations_supply_chain", "guidance_outlook", "capital_allocation", "accounting_controls", "other")
METRIC_NAMES = ("revenue", "net_income", "operating_income", "gross_margin", "operating_margin",
                "operating_cash_flow", "eps", "debt", "cash")


class Evidence(BaseModel):
    model_config = ConfigDict(extra="ignore")
    passage_id: str = Field(max_length=20)
    quote: str = Field(min_length=15, max_length=700)


class MetricClaim(BaseModel):
    model_config = ConfigDict(extra="ignore")
    metric: Literal[METRIC_NAMES]  # type: ignore[valid-type]
    direction: Literal["up", "down"]


class Finding(BaseModel):
    """What the LLM may say. Bounded enums and ranges: whatever a filing (or an
    injected instruction) makes the model write, it can only land in one of
    these slots."""
    model_config = ConfigDict(extra="ignore")
    category: Literal[CATEGORIES]  # type: ignore[valid-type]
    change_type: Literal["added", "removed", "modified"]
    direction: Literal["positive", "negative", "neutral"]
    materiality: int = Field(ge=1, le=5)
    horizon: Literal["short", "medium", "long"] = "medium"
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    summary: str = Field(min_length=5, max_length=500)
    evidence: list[Evidence] = Field(default_factory=list, max_length=4)
    metric_claim: Optional[MetricClaim] = None


class FindingsReply(BaseModel):
    """A whole reply to an extraction prompt. With `research.structured_output`
    this is the schema the API enforces; Pydantic still checks every finding."""
    model_config = ConfigDict(extra="ignore")
    findings: list[Finding] = Field(default_factory=list)


@dataclass
class FindingRecord:
    """A finding plus where it came from and what the checks decided."""
    finding_id: str
    ticker: str
    accession: str            # the new filing
    prior_accession: str      # the filing it was compared with
    form: str
    filing_date: str
    report_date: str
    source_url: str
    category: str
    change_type: str
    direction: str
    materiality: int
    horizon: str
    confidence: float
    summary: str
    evidence: list[dict]
    metric_claim: dict | None
    llm: str = ""
    status: str = "unverified"      # verified | dropped | rejected_by_reviewer
    drop_reason: str = ""
    checks: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
