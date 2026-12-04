"""Strict schemas for model candidates, routing requests, and benchmark summaries."""
from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ApproachKind = Literal["prompt_rag", "direct_inference"]
DeploymentKind = Literal["managed_api", "self_hosted_open_weight"]


def _non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _finite_non_negative(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, not bool")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field_name} must be finite and non-negative")
    return number


class ModelCandidate(BaseModel):
    """Inference approach, deployment, fine-tuning, pricing, and privacy are independent dimensions."""
    model_config = ConfigDict(extra="forbid", strict=True)
    model_id: str = Field(min_length=1)
    approach: ApproachKind
    deployment: DeploymentKind
    is_fine_tuned: bool = False
    max_complexity_tier: int
    approved_for_restricted_data: bool = False
    estimated_p95_latency_ms: float
    input_cost_per_1k_tokens_usd: float
    output_cost_per_1k_tokens_usd: float

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        return _non_blank(value, "model_id")

    @field_validator("max_complexity_tier")
    @classmethod
    def validate_tier(cls, value: int) -> int:
        tier = _positive_int(value, "max_complexity_tier")
        if tier > 5:
            raise ValueError("max_complexity_tier must be between 1 and 5")
        return tier

    @field_validator("estimated_p95_latency_ms", "input_cost_per_1k_tokens_usd",
                     "output_cost_per_1k_tokens_usd")
    @classmethod
    def validate_numeric(cls, value: float, info) -> float:
        return _finite_non_negative(value, info.field_name)


class RoutingRequest(BaseModel):
    """Task complexity, data classification, latency, and cost constraints."""
    model_config = ConfigDict(extra="forbid", strict=True)
    request_id: str = Field(min_length=1)
    complexity_tier: int
    requires_private_hosting: bool = False
    contains_restricted_data: bool = False
    max_p95_latency_ms: float
    max_cost_usd: float
    estimated_input_tokens: int
    estimated_output_tokens: int

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, value: str) -> str:
        return _non_blank(value, "request_id")

    @field_validator("complexity_tier")
    @classmethod
    def validate_complexity(cls, value: int) -> int:
        tier = _positive_int(value, "complexity_tier")
        if tier > 5:
            raise ValueError("complexity_tier must be between 1 and 5")
        return tier

    @field_validator("estimated_input_tokens")
    @classmethod
    def validate_input_tokens(cls, value: int) -> int:
        return _positive_int(value, "estimated_input_tokens")

    @field_validator("estimated_output_tokens")
    @classmethod
    def validate_output_tokens(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("estimated_output_tokens must be a non-negative integer")
        return value

    @field_validator("max_p95_latency_ms", "max_cost_usd")
    @classmethod
    def validate_limits(cls, value: float, info) -> float:
        return _finite_non_negative(value, info.field_name)


class RoutingDecision(BaseModel):
    """Selected route or explicit rejection."""
    model_config = ConfigDict(extra="forbid", strict=True)
    request_id: str = Field(min_length=1)
    routed: bool
    selected_model_id: str | None = None
    approach: ApproachKind | None = None
    estimated_cost_usd: float = 0.0
    estimated_p95_latency_ms: float = 0.0
    reason_code: Literal["NO_CANDIDATES", "NO_ELIGIBLE_CANDIDATE"] | None = None
    reason: str = Field(min_length=1)
    reason_detail: str | None = None

    @field_validator("request_id", "reason")
    @classmethod
    def validate_strings(cls, value: str, info) -> str:
        return _non_blank(value, info.field_name)

    @field_validator("estimated_cost_usd", "estimated_p95_latency_ms")
    @classmethod
    def validate_metrics(cls, value: float, info) -> float:
        return _finite_non_negative(value, info.field_name)

    @model_validator(mode="after")
    def validate_route_state(self):
        if self.routed:
            if self.selected_model_id is None or not self.selected_model_id.strip() or self.approach is None:
                raise ValueError("routed decisions require a non-blank selected_model_id and an approach")
            if self.reason_code is not None or self.reason_detail is not None:
                raise ValueError("routed decisions must not contain rejection fields")
        else:
            if self.reason_code is None:
                raise ValueError("rejected decisions require a stable reason_code")
            if self.selected_model_id is not None or self.approach is not None:
                raise ValueError("rejected decisions must not select a model or approach")
            if self.estimated_cost_usd != 0.0 or self.estimated_p95_latency_ms != 0.0:
                raise ValueError("rejected decisions must have zero estimated cost and latency")
        return self


class RoutingBenchmarkSummary(BaseModel):
    """Consistent batch counts, cost, latency, route distribution, and rejection reasons."""
    model_config = ConfigDict(extra="forbid", strict=True)
    total_requests: int = Field(ge=1)
    routed_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    total_estimated_cost_usd: float
    average_routed_p95_latency_ms: float
    max_routed_p95_latency_ms: float
    approach_counts: dict[str, int]
    rejection_reasons: dict[str, int]
    decisions: list[RoutingDecision] = Field(min_length=1)

    @field_validator("total_estimated_cost_usd", "average_routed_p95_latency_ms",
                     "max_routed_p95_latency_ms")
    @classmethod
    def validate_summary_metrics(cls, value: float, info) -> float:
        return _finite_non_negative(value, info.field_name)

    @model_validator(mode="after")
    def validate_summary(self):
        routed = [item for item in self.decisions if item.routed]
        rejected = [item for item in self.decisions if not item.routed]
        if self.total_requests != len(self.decisions):
            raise ValueError("total_requests must equal decisions length")
        if self.routed_count != len(routed) or self.rejected_count != len(rejected):
            raise ValueError("routed/rejected counts must match decisions")
        if self.routed_count + self.rejected_count != self.total_requests:
            raise ValueError("routed_count + rejected_count must equal total_requests")
        if len({item.request_id for item in self.decisions}) != len(self.decisions):
            raise ValueError("decision request_id values must be unique")
        expected_cost = sum(item.estimated_cost_usd for item in routed)
        if not math.isclose(self.total_estimated_cost_usd, expected_cost, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("total estimated cost must equal routed decision costs")
        expected_approaches: dict[str, int] = {}
        for item in routed:
            key = item.approach
            expected_approaches[key] = expected_approaches.get(key, 0) + 1
        if self.approach_counts != expected_approaches:
            raise ValueError("approach_counts must match routed decisions")
        expected_reasons: dict[str, int] = {}
        for item in rejected:
            expected_reasons[item.reason_code] = expected_reasons.get(item.reason_code, 0) + 1
        if self.rejection_reasons != expected_reasons:
            raise ValueError("rejection_reasons must match rejected decisions")
        latencies = [item.estimated_p95_latency_ms for item in routed]
        expected_avg = sum(latencies) / len(latencies) if latencies else 0.0
        expected_max = max(latencies, default=0.0)
        if not math.isclose(self.average_routed_p95_latency_ms, expected_avg, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("average routed latency does not match decisions")
        if not math.isclose(self.max_routed_p95_latency_ms, expected_max, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("maximum routed latency does not match decisions")
        return self
