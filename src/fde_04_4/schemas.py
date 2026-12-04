"""Strict Pydantic v2 schemas for model candidates, routing requests, and summaries."""

from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

ApproachKind = Literal["prompt_rag", "fine_tuned", "open_weight_self_hosted"]


def _require_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _require_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, not bool")
    if value < 1:
        raise ValueError(f"{field_name} must be at least 1")
    return value


def _require_finite_non_negative(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, not bool")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{field_name} must be a non-negative finite number")
    return numeric


class ModelCandidate(BaseModel):
    """Candidate model profile with capability, latency, pricing, and privacy attributes."""

    model_config = ConfigDict(extra="forbid", strict=True)

    model_id: str = Field(min_length=1)
    approach: ApproachKind
    max_complexity_tier: int
    self_hosted_private: bool = False
    estimated_p95_latency_ms: float
    input_cost_per_1k_tokens_usd: float
    output_cost_per_1k_tokens_usd: float

    @field_validator("model_id")
    @classmethod
    def _validate_model_id(cls, value: str) -> str:
        return _require_non_blank(value, "model_id")

    @field_validator("max_complexity_tier")
    @classmethod
    def _validate_tier(cls, value: int) -> int:
        tier = _require_positive_int(value, "max_complexity_tier")
        if tier > 5:
            raise ValueError("max_complexity_tier must be between 1 and 5")
        return tier

    @field_validator(
        "estimated_p95_latency_ms",
        "input_cost_per_1k_tokens_usd",
        "output_cost_per_1k_tokens_usd",
    )
    @classmethod
    def _validate_non_negative(cls, value: float, info) -> float:
        return _require_finite_non_negative(value, info.field_name)


class RoutingRequest(BaseModel):
    """Incoming task request with complexity, privacy, latency, and cost constraints."""

    model_config = ConfigDict(extra="forbid", strict=True)

    request_id: str = Field(min_length=1)
    complexity_tier: int
    requires_private_hosting: bool = False
    max_p95_latency_ms: float
    max_cost_usd: float
    estimated_input_tokens: int
    estimated_output_tokens: int

    @field_validator("request_id")
    @classmethod
    def _validate_request_id(cls, value: str) -> str:
        return _require_non_blank(value, "request_id")

    @field_validator("complexity_tier")
    @classmethod
    def _validate_complexity(cls, value: int) -> int:
        tier = _require_positive_int(value, "complexity_tier")
        if tier > 5:
            raise ValueError("complexity_tier must be between 1 and 5")
        return tier

    @field_validator("estimated_input_tokens", "estimated_output_tokens")
    @classmethod
    def _validate_tokens(cls, value: int, info) -> int:
        return _require_positive_int(value, info.field_name)

    @field_validator("max_p95_latency_ms", "max_cost_usd")
    @classmethod
    def _validate_limits(cls, value: float, info) -> float:
        return _require_finite_non_negative(value, info.field_name)


class RoutingDecision(BaseModel):
    """Selected route or explicit rejection reason for a routing request."""

    model_config = ConfigDict(extra="forbid", strict=True)

    request_id: str = Field(min_length=1)
    routed: bool
    selected_model_id: str | None = None
    approach: ApproachKind | None = None
    estimated_cost_usd: float = 0.0
    estimated_p95_latency_ms: float = 0.0
    reason: str = Field(min_length=1)

    @field_validator("request_id", "reason")
    @classmethod
    def _validate_strings(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("estimated_cost_usd", "estimated_p95_latency_ms")
    @classmethod
    def _validate_metrics(cls, value: float, info) -> float:
        return _require_finite_non_negative(value, info.field_name)


class RoutingBenchmarkSummary(BaseModel):
    """Batch summary of routing outcomes, costs, and rejections."""

    model_config = ConfigDict(extra="forbid", strict=True)

    total_requests: int = Field(ge=1)
    routed_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    total_estimated_cost_usd: float
    decisions: list[RoutingDecision] = Field(min_length=1)

    @field_validator("total_estimated_cost_usd")
    @classmethod
    def _validate_total_cost(cls, value: float) -> float:
        return _require_finite_non_negative(value, "total_estimated_cost_usd")
