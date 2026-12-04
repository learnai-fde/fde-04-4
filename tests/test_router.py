"""Tests for model routing across prompting/RAG, fine-tuned, and open-weight candidates."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fde_04_4.router import evaluate_routing_batch, select_route
from fde_04_4.schemas import ModelCandidate, RoutingRequest


def _catalog() -> list[ModelCandidate]:
    return [
        ModelCandidate(
            model_id="rag-small-fast",
            approach="prompt_rag",
            max_complexity_tier=2,
            self_hosted_private=False,
            estimated_p95_latency_ms=220.0,
            input_cost_per_1k_tokens_usd=0.20,
            output_cost_per_1k_tokens_usd=0.60,
        ),
        ModelCandidate(
            model_id="ft-openweight-private",
            approach="open_weight_self_hosted",
            max_complexity_tier=3,
            self_hosted_private=True,
            estimated_p95_latency_ms=340.0,
            input_cost_per_1k_tokens_usd=0.35,
            output_cost_per_1k_tokens_usd=0.90,
        ),
        ModelCandidate(
            model_id="frontier-complex",
            approach="fine_tuned",
            max_complexity_tier=5,
            self_hosted_private=False,
            estimated_p95_latency_ms=950.0,
            input_cost_per_1k_tokens_usd=2.50,
            output_cost_per_1k_tokens_usd=7.50,
        ),
    ]


def test_routes_simple_request_to_cheapest_qualifying_model() -> None:
    req = RoutingRequest(
        request_id="req-1",
        complexity_tier=1,
        requires_private_hosting=False,
        max_p95_latency_ms=500.0,
        max_cost_usd=1.0,
        estimated_input_tokens=500,
        estimated_output_tokens=200,
    )
    decision = select_route(req, _catalog())
    assert decision.routed is True
    assert decision.selected_model_id == "rag-small-fast"
    assert decision.approach == "prompt_rag"


def test_enforces_private_hosting_for_restricted_manifest() -> None:
    req = RoutingRequest(
        request_id="req-priv",
        complexity_tier=2,
        requires_private_hosting=True,
        max_p95_latency_ms=500.0,
        max_cost_usd=1.0,
        estimated_input_tokens=500,
        estimated_output_tokens=200,
    )
    decision = select_route(req, _catalog())
    assert decision.routed is True
    assert decision.selected_model_id == "ft-openweight-private"
    assert decision.approach == "open_weight_self_hosted"


def test_rejects_when_no_candidate_meets_constraints() -> None:
    req = RoutingRequest(
        request_id="req-tight",
        complexity_tier=5,
        requires_private_hosting=True,
        max_p95_latency_ms=100.0,
        max_cost_usd=0.05,
        estimated_input_tokens=1000,
        estimated_output_tokens=500,
    )
    decision = select_route(req, _catalog())
    assert decision.routed is False
    assert decision.selected_model_id is None


def test_batch_summary_counts_routed_and_rejected_requests() -> None:
    r1 = RoutingRequest(
        request_id="b-1",
        complexity_tier=1,
        max_p95_latency_ms=500.0,
        max_cost_usd=1.0,
        estimated_input_tokens=400,
        estimated_output_tokens=100,
    )
    r2 = RoutingRequest(
        request_id="b-2",
        complexity_tier=5,
        requires_private_hosting=True,
        max_p95_latency_ms=50.0,
        max_cost_usd=0.01,
        estimated_input_tokens=400,
        estimated_output_tokens=100,
    )
    summary = evaluate_routing_batch([r1, r2], _catalog())
    assert summary.total_requests == 2
    assert summary.routed_count == 1
    assert summary.rejected_count == 1


def test_rejects_boolean_complexity_tier() -> None:
    with pytest.raises(ValidationError):
        RoutingRequest(
            request_id="bad-bool",
            complexity_tier=True,  # type: ignore[arg-type]
            max_p95_latency_ms=500.0,
            max_cost_usd=1.0,
            estimated_input_tokens=100,
            estimated_output_tokens=50,
        )
