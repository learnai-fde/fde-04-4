"""Regression tests for privacy-aware model routing and batch benchmarks."""
from __future__ import annotations

import pytest
from pydantic import ValidationError
from fde_04_4.router import estimate_request_cost_usd, evaluate_routing_batch, select_route
from fde_04_4.schemas import ModelCandidate, RoutingDecision, RoutingRequest, RoutingBenchmarkSummary


def _catalog():
    return [
        ModelCandidate(model_id="rag-small-fast", approach="prompt_rag",
            deployment="managed_api", max_complexity_tier=2,
            estimated_p95_latency_ms=220.0, input_cost_per_1k_tokens_usd=0.20,
            output_cost_per_1k_tokens_usd=0.60),
        ModelCandidate(model_id="ft-openweight-private", approach="direct_inference",
            deployment="self_hosted_open_weight", is_fine_tuned=True,
            max_complexity_tier=3, approved_for_restricted_data=True,
            estimated_p95_latency_ms=340.0, input_cost_per_1k_tokens_usd=0.35,
            output_cost_per_1k_tokens_usd=0.90),
        ModelCandidate(model_id="frontier-complex", approach="prompt_rag",
            deployment="managed_api", max_complexity_tier=5,
            estimated_p95_latency_ms=950.0, input_cost_per_1k_tokens_usd=2.50,
            output_cost_per_1k_tokens_usd=7.50),
    ]


def _request(**overrides):
    data = dict(request_id="req-1", complexity_tier=1, max_p95_latency_ms=500.0,
                max_cost_usd=1.0, estimated_input_tokens=500, estimated_output_tokens=200)
    data.update(overrides)
    return RoutingRequest(**data)


def test_routes_simple_request_to_cheapest_qualifying_model():
    decision = select_route(_request(), _catalog())
    assert decision.routed and decision.selected_model_id == "rag-small-fast"


def test_private_hosting_requires_self_hosted_deployment():
    decision = select_route(_request(requires_private_hosting=True, complexity_tier=2), _catalog())
    assert decision.routed and decision.selected_model_id == "ft-openweight-private"


def test_restricted_data_requires_explicit_approval():
    decision = select_route(_request(contains_restricted_data=True), _catalog())
    assert decision.routed and decision.selected_model_id == "ft-openweight-private"


def test_rejects_when_no_candidate_meets_constraints():
    decision = select_route(_request(complexity_tier=5, requires_private_hosting=True,
        max_p95_latency_ms=100.0, max_cost_usd=0.05), _catalog())
    assert not decision.routed and decision.selected_model_id is None


def test_cost_is_not_rounded_before_budget_comparison():
    candidate = ModelCandidate(model_id="fractional", approach="prompt_rag",
        deployment="managed_api", max_complexity_tier=1, estimated_p95_latency_ms=10.0,
        input_cost_per_1k_tokens_usd=0.000001, output_cost_per_1k_tokens_usd=0.0)
    request = _request(max_cost_usd=0.0000000005, estimated_input_tokens=1,
                       estimated_output_tokens=1)
    assert estimate_request_cost_usd(candidate, request) > request.max_cost_usd
    assert not select_route(request, [candidate]).routed


def test_rejects_duplicate_candidate_ids():
    catalog = _catalog()
    with pytest.raises(ValueError, match="unique"):
        select_route(_request(), [catalog[0], catalog[0]])


def test_decision_rejects_inconsistent_routed_state():
    with pytest.raises(ValidationError):
        RoutingDecision(request_id="x", routed=True, reason="missing model")


def test_summary_includes_latency_distribution_and_rejection_reasons():
    reqs = [_request(request_id="a"),
            _request(request_id="b", complexity_tier=5, requires_private_hosting=True,
                     max_p95_latency_ms=10.0)]
    summary = evaluate_routing_batch(reqs, _catalog())
    assert summary.total_requests == 2
    assert summary.routed_count == 1 and summary.rejected_count == 1
    assert summary.average_routed_p95_latency_ms == 220.0
    assert summary.max_routed_p95_latency_ms == 220.0
    assert summary.approach_counts == {"prompt_rag": 1}
    assert sum(summary.rejection_reasons.values()) == 1


def test_summary_rejects_inconsistent_counts():
    with pytest.raises(ValidationError):
        summary = evaluate_routing_batch([_request()], _catalog())
        RoutingBenchmarkSummary(**{**summary.model_dump(), "routed_count": 0})


def test_latency_limit_is_inclusive():
    candidate = _catalog()[0]
    decision = select_route(_request(max_p95_latency_ms=220.0), [candidate])
    assert decision.routed


def test_rejects_candidate_above_latency_limit():
    candidate = _catalog()[0]
    decision = select_route(_request(max_p95_latency_ms=219.99), [candidate])
    assert not decision.routed


def test_budget_limit_is_inclusive():
    candidate = _catalog()[0]
    request = _request(max_cost_usd=0.22)
    decision = select_route(request, [candidate])
    assert decision.routed


def test_rejected_decision_must_have_zero_metrics():
    with pytest.raises(ValidationError):
        RoutingDecision(request_id="reject", routed=False, estimated_cost_usd=0.01,
                        reason="No eligible candidate")


def test_routed_decision_rejects_blank_model_id():
    with pytest.raises(ValidationError):
        RoutingDecision(request_id="bad", routed=True, selected_model_id="   ",
                        approach="prompt_rag", reason="Selected")


def test_summary_rejects_duplicate_request_ids():
    with pytest.raises(ValidationError):
        evaluate_routing_batch([_request(request_id="same"),
                                _request(request_id="same")], _catalog())


def test_all_rejected_batch_has_zero_latency_and_cost():
    summary = evaluate_routing_batch(
        [_request(complexity_tier=5, max_p95_latency_ms=1.0)], _catalog()
    )
    assert summary.routed_count == 0
    assert summary.total_estimated_cost_usd == 0.0
    assert summary.average_routed_p95_latency_ms == 0.0
    assert summary.max_routed_p95_latency_ms == 0.0


def test_restricted_data_requires_explicit_candidate_approval():
    candidate = _catalog()[0].model_copy(update={"approved_for_restricted_data": False})
    decision = select_route(_request(contains_restricted_data=True), [candidate])
    assert not decision.routed


def test_summary_rejects_non_finite_metrics():
    summary = evaluate_routing_batch([_request()], _catalog())
    payload = summary.model_dump()
    payload["average_routed_p95_latency_ms"] = float("inf")
    with pytest.raises(ValidationError):
        RoutingBenchmarkSummary(**payload)


def test_fine_tuning_is_independent_of_deployment_and_approach():
    candidate = ModelCandidate(model_id="managed-ft", approach="prompt_rag",
        deployment="managed_api", is_fine_tuned=True, max_complexity_tier=3,
        estimated_p95_latency_ms=100.0, input_cost_per_1k_tokens_usd=0.1,
        output_cost_per_1k_tokens_usd=0.2)
    decision = select_route(_request(), [candidate])
    assert decision.routed
    assert decision.approach == "prompt_rag"


def test_zero_output_tokens_are_valid_and_cost_no_output_tokens():
    request = _request(estimated_output_tokens=0)
    candidate = _catalog()[0]
    assert request.estimated_output_tokens == 0
    assert estimate_request_cost_usd(candidate, request) == 0.1
    assert select_route(request, [candidate]).routed


def test_negative_output_tokens_are_rejected():
    with pytest.raises(ValidationError):
        _request(estimated_output_tokens=-1)


def test_empty_candidate_catalog_uses_stable_rejection_code():
    decision = select_route(_request(), [])
    assert not decision.routed
    assert decision.reason_code == "NO_CANDIDATES"
    summary = evaluate_routing_batch([_request()], [])
    assert summary.rejection_reasons == {"NO_CANDIDATES": 1}


def test_rejection_reasons_are_grouped_by_stable_code():
    requests = [_request(request_id="a", complexity_tier=5),
                _request(request_id="b", complexity_tier=5, max_cost_usd=0.01)]
    summary = evaluate_routing_batch(requests, _catalog())
    assert summary.rejected_count == 2
    assert summary.rejection_reasons == {"NO_ELIGIBLE_CANDIDATE": 2}
    assert all(item.reason_code == "NO_ELIGIBLE_CANDIDATE" for item in summary.decisions)
    assert summary.decisions[0].reason_detail is not None


def test_rejects_boolean_complexity_tier():
    with pytest.raises(ValidationError):
        _request(complexity_tier=True)
