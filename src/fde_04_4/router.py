"""Deterministic model routing across prompting/RAG and deployment types."""
from __future__ import annotations

from decimal import Decimal, localcontext
from fde_04_4.schemas import (
    ModelCandidate, RoutingBenchmarkSummary, RoutingDecision, RoutingRequest,
)


def _estimate_cost_decimal(candidate: ModelCandidate, request: RoutingRequest) -> Decimal:
    # Use a high-precision local context so large token counts and fractional
    # per-token prices are not rounded by Decimal's default 28-digit context.
    with localcontext() as context:
        context.prec = 50
        input_cost = (
            Decimal(request.estimated_input_tokens) / Decimal(1000)
        ) * Decimal(str(candidate.input_cost_per_1k_tokens_usd))
        output_cost = (
            Decimal(request.estimated_output_tokens) / Decimal(1000)
        ) * Decimal(str(candidate.output_cost_per_1k_tokens_usd))
        return input_cost + output_cost


def estimate_request_cost_usd(candidate: ModelCandidate, request: RoutingRequest) -> float:
    """Return unrounded estimated USD cost; round only when displaying results."""
    return float(_estimate_cost_decimal(candidate, request))


def select_route(request: RoutingRequest, candidates: list[ModelCandidate]) -> RoutingDecision:
    """Choose the lowest-cost eligible candidate without rounding budget comparisons."""
    ids = [candidate.model_id for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate model_id values must be unique")
    if not candidates:
        return RoutingDecision(request_id=request.request_id, routed=False,
                               reason_code="NO_CANDIDATES",
                               reason="No model candidates configured")

    qualifying = []
    budget = Decimal(str(request.max_cost_usd))
    for candidate in candidates:
        if candidate.max_complexity_tier < request.complexity_tier:
            continue
        if request.requires_private_hosting and candidate.deployment != "self_hosted_open_weight":
            continue
        if request.contains_restricted_data and not candidate.approved_for_restricted_data:
            continue
        if candidate.estimated_p95_latency_ms > request.max_p95_latency_ms:
            continue
        exact_cost = _estimate_cost_decimal(candidate, request)
        if exact_cost > budget:
            continue
        qualifying.append((exact_cost, candidate.estimated_p95_latency_ms, candidate))

    if not qualifying:
        return RoutingDecision(
            request_id=request.request_id, routed=False,
            reason_code="NO_ELIGIBLE_CANDIDATE",
            reason="No candidate satisfied the request constraints",
            reason_detail=(f"tier={request.complexity_tier}; private={request.requires_private_hosting}; "
                           f"restricted_data={request.contains_restricted_data}; "
                           f"max_latency_ms={request.max_p95_latency_ms}; max_cost_usd={request.max_cost_usd}"),
        )

    qualifying.sort(key=lambda item: (item[0], item[1], item[2].model_id))
    exact_cost, _, chosen = qualifying[0]
    return RoutingDecision(
        request_id=request.request_id, routed=True, selected_model_id=chosen.model_id,
        approach=chosen.approach, estimated_cost_usd=float(exact_cost),
        estimated_p95_latency_ms=chosen.estimated_p95_latency_ms,
        reason=f"Selected lowest-cost qualifying candidate '{chosen.model_id}' ({chosen.approach})",
    )


def evaluate_routing_batch(requests: list[RoutingRequest],
                           candidates: list[ModelCandidate]) -> RoutingBenchmarkSummary:
    """Route requests and report consistent cost, latency, distribution, and rejection metrics."""
    if not requests:
        raise ValueError("At least one RoutingRequest is required")
    decisions = [select_route(req, candidates) for req in requests]
    routed = [item for item in decisions if item.routed]
    rejected = [item for item in decisions if not item.routed]
    latencies = [item.estimated_p95_latency_ms for item in routed]
    approach_counts: dict[str, int] = {}
    rejection_reasons: dict[str, int] = {}
    for item in routed:
        approach_counts[item.approach] = approach_counts.get(item.approach, 0) + 1
    for item in rejected:
        rejection_reasons[item.reason_code] = rejection_reasons.get(item.reason_code, 0) + 1
    return RoutingBenchmarkSummary(
        total_requests=len(decisions), routed_count=len(routed), rejected_count=len(rejected),
        total_estimated_cost_usd=sum(item.estimated_cost_usd for item in routed),
        average_routed_p95_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        max_routed_p95_latency_ms=max(latencies, default=0.0),
        approach_counts=approach_counts, rejection_reasons=rejection_reasons,
        decisions=decisions,
    )
