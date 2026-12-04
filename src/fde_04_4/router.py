"""Deterministic model routing across prompting/RAG, fine-tuned, and open-weight models."""

from __future__ import annotations

from fde_04_4.schemas import (
    ModelCandidate,
    RoutingBenchmarkSummary,
    RoutingDecision,
    RoutingRequest,
)


def estimate_request_cost_usd(
    candidate: ModelCandidate,
    request: RoutingRequest,
) -> float:
    """Compute estimated USD cost for a request on a candidate model."""
    input_cost = (request.estimated_input_tokens / 1000.0) * candidate.input_cost_per_1k_tokens_usd
    output_cost = (request.estimated_output_tokens / 1000.0) * candidate.output_cost_per_1k_tokens_usd
    return round(input_cost + output_cost, 6)


def select_route(
    request: RoutingRequest,
    candidates: list[ModelCandidate],
) -> RoutingDecision:
    """Select the lowest-cost candidate meeting complexity, privacy, latency, and budget limits."""
    if not candidates:
        return RoutingDecision(
            request_id=request.request_id,
            routed=False,
            reason="No model candidates configured",
        )

    qualifying: list[tuple[float, float, ModelCandidate]] = []
    for candidate in candidates:
        if candidate.max_complexity_tier < request.complexity_tier:
            continue
        if request.requires_private_hosting and not candidate.self_hosted_private:
            continue
        if candidate.estimated_p95_latency_ms > request.max_p95_latency_ms:
            continue

        est_cost = estimate_request_cost_usd(candidate, request)
        if est_cost > request.max_cost_usd:
            continue

        qualifying.append((est_cost, candidate.estimated_p95_latency_ms, candidate))

    if not qualifying:
        return RoutingDecision(
            request_id=request.request_id,
            routed=False,
            reason=(
                f"No candidate satisfied constraints for request '{request.request_id}' "
                f"(tier={request.complexity_tier}, private={request.requires_private_hosting}, "
                f"max_latency_ms={request.max_p95_latency_ms}, max_cost_usd={request.max_cost_usd})"
            ),
        )

    qualifying.sort(key=lambda item: (item[0], item[1], item[2].model_id))
    chosen_cost, _, chosen_model = qualifying[0]

    return RoutingDecision(
        request_id=request.request_id,
        routed=True,
        selected_model_id=chosen_model.model_id,
        approach=chosen_model.approach,
        estimated_cost_usd=chosen_cost,
        estimated_p95_latency_ms=chosen_model.estimated_p95_latency_ms,
        reason=f"Selected lowest-cost qualifying candidate '{chosen_model.model_id}' ({chosen_model.approach})",
    )


def evaluate_routing_batch(
    requests: list[RoutingRequest],
    candidates: list[ModelCandidate],
) -> RoutingBenchmarkSummary:
    """Route a batch of requests and aggregate counts and estimated cost."""
    if not requests:
        raise ValueError("At least one RoutingRequest is required")

    decisions = [select_route(req, candidates) for req in requests]
    routed_count = sum(1 for item in decisions if item.routed)
    rejected_count = len(decisions) - routed_count
    total_cost = round(sum(item.estimated_cost_usd for item in decisions if item.routed), 6)

    return RoutingBenchmarkSummary(
        total_requests=len(decisions),
        routed_count=routed_count,
        rejected_count=rejected_count,
        total_estimated_cost_usd=total_cost,
        decisions=decisions,
    )
