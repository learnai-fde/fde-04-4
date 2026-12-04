# fde-04-4: Fine-Tuning, Open-Weight Models & Routing

Reference implementation for **FDE Module 04.4 (Fine-Tuning, Open-Weight Models & Routing)**.

## What This Covers

- **Model candidate & request schemas:** Validates complexity tiers, private hosting requirements, latency ceilings, token budgets, and per-1k token pricing using strict Pydantic v2 models.
- **Constraint-aware model routing:** Selects the lowest-cost qualifying candidate across `prompt_rag`, `fine_tuned`, and `open_weight_self_hosted` options while explicitly rejecting infeasible requests.
- **Batch routing summary:** Aggregates routed counts, rejected counts, and estimated USD cost tested with `pytest` and GitHub Actions.

## Setup & Running Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
python -m pytest -v
