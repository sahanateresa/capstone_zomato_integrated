# Architecture decisions and risk register

## ADR-001: Shared feature transformation
Context: Training-serving skew is a risk. Decision: embed `build_features` in every sklearn pipeline. Consequence: serving and training use the same transformations, but restaurant metadata must be available locally.

## ADR-002: Cancellation threshold
Context: False negative INR 120; false positive INR 15. Decision: choose threshold using out-of-fold training predictions. Consequence: operational trade-off is explicit and auditable.

## ADR-003: Offline support fallback
Context: Local LLM and Chroma dependencies unavailable in execution environment. Decision: use deterministic rules and TF-IDF retrieval, with limitations documented. Consequence: reproducible offline functionality, but not equivalent to an LLM-powered assistant.

## Risks
- Synthetic-to-real generalisation: high; require real-world evaluation before deployment.
- Prompt injection: high; heuristic guardrails are not a security boundary.
- Personal data leakage: medium; avoid raw request logging.
- Drift: medium; monitor KS and PSI and require release gates.
