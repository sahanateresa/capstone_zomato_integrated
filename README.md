# Zomato Order Intelligence Platform (fictional academic exercise)

**Status: integrated working prototype, NOT a complete 100-mark submission.** All data and policy documents are synthetic. No personal or employer information is used. The scenario name appears only because it is part of the assignment.

## Reproduction (repository root, Python 3.12)

Install dependencies with `pip install -r requirements.txt`. Exact versions should be checked against your platform; the execution environment's installed versions may differ.

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_evaluate.py
PYTHONPATH=. python scripts/partE_audit.py
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python mlops/pipeline_gates.py --inject-constant
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Optional PyTorch stage: `PYTHONPATH=. python scripts/partB_neural.py` after installing a compatible CPU-only torch package. **Not run in the build environment; `models/cancel_mlp.pt` is absent.**

## Files
- `data/`: generator, six CSVs, two JSONs, splits, out-of-scope questions.
- `src/`: cleaning and common feature engineering.
- `scripts/`: Part A-E reproducible analyses.
- `models/`: fitted ETA and cancellation pipelines, threshold JSON.
- `app/`, `guardrails/`: API and offline support fallback.
- `mlops/`: monitoring, drift and gates.
- `reports/`, `docs/`: actual computed reports, model cards and verification.
- `prompts/`: prompt templates for future LLM extension.

## Data dictionary
| orders.csv column | Meaning |
|---|---|
| order_id | Order identifier |
| customer_id | Joins customers.csv |
| restaurant_id | Joins restaurants.csv |
| order_ts | Timestamp in two text formats |
| city | Five cities with deliberately inconsistent text |
| items | Basket item count |
| order_value_inr | Basket value, sometimes formatted INR text |
| distance_km | Restaurant-customer distance |
| prep_time_min | Kitchen preparation time |
| rider_load | Rider workload |
| weather | clear, rain, heavy_rain, or NA |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 promotion flag |
| delivery_time_min | ETA target |
| cancelled | Cancellation target |
| refund_issued | Post-outcome field excluded for leakage |

Other files: `restaurants.csv` has restaurant_id, cuisine, rating, avg_prep_min, price_tier; `customers.csv` has customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share; `interactions.csv` has separate-panel user_id, restaurant_id, rating (its user_id is not customer_id); `tickets.csv` has ticket_id, text, category; `anomaly_truth.csv` has injected abnormal order_id; `help_center.json` has doc_id and text; `golden_set.json` has question and expected_doc_id.

## Reproducibility and limitations
Generator seed 2026; all other random choices seed 42. Test data does not drive training-time model or threshold selection. The ETA and cancellation model artefacts are generated locally and loaded only from trusted sources.

**Missing acceptance criteria:** Full five-approach cancellation comparison (SMOTE/XGBoost), SHAP additivity, full PyTorch run and checkpoint, full LLM/Chroma/BM25/hybrid/reranker evaluation, complete prompt-engineering guardrails and judge, Docker runtime verification, 200-request load test, exhaustive privacy table, and genuine GitHub commit history. These must be completed before claiming full marks. No external GitHub repository has been created.

## Additional scripts and verified progress
- `partB_cancel_extended.py`: five stratified CV comparisons, including in-fold **random oversampling**, not SMOTE; decision-tree pruning and hand Gini.
- `partB_shap.py`: XGBoost native TreeSHAP contributions, additivity checked against raw log-odds on three orders. `shap.TreeExplainer` could not load the installed XGBoost 3.1.2 model because of incompatible base-score serialization.
- `partD_retrieval_extended.py`: TF-IDF cosine, BM25, reciprocal-rank fusion and the documented unchanged fallback in place of a cross-encoder.
- `partD_judge.py`: deterministic overlap judge for 16 golden questions, **not human grading**.
- `partE_load_test.py`: 200 requests with P50/P95/P99 and 20 sanitized sample logs in the verification log.
- `partE_privacy_oversight.py`: 38 synthetic fields classified and three numerical oversight bands.

**Still outstanding:** PyTorch CPU installation, actual MLP training/checkpoint and comparison; true SMOTE/ADASYN through imblearn; complete global SHAP ranking; Chroma persistence and embedding unit-norm checks; six disjoint few-shot examples and two fully evaluated prompt approaches; complete guardrail harmful-content tests; actual human ratings of eight answers; Docker build/run; and 12 genuine commits on eight historical days. The available environment has no Docker executable, torch, imblearn, Chroma or transformers. Do not submit this as a fully compliant 100-mark project without addressing these items.
