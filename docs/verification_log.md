# Actual execution log

Environment: Python 3.12; NumPy 1.26.4; pandas 2.2.2; SciPy 1.13.1; scikit-learn 1.5.1; XGBoost 3.1.2; SHAP 0.49.1; FastAPI 0.136.3.

```text
$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

$ PYTHONPATH=. python scripts/partA_clean_and_audit.py
Cleaned 11960 train 9568 test 2392 NumPy max difference 1.4210854715202004e-14 assertions passed

$ OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python scripts/partB_eta.py
ETA baseline RMSE: 14.7496 final: 4.9179 model: Lasso
Linear rank: 31 / 31 XGB best iteration: 143
ETA artefact bytes: 3417 SHA256: 89299c0b05f2c2b9cacd3cbd76475da460e81183ae953d944b41c47adf6dfca4

$ OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python scripts/partB_cancel.py
Cancel model logistic threshold 0.1 test PR-AUC 0.3382

$ PYTHONPATH=. python scripts/partC_customer_intelligence.py
Part C complete: K=3, anomaly scores 5 recommender RMSE 1.0055

$ PYTHONPATH=. python scripts/partD_build_index.py
TF-IDF in-memory index 18 docs vocabulary 526

$ PYTHONPATH=. python scripts/partD_evaluate.py
Part D fallback evaluated; triage accuracy 0.95 golden hit@3 0.75

$ PYTHONPATH=. python scripts/partE_audit.py
Part E drift significant shifted distance: 9.536578302375434 fairness ratio 0.6797

$ PYTHONPATH=. python tests/api_checks.py
PASS API 200, 422, offline equality on 5 rows, injection refusal

$ PYTHONPATH=. python mlops/pipeline_gates.py
PASS: all implemented gates

$ PYTHONPATH=. python mlops/pipeline_gates.py --inject-constant
FAIL: constant numeric feature
(exit status 1 expected)
```

Docker was not built or run. PyTorch was not installed; neural weights and neural report not produced. No 200-request latency run was performed. This is a prototype with documented incomplete grading requirements, not a full acceptance run.

## 200-request API simulation

`{'total_predictions': 200, 'total_errors': 0, 'recent_flag_share': 0.36, 'p50_ms': 15.088461999994252, 'p95_ms': 56.24490770006784, 'p99_ms': 67.11051461993739}`

P99 captures tail latency that averages conceal.

### Last 20 structured log lines

```jsonl
{"timestamp": "2026-12-20T14:49:30.058354+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 61.9, "confidence": null, "latency_ms": 52.763}
{"timestamp": "2026-12-20T14:49:30.085849+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.02059, "confidence": null, "latency_ms": 16.397}
{"timestamp": "2026-12-20T14:49:30.105155+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 59.83, "confidence": null, "latency_ms": 14.158}
{"timestamp": "2026-12-20T14:49:30.164936+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.0421, "confidence": null, "latency_ms": 53.713}
{"timestamp": "2026-12-20T14:49:30.186047+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 61.358, "confidence": null, "latency_ms": 14.387}
{"timestamp": "2026-12-20T14:49:30.204704+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.09943, "confidence": null, "latency_ms": 13.904}
{"timestamp": "2026-12-20T14:49:30.261156+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 51.316, "confidence": null, "latency_ms": 51.508}
{"timestamp": "2026-12-20T14:49:30.280799+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.02503, "confidence": null, "latency_ms": 14.583}
{"timestamp": "2026-12-20T14:49:30.299778+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 54.73, "confidence": null, "latency_ms": 14.125}
{"timestamp": "2026-12-20T14:49:30.357975+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.03485, "confidence": null, "latency_ms": 53.072}
{"timestamp": "2026-12-20T14:49:30.377615+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 54.917, "confidence": null, "latency_ms": 14.845}
{"timestamp": "2026-12-20T14:49:30.396381+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.24053, "confidence": null, "latency_ms": 13.843}
{"timestamp": "2026-12-20T14:49:30.453842+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 44.431, "confidence": null, "latency_ms": 13.936}
{"timestamp": "2026-12-20T14:49:30.472604+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.16036, "confidence": null, "latency_ms": 13.731}
{"timestamp": "2026-12-20T14:49:30.491441+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 75.098, "confidence": null, "latency_ms": 14.026}
{"timestamp": "2026-12-20T14:49:30.509333+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.01445, "confidence": null, "latency_ms": 13.272}
{"timestamp": "2026-12-20T14:49:30.567554+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 40.234, "confidence": null, "latency_ms": 53.398}
{"timestamp": "2026-12-20T14:49:30.586569+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.01114, "confidence": null, "latency_ms": 14.027}
{"timestamp": "2026-12-20T14:49:30.604942+00:00", "model_version": "synthetic-v1", "endpoint": "eta", "prediction": 54.318, "confidence": null, "latency_ms": 13.777}
{"timestamp": "2026-12-20T14:49:30.661414+00:00", "model_version": "synthetic-v1", "endpoint": "cancel-risk", "prediction": 0.0444, "confidence": null, "latency_ms": 50.553}
```

## Additional executed work

```text
$ OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python scripts/partB_cancel_extended.py
Extended cancel approaches 5 root Gini 0.12229 best CV PR-AUC 0.2638

$ OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python scripts/partB_shap.py
SHAP additivity passed on 3 test orders

$ PYTHONPATH=. python scripts/partD_retrieval_extended.py
Retrieval four rows evaluated, RRF hit@3 0.75

$ PYTHONPATH=. python scripts/partE_privacy_oversight.py
Privacy inventory rows 38 oversight bands 3

$ PYTHONPATH=. python scripts/partD_judge.py
Judge evaluated 16 mean accuracy 2.25
```

Attempt to install PyTorch CPU and imbalanced-learn timed out; these dependencies are not installed. Docker executable is absent. No genuine historical Git commits or public GitHub publication were created.
