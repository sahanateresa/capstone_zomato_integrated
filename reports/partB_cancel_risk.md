# Part B Stage 2: Cancellation risk

Train positives 626/9568; test positives 157/2392. Never-cancel accuracy 0.9344; no-skill PR-AUC 0.0656. Accuracy hides rare positives; PR-AUC directly measures positive-class ranking.

## Training-only 5-fold stratified comparison
| model             |     ap |    roc |   precision |   recall |     f1 |   ap_std |
|:------------------|-------:|-------:|------------:|---------:|-------:|---------:|
| logistic          | 0.2634 | 0.7800 |      0.5212 |   0.0511 | 0.0925 |   0.0345 |
| weighted_logistic | 0.2520 | 0.7772 |      0.1531 |   0.6902 | 0.2505 |   0.0285 |
| weighted_forest   | 0.2440 | 0.7722 |      0.2484 |   0.3866 | 0.3018 |   0.0279 |

**Scope note:** SMOTE, XGBoost, SHAP and the leaky logistic demonstration remain outstanding. This report is not a complete Stage 2 submission.

Selected by CV PR-AUC: logistic; OOF cost-optimal threshold 0.10.

| Threshold | Test cost INR/1000 | Precision | Recall | F1 | Confusion matrix [[TN,FP],[FN,TP]] |
|---:|---:|---:|---:|---:|---|
| 0.10 | 5367.893 | 0.2150 | 0.5860 | 0.3145 | [[1899, 336], [65, 92]] |
| 0.50 | 7267.977 | 0.6500 | 0.0828 | 0.1469 | [[2228, 7], [144, 13]] |

Test PR-AUC 0.3382; ROC-AUC 0.8069. Test data was not used to select model or threshold.

Model SHA-256 `5fea5e9e138f2f55482240d2b3aba9416e29dfdd424d58496b8068256aacf4d6`.
