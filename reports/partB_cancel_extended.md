# Part B Stage 2: Extended cancellation comparison

Five approaches use identical stratified 5-fold CV (seed 42). The oversampling fallback is random minority duplication inside each training fold, not SMOTE; test and validation are never resampled.

| approach                  |   precision |   recall |      f1 |   pr_auc |   roc_auc |   pr_auc_std |
|:--------------------------|------------:|---------:|--------:|---------:|----------:|-------------:|
| logistic                  |     0.52123 |  0.05109 | 0.09246 |  0.26341 |   0.78003 |      0.03452 |
| weighted_logistic         |     0.15308 |  0.69016 | 0.25048 |  0.25202 |   0.77720 |      0.02852 |
| in_fold_random_oversample |     0.15126 |  0.68376 | 0.24764 |  0.25159 |   0.77697 |      0.02947 |
| weighted_random_forest    |     0.24838 |  0.38664 | 0.30185 |  0.24403 |   0.77222 |      0.02795 |
| xgboost                   |     0.16574 |  0.64376 | 0.26338 |  0.26377 |   0.77882 |      0.02786 |

## Decision-tree pruning
| tree     |   train_PR_AUC |   test_PR_AUC |
|:---------|---------------:|--------------:|
| unpruned |        1.00000 |       0.07931 |
| pruned   |        0.21357 |       0.21019 |

Root Gini by hand 0.122291610, sklearn 0.122291610; assertion passed.

## Pruned rules
```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0

```

Model selection and cost threshold remain based on the separate `partB_cancel.py` training-only comparison; these extended test tree scores are diagnostic, not used to select the served model.

**Outstanding:** True SMOTE/ADASYN through imblearn pipeline and SHAP additivity against XGBoost raw margins.
