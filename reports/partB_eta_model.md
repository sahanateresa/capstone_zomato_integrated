# Part B Stage 1: ETA regression

Target: delivery_time_min. Regression success metric: RMSE in minutes. Baseline predicts the training mean. Baseline test RMSE: **14.7496**. Target: at least 30% reduction.

Final selected model: **Lasso** based on fixed training validation split, not test. Final test RMSE **4.9179**, MAE **3.5311**, R² **0.8888**; improvement **66.66%**; target met.

## Leakage register

| Excluded column | Reason |
|---|---|
| order_id | identifier |
| customer_id | identifier, not behavioural predictor |
| restaurant_id | replaced by training frequency and restaurant attributes |
| order_ts | replaced by derived hour features |
| delivery_time_min | target |
| cancelled | other target, unavailable at ETA time |
| refund_issued | post-outcome leakage |
| is_value_outlier | audit-only flag, not an operational input |

prep_time_min and rider_load are retained under the assumption that the kitchen estimate and dispatch load are available when the ETA is shown. If unavailable in deployment, retraining without them is mandatory.

Linear preprocessing matrix: **30** columns; with intercept, rank **31** of **31**. One-hot uses drop=first; dummy coefficients are relative to their omitted baseline category.

## KNN cross-validation

|       k |   mean_cv_rmse |
|--------:|---------------:|
|  3.0000 |         7.6503 |
|  5.0000 |         7.2315 |
|  7.0000 |         7.0504 |
|  9.0000 |         6.9487 |
| 11.0000 |         6.9224 |
| 13.0000 |         6.9050 |
| 15.0000 |         6.8914 |
| 17.0000 |         6.9008 |
| 19.0000 |         6.9012 |
| 21.0000 |         6.9127 |
| 23.0000 |         6.9241 |
| 25.0000 |         6.9364 |
| 27.0000 |         6.9519 |
| 29.0000 |         6.9712 |
| 31.0000 |         6.9945 |

## Regularisation cross-validation

| model      |    alpha |   cv_rmse |
|:-----------|---------:|----------:|
| Ridge      |   0.0010 |    4.7922 |
| Ridge      |   0.0052 |    4.7922 |
| Ridge      |   0.0268 |    4.7922 |
| Ridge      |   0.1389 |    4.7922 |
| Ridge      |   0.7197 |    4.7921 |
| Ridge      |   3.7276 |    4.7923 |
| Ridge      |  19.3070 |    4.7966 |
| Ridge      | 100.0000 |    4.8680 |
| Lasso      |   0.0010 |    4.7916 |
| Lasso      |   0.0052 |    4.7903 |
| Lasso      |   0.0268 |    4.7917 |
| Lasso      |   0.1389 |    4.8904 |
| Lasso      |   0.7197 |    5.8050 |
| Lasso      |   3.7276 |    8.8882 |
| Lasso      |  19.3070 |   14.5551 |
| Lasso      | 100.0000 |   14.5551 |
| ElasticNet |   0.0010 |    4.7921 |
| ElasticNet |   0.0052 |    4.7967 |
| ElasticNet |   0.0268 |    4.8795 |
| ElasticNet |   0.1389 |    5.3157 |
| ElasticNet |   0.7197 |    6.4322 |
| ElasticNet |   3.7276 |   10.2271 |
| ElasticNet |  19.3070 |   14.4129 |
| ElasticNet | 100.0000 |   14.5551 |

Lasso zero coefficients (4): ['num__hour_sin', 'num__hour_cos', 'cat__city_Mumbai', 'cat__cuisine_Pizza']. L1 penalty can make exact zeros; Ridge L2 shrinks without ordinarily setting coefficients to zero.

## Linear top coefficients

|                         |   coefficient_minutes_per_scaled_unit |
|:------------------------|--------------------------------------:|
| cat__weather_heavy_rain |                               14.0814 |
| num__distance_km        |                               10.9946 |
| cat__weather_rain       |                                6.0132 |

Numeric coefficients are minutes per one standard deviation because inputs were scaled. Categorical dummy coefficients represent differences from the omitted category.

## Tree ensembles

Random forest OOB R²: 0.8661; fixed validation R²: 0.8632. XGBoost early-stopping best iteration: 143.

Random forest impurity importance:

|                    |   importance |
|:-------------------|-------------:|
| num__distance_km   |       0.6653 |
| num__prep_time_min |       0.1521 |
| num__distance_rain |       0.0615 |
| num__rider_load    |       0.0275 |
| num__peak_hour     |       0.0242 |

Permutation importance on original columns (RMSE change):

|               |   importance |
|:--------------|-------------:|
| distance_km   |      12.6709 |
| prep_time_min |       4.4329 |
| weather       |       3.0609 |
| order_ts      |       1.3346 |
| rider_load    |       1.1412 |

Impurity importance is biased toward high-cardinality or flexible splits; permutation importance measures predictive degradation and can distribute importance across correlated inputs.

## Validation and experiments

80/20 ETA validation split of training only, seed 42; 5-fold shuffled CV seed 42. Exhaustive Ridge grid (8 strengths), XGBoost random search (20 configurations). Test metrics appear only in FINAL experiment row. Train SHA-256: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

## Residual analysis

Residual mean: -0.0480 minutes; standard deviation: 4.9187 minutes. Typical absolute error: 3.5311 minutes.

| segment          |   orders |    RMSE |
|:-----------------|---------:|--------:|
| Bengaluru        |      518 |  4.6354 |
| Delhi            |      450 |  4.7275 |
| Hyderabad        |      426 |  4.9259 |
| Mumbai           |      525 |  4.8217 |
| Pune             |      473 |  5.4645 |
| short (<=3km)    |      950 |  3.6039 |
| medium (3-7km)   |     1021 |  4.1950 |
| long (>7km)      |      330 |  5.5892 |
| distance missing |       91 | 13.7635 |

Distance-missing residual SD: 13.8094 minutes. Compare short/medium/long RMSE to determine whether uncertainty widens with distance.

Limitations: Synthetic order patterns may not generalise to real delivery conditions. The least reliable segment in the table should receive wider ETA ranges and monitoring.

## Saved artefact

`models/eta_pipeline.joblib`: 3417 bytes, SHA-256 `89299c0b05f2c2b9cacd3cbd76475da460e81183ae953d944b41c47adf6dfca4`. Never load joblib/pickle artefacts from untrusted sources.
