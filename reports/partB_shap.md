# XGBoost SHAP diagnostic

Base log-odds 0.000184; additivity assertion passed (atol 1e-4).

## Mean absolute SHAP on three selected orders (not global)
| feature                 |   mean_abs_shap |
|:------------------------|----------------:|
| num__rider_load         |        0.750321 |
| num__distance_km        |        0.541097 |
| num__promo_used         |        0.404911 |
| cat__payment_mode_cod   |        0.404303 |
| cat__weather_heavy_rain |        0.299709 |

## Per-order contributions

### highest risk: test row 2315, probability 0.946901, raw margin 2.881037, base 0.000184
| feature                 |   contribution |
|:------------------------|---------------:|
| num__distance_km        |       0.814975 |
| cat__weather_heavy_rain |       0.720536 |
| cat__payment_mode_cod   |       0.529458 |
Operations interpretation: the signed log-odds contributions above move risk relative to the base margin; positive values raise predicted risk.

### median risk: test row 1369, probability 0.307820, raw margin -0.810332, base 0.000184
| feature              |   contribution |
|:---------------------|---------------:|
| num__rider_load      |       0.78705  |
| num__distance_km     |      -0.452561 |
| num__order_value_inr |      -0.446502 |
Operations interpretation: the signed log-odds contributions above move risk relative to the base margin; positive values raise predicted risk.

### lowest risk: test row 1431, probability 0.021140, raw margin -3.835205, base 0.000184
| feature                   |   contribution |
|:--------------------------|---------------:|
| num__rider_load           |      -1.16215  |
| num__promo_used           |      -0.813422 |
| num__restaurant_frequency |      -0.501948 |
Operations interpretation: the signed log-odds contributions above move risk relative to the base margin; positive values raise predicted risk.

**Limitation:** Top-five values above are based on three orders, not the required global mean absolute SHAP across a representative test sample.
