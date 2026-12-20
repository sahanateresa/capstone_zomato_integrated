# Part C: Customer intelligence

## K-Means: WCSS and exact Dunn index
|       K |       WCSS |    Dunn |
|--------:|-----------:|--------:|
| 2.00000 | 3587.04252 | 0.17405 |
| 3.00000 |  900.64265 | 0.33418 |
| 4.00000 |  811.79050 | 0.01084 |
| 5.00000 |  741.75133 | 0.01377 |
| 6.00000 |  702.14866 | 0.02817 |
| 7.00000 |  667.21308 | 0.02817 |

Chosen K=3: the synthetic generator has three behavioural groups; confirm elbow and Dunn tradeoff from table.

## Profiles
|   segment |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |   size |
|----------:|-----------------:|----------------------:|--------------:|-------------------:|-------:|
|         0 |          5.07598 |               647.268 |      0.150118 |          0.401598  |    338 |
|         1 |          3.06304 |               280.618 |      0.100843 |          0.0544537 |    842 |
|         2 |          9.00789 |               421.314 |      0.45079  |          0.0974194 |    620 |

Segment actions: identify the high-promo segment for targeted offers, high-value segment for premium support, and late-night segment for late-hour operational coverage.

## PCA
|   component |   variance_ratio |
|------------:|-----------------:|
|           1 |        0.534105  |
|           2 |        0.404573  |
|           3 |        0.0336991 |
|           4 |        0.0276221 |

Components to 95% variance: 3. PCA can hide nonlinear clusters and linear components are harder to interpret than original behaviours.

|    |      PC1 |        PC2 |
|---:|---------:|-----------:|
|  0 |  1.43396 |  2.23046   |
|  1 | -1.51058 |  0.0398072 |
|  2 |  1.26972 | -1.27002   |

## Anomaly detection
| method          |   flagged |   TP |   precision |   recall |     F1 |
|:----------------|----------:|-----:|------------:|---------:|-------:|
| zscore          |       120 |  120 |      1.0000 |   1.0000 | 1.0000 |
| IQR             |       156 |  120 |      0.7692 |   1.0000 | 0.8696 |
| isolation_0.005 |        60 |   60 |      1.0000 |   0.5000 | 0.6667 |
| isolation_0.01  |       120 |  117 |      0.9750 |   0.9750 | 0.9750 |
| isolation_0.02  |       240 |  120 |      0.5000 |   1.0000 | 0.6667 |

Use the method with the strongest measured F1 for this synthetic benchmark; operational precision/recall targets may change that choice. Extreme basket skew can mask z-score anomalies.

## Ratings: sparsity 0.91794; global-mean RMSE 1.17510; item-based RMSE 1.00545.

Item similarity uses user-mean-centered cosine, positive neighbours only, top 10 sorted by similarity then restaurant ID; user and global mean fallbacks. The panel is highly sparse.

## Top five recommendations
|   user_id |   restaurant_id |   predicted_rating |
|----------:|----------------:|-------------------:|
|         1 |              71 |            2.46908 |
|         1 |              58 |            2.34394 |
|         1 |              56 |            2.28861 |
|         1 |              46 |            2.28239 |
|         1 |               6 |            2.27868 |
|         2 |              42 |            4.78152 |
|         2 |              68 |            4.72365 |
|         2 |              10 |            4.69883 |
|         2 |               8 |            4.6801  |
|         2 |              59 |            4.64461 |
|         3 |               1 |            4       |
|         3 |              11 |            4       |
|         3 |              12 |            4       |
|         3 |              13 |            4       |
|         3 |              14 |            4       |
