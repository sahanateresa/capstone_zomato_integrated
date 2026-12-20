# Part A: Data audit

Training only for statistics and tests. Seed 42.

| Stage | Rows | Missing cells |
|---|---:|---:|
| Raw | 12400 | 1245 |
| 1 duplicates | 12000 | 1200 |
| 2 strings | 12000 | 1440 |
| 3 types | 12000 | 1440 |
| 4 impossible | 11960 | 1437 |

Outlier fences -589.000, 2059.000; flagged train 124, test 30; no rows removed. Imputation uses training medians {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0} and weather mode clear; remaining missing 0.

## City and weather
|                             |   mean_eta |   orders |   cancel_rate |
|:----------------------------|-----------:|---------:|--------------:|
| ('Bengaluru', 'clear')      |    51.683  |     1332 |     0.0593093 |
| ('Bengaluru', 'heavy_rain') |    65.6164 |      140 |     0.164286  |
| ('Bengaluru', 'rain')       |    57.9879 |      420 |     0.052381  |
| ('Delhi', 'clear')          |    51.3877 |     1304 |     0.0521472 |
| ('Delhi', 'heavy_rain')     |    64.7141 |      149 |     0.134228  |
| ('Delhi', 'rain')           |    57.2132 |      409 |     0.0464548 |
| ('Hyderabad', 'clear')      |    51.418  |     1249 |     0.0568455 |
| ('Hyderabad', 'heavy_rain') |    65.8387 |      119 |     0.117647  |
| ('Hyderabad', 'rain')       |    56.6504 |      365 |     0.0630137 |
| ('Mumbai', 'clear')         |    51.4955 |     1502 |     0.0732357 |
| ('Mumbai', 'heavy_rain')    |    64.6113 |      186 |     0.134409  |
| ('Mumbai', 'rain')          |    58.1499 |      431 |     0.0742459 |
| ('Pune', 'clear')           |    51.6214 |     1372 |     0.0510204 |
| ('Pune', 'heavy_rain')      |    67.6938 |      162 |     0.160494  |
| ('Pune', 'rain')            |    57.2152 |      428 |     0.0560748 |

## Percent over 60 minutes
| city      |   percent |
|:----------|----------:|
| Bengaluru |   30.2854 |
| Delhi     |   30.7197 |
| Hyderabad |   29.1979 |
| Mumbai    |   30.1085 |
| Pune      |   30.0204 |

NumPy/pandas max absolute difference 1.42108547152e-14; assertion passed.

## Skewness

| Variable | Original | log1p |
|---|---:|---:|
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

## Three strongest correlations
|               |        r |
|:--------------|---------:|
| distance_km   | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load    | 0.19145  |

## Data quality
| Dimension | Defect | Count | Cleaning step |
|---|---|---:|---|
| Accuracy | zero items and negative distance | 40 | 4 |
| Completeness | missing numeric cells and NA weather | 1440 | 2 and training imputation |
| Consistency | two date formats, city variants, INR text | 5400 field edits | 2 and 3 |
| Timeliness | timestamps outside permitted window | 0 | 3 assertion |

## Hypothesis tests: alpha 0.05
Shapiro clear W=0.961879 p=4.31397e-10; rain W=0.976336 p=3.0709e-07; each n=500. Non-normal samples justify rank tests.
1. Weather H0 equal distributions, H1 different; statistic 91352.000000, p=1.72999e-13; reject H0.

2. City H0 equal ETA distributions, H1 at least one differs; statistic 2.993592, p=0.558898; do not reject H0.

3. Payment and cancellation H0 independent, H1 associated; chi-square=182.224912, df=3, p=2.91723e-39; reject H0. Association does not establish causation.

Observed
| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected
| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1810.27  | 126.731  |
| cod            | 1701.86  | 119.142  |
| upi            | 4577.54  | 320.459  |
| wallet         |  852.331 |  59.6689 |

4. ETA mean 53.91661, SD 14.55748, n=9568, 95% CI [53.62491, 54.20830]. In repeated sampling 95% of such intervals cover the population mean. Type I error: false weather difference; Type II error: missed real weather difference.
