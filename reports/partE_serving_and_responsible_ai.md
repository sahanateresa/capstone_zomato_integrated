# Part E: Serving and responsible AI

## API and release gates

FastAPI serves ETA, cancellation probability and the deterministic support fallback. Both model pipelines embed the shared feature function. Verification commands and results are in docs/verification_log.md.

## Drift: unshifted test
| feature         |   bins |     PSI |        KS |      KS_p | status   |
|:----------------|-------:|--------:|----------:|----------:|:---------|
| items           |      6 | 0.00074 |   0.00805 |   0.99962 | no drift |
| order_value_inr |     10 | 0.00168 |   0.01327 |   0.88611 | no drift |
| distance_km     |     10 | 0.00309 |   0.01418 |   0.84707 | no drift |
| prep_time_min   |     10 | 0.00297 |   0.01436 |   0.83238 | no drift |
| rider_load      |      5 | 0.00090 |   0.00477 |   1.00000 | no drift |
| promo_used      |      1 | 0.00000 |   0.00805 |   0.99962 | no drift |
| weather         |      4 | 0.00068 | nan       | nan       | no drift |

## Drift: shifted test (+4 km; 25% heavy rain)
| feature         |   bins |     PSI |        KS |      KS_p | status      |
|:----------------|-------:|--------:|----------:|----------:|:------------|
| items           |      6 | 0.00074 |   0.00805 |   0.99962 | no drift    |
| order_value_inr |     10 | 0.00168 |   0.01327 |   0.88611 | no drift    |
| distance_km     |     10 | 9.53658 |   0.61784 |   0.00000 | significant |
| prep_time_min   |     10 | 0.00297 |   0.01436 |   0.83238 | no drift    |
| rider_load      |      5 | 0.00090 |   0.00477 |   1.00000 | no drift    |
| promo_used      |      1 | 0.00000 |   0.00805 |   0.99962 | no drift    |
| weather         |      4 | 0.23240 | nan       | nan       | significant |

Retraining rule: Investigate PSI >=0.1 with slice metrics; retrain after confirmed PSI >0.2 persists and labelled outcomes demonstrate degradation. Any change requires human approval and a passing validation gate.

## Cancellation fairness by city
| city      |   orders |   positives |   selection_rate |     TPR |     FPR |   precision |
|:----------|---------:|------------:|-----------------:|--------:|--------:|------------:|
| Bengaluru |      518 |          33 |          0.18726 | 0.57576 | 0.16082 |     0.19588 |
| Delhi     |      450 |          25 |          0.14889 | 0.52000 | 0.12706 |     0.19403 |
| Hyderabad |      426 |          29 |          0.17371 | 0.68966 | 0.13602 |     0.27027 |
| Mumbai    |      525 |          29 |          0.21905 | 0.62069 | 0.19556 |     0.15652 |
| Pune      |      473 |          41 |          0.15856 | 0.53659 | 0.12269 |     0.29333 |
 
Demographic parity difference 0.07016; equal opportunity difference 0.16966; selection ratio 0.67971 (flag below 0.80). Positive counts per city are small, making TPR estimates noisy. Consider calibrated city-level monitoring before intervention; city-specific thresholds may reduce disparity but complicate consistent cost policy.

## Privacy

Direct identifiers: order_id, customer_id, restaurant_id, ticket_id, interactions.user_id and policy doc_id. Quasi-identifiers: city, order_ts and free-text tickets. Other synthetic numeric, categorical and rating fields are non-identifying in this exercise but may be sensitive when combined. Logs omit identifiers and raw requests entirely. Pseudonymisation substitutes reversible/linked tokens; anonymisation irreversibly prevents reasonable re-identification.

## Human oversight

Risk below 0.050: no action; risk 0.050 to 0.100: automated confirmation; risk >= 0.100: human call. These are provisional operational bands, not experimentally validated interventions.

## Gaps

Docker image build and run, 200-request latency run, 20 sanitized log samples, full per-column privacy matrix and complete model-card/oversight cost evidence require additional validation.

## Full synthetic-field privacy inventory

| file              | column              | classification                  | logging decision   |
|:------------------|:--------------------|:--------------------------------|:-------------------|
| restaurants.csv   | restaurant_id       | direct identifier               | do not log         |
| restaurants.csv   | cuisine             | non-identifying synthetic field | aggregate only     |
| restaurants.csv   | rating              | non-identifying synthetic field | aggregate only     |
| restaurants.csv   | avg_prep_min        | non-identifying synthetic field | aggregate only     |
| restaurants.csv   | price_tier          | non-identifying synthetic field | aggregate only     |
| customers.csv     | customer_id         | direct identifier               | do not log         |
| customers.csv     | city                | quasi-identifier                | do not log         |
| customers.csv     | monthly_orders      | non-identifying synthetic field | aggregate only     |
| customers.csv     | avg_order_value_inr | non-identifying synthetic field | aggregate only     |
| customers.csv     | promo_share         | non-identifying synthetic field | aggregate only     |
| customers.csv     | late_night_share    | non-identifying synthetic field | aggregate only     |
| orders.csv        | order_id            | direct identifier               | do not log         |
| orders.csv        | customer_id         | direct identifier               | do not log         |
| orders.csv        | restaurant_id       | direct identifier               | do not log         |
| orders.csv        | order_ts            | quasi-identifier                | do not log         |
| orders.csv        | city                | quasi-identifier                | do not log         |
| orders.csv        | items               | non-identifying synthetic field | aggregate only     |
| orders.csv        | order_value_inr     | non-identifying synthetic field | aggregate only     |
| orders.csv        | distance_km         | non-identifying synthetic field | aggregate only     |
| orders.csv        | prep_time_min       | non-identifying synthetic field | aggregate only     |
| orders.csv        | rider_load          | non-identifying synthetic field | aggregate only     |
| orders.csv        | weather             | non-identifying synthetic field | aggregate only     |
| orders.csv        | payment_mode        | non-identifying synthetic field | aggregate only     |
| orders.csv        | promo_used          | non-identifying synthetic field | aggregate only     |
| orders.csv        | delivery_time_min   | non-identifying synthetic field | aggregate only     |
| orders.csv        | cancelled           | non-identifying synthetic field | aggregate only     |
| orders.csv        | refund_issued       | non-identifying synthetic field | aggregate only     |
| anomaly_truth.csv | order_id            | direct identifier               | do not log         |
| interactions.csv  | user_id             | direct identifier               | do not log         |
| interactions.csv  | restaurant_id       | direct identifier               | do not log         |
| interactions.csv  | rating              | non-identifying synthetic field | aggregate only     |
| tickets.csv       | ticket_id           | direct identifier               | do not log         |
| tickets.csv       | text                | quasi-identifier                | do not log         |
| tickets.csv       | category            | non-identifying synthetic field | aggregate only     |
| help_center.json  | doc_id              | direct identifier               | do not log         |
| help_center.json  | text                | quasi-identifier                | do not log         |
| golden_set.json   | question            | quasi-identifier                | do not log         |
| golden_set.json   | expected_doc_id     | non-identifying synthetic field | aggregate only     |

## Human oversight: measured band volumes

| band                           |   test orders |   expected per 1000 |
|:-------------------------------|--------------:|--------------------:|
| low: no action                 |          1471 |              614.97 |
| medium: automated confirmation |           493 |              206.10 |
| high: human call               |           428 |              178.93 |

A false negative costs INR 120; a false positive costs INR 15. Band actions require measured intervention efficacy before assigning a cost saving. Pseudonymisation preserves a linkable substitute identifier; anonymisation removes reasonable re-identification.
