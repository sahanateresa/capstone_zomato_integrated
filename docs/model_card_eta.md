# ETA model card
Intended use: synthetic delivery-time estimation, not real-world dispatch.
Training data: 9,568 cleaned synthetic orders; held-out test 2,392.
Metrics and segment RMSE: see reports/partB_eta_model.md.
Limitations: missing distance and synthetic relationships; prep-time and rider-load availability assumed at serving time.
Ethical considerations: inaccurate estimates can disproportionately affect customers in certain cities or weather conditions. Monitor segment residuals before deployment.
