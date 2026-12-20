# Cancellation model card
Intended use: prioritize proactive confirmation of synthetic orders, not automated penalties.
Training data: 9,568 cleaned synthetic orders, rare cancelled positive class.
Metrics and threshold: see reports/partB_cancel_risk.md and models/cancel_threshold.json.
Limitations: synthetic generator, possible temporal shifts, and scarce positives per city.
Ethical considerations: false positives trigger unnecessary contact; false negatives waste dispatch. Human oversight and city-level fairness monitoring are required.
