"""Fast synthetic recovery checks using known generating starts.
This verifies equations and local fitting without running slow global optimization.
"""
import numpy as np
from tumor_growth_models import (
    logistic_predict, gompertz_predict, hyperexp_predict, exp_linear_predict, three_stage_predict,
    make_model_specs, fit_model
)

CASES = [
    ("Logistic", np.linspace(0, 40, 12), [0.18, 1500.0, 40.0], logistic_predict),
    ("Gompertz", np.linspace(0, 40, 12), [4.0, 0.08, 30.0], gompertz_predict),
    ("Hyperbolic-exponential", np.linspace(0, 7, 15), [4.0, 2.0, 10.0], hyperexp_predict),
    ("Exponential-linear", np.linspace(0, 80, 18), [90.0, 4.0, 2.0, 10.0], exp_linear_predict),
    ("Three-stage", np.linspace(0, 120, 22), [120.0, 4.0, 2.0, 1400.0, 2.0, 10.0], three_stage_predict),
]

specs = make_model_specs()
print("Fast synthetic recovery checks")
print("These should all have very small RMSE.\n")
for name, t, p, fn in CASES:
    y = fn(t, p)
    result = fit_model(specs[name], t, y, objective="log", maxiter=0, known_starts=[p])
    print(f"{name:<24} RMSE={result.rmse:.3e}  success={result.success}")
print("\nDone.")
