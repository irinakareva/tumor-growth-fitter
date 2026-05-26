from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from tumor_growth_models import (
    trunc_exp_m0,
    logistic_predict, gompertz_predict, hyperexp_predict, exp_linear_predict, three_stage_predict,
    make_model_specs, fit_model,
)


def assert_exact_fit(model_name, t, y, known_start, objective="log"):
    spec = make_model_specs()[model_name]
    r = fit_model(spec, t, y, objective=objective, seed=3, maxiter=0, known_starts=[known_start])
    assert r.success
    assert r.rmse < 1e-3, (r.model, r.rmse, r.params, r.message)


def test_m0_crosses_q_equals_s():
    s, B, N0 = 4.0, 2.0, 10.0
    q = np.array([3.9, 4.0, 4.1])
    y = N0 * trunc_exp_m0(q, s, B)
    assert np.all(np.isfinite(y))
    assert np.all(y > 0)
    expected_limit = N0 * s * B / (1 - np.exp(-B*s))
    assert abs(y[1] - expected_limit) / expected_limit < 1e-10


def test_logistic_exact_fit():
    t = np.linspace(0, 40, 12)
    p = [0.18, 1500.0, 40.0]
    y = logistic_predict(t, p)
    assert_exact_fit("Logistic", t, y, p)


def test_gompertz_exact_fit():
    t = np.linspace(0, 40, 12)
    p = [4.0, 0.08, 30.0]
    y = gompertz_predict(t, p)
    assert_exact_fit("Gompertz", t, y, p)


def test_hyperexp_exact_fit():
    t = np.linspace(0, 7, 15)
    p = [4.0, 2.0, 10.0]
    y = hyperexp_predict(t, p)
    assert_exact_fit("Hyperbolic-exponential", t, y, p)


def test_exp_linear_exact_fit():
    t = np.linspace(0, 80, 18)
    p = [90.0, 4.0, 2.0, 10.0]
    y = exp_linear_predict(t, p)
    assert_exact_fit("Exponential-linear", t, y, p)


def test_three_stage_exact_fit():
    t = np.linspace(0, 120, 22)
    p = [120.0, 4.0, 2.0, 1400.0, 2.0, 10.0]
    y = three_stage_predict(t, p)
    assert_exact_fit("Three-stage", t, y, p)
