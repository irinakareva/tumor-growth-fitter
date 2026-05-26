"""
Tumor growth model equations and fitting utilities.

Candidate models:
  1. Logistic
  2. Gompertz
  3. Hyperbolic-exponential / truncated Malthusian
  4. Exponential-linear F-model
  5. Three-stage F-model

Default fitting uses log-volume residuals because tumor-volume errors are often closer
multiplicative than additive. Raw-volume residuals are also available.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution, least_squares

Array = np.ndarray


def _as_array(x) -> Array:
    return np.asarray(x, dtype=float)


def shifted_time(t: Sequence[float]) -> Array:
    """Shift time so the first observation is model time 0."""
    t = _as_array(t)
    return t - np.nanmin(t)


def trunc_exp_m0(q: Sequence[float] | float, s: float, B: float) -> Array:
    """
    Moment-generating function for truncated exponential distribution on [0, B]
    with density proportional to exp(-s*a):

        M0(q) = s * (1 - exp(B*(q-s))) / ((1 - exp(-B*s)) * (s-q))

    The q=s point is removable, with limit:

        M0(s) = s*B / (1 - exp(-B*s))

    This form is numerically stabilized using expm1 and explicit limit handling.
    """
    q_arr = np.asarray(q, dtype=float)
    scalar = q_arr.ndim == 0
    q_flat = np.atleast_1d(q_arr).astype(float)

    if s <= 0 or B <= 0:
        out = np.full_like(q_flat, np.inf)
        return out[0] if scalar else out

    x = B * (q_flat - s)
    denom_norm = -np.expm1(-B * s)  # 1 - exp(-B*s), stable and positive
    z = s - q_flat
    out = np.empty_like(q_flat)

    near = np.abs(z) < 1e-8 * max(1.0, abs(s))
    out[near] = s * B / denom_norm

    far = ~near
    if np.any(far):
        # numerator: 1 - exp(x) = -expm1(x)
        # if x is very large, this genuinely becomes very large in magnitude;
        # that is allowed, but cap to avoid floating overflow during optimization.
        xf = np.clip(x[far], -700, 700)
        numer = -np.expm1(xf)
        denom = denom_norm * z[far]
        out[far] = s * numer / denom

    # MGF must be positive for valid q/s/B. Numerical overflow can produce inf.
    out = np.where(out > 0, out, np.inf)
    return out[0] if scalar else out


def trunc_exp_m0_scalar(q: float, s: float, B: float) -> float:
    """Fast scalar version of trunc_exp_m0 for use inside ODE/RK loops."""
    if s <= 0 or B <= 0 or not math.isfinite(q):
        return math.inf
    denom_norm = -math.expm1(-B * s)
    z = s - q
    if abs(z) < 1e-8 * max(1.0, abs(s)):
        return s * B / denom_norm
    x = B * (q - s)
    x = max(min(x, 700.0), -700.0)
    numer = -math.expm1(x)
    denom = denom_norm * z
    val = s * numer / denom
    return val if val > 0 and math.isfinite(val) else math.inf


def logistic_predict(t: Sequence[float], p: Sequence[float]) -> Array:
    k, C, N0 = p
    t = _as_array(t)
    if k <= 0 or C <= 0 or N0 <= 0 or C <= N0 * 1.000001:
        return np.full_like(t, np.inf)
    return C / (1.0 + (C / N0 - 1.0) * np.exp(-k * t))


def gompertz_predict(t: Sequence[float], p: Sequence[float]) -> Array:
    b, k, N0 = p
    t = _as_array(t)
    if b <= 0 or k <= 0 or N0 <= 0:
        return np.full_like(t, np.inf)
    return N0 * np.exp(b * (1.0 - np.exp(-k * t)))


def hyperexp_predict(t: Sequence[float], p: Sequence[float]) -> Array:
    s, B, N0 = p
    t = _as_array(t)
    if s <= 0 or B <= 0 or N0 <= 0:
        return np.full_like(t, np.inf)
    return N0 * trunc_exp_m0(t, s, B)


def exp_linear_predict(t: Sequence[float], p: Sequence[float]) -> Array:
    k, s, B, N0 = p
    t = _as_array(t)
    if k <= 0 or s <= 0 or B <= 0 or N0 <= 0:
        return np.full_like(t, np.inf)
    return _predict_from_q_ode(t, k=k, s=s, B=B, N0=N0, K=None, r=None)


def three_stage_predict(t: Sequence[float], p: Sequence[float]) -> Array:
    k, s, B, K, r, N0 = p
    t = _as_array(t)
    if k <= 0 or s <= 0 or B <= 0 or K <= 0 or r <= 0 or N0 <= 0:
        return np.full_like(t, np.inf)
    return _predict_from_q_ode(t, k=k, s=s, B=B, N0=N0, K=K, r=r)


def _predict_from_q_ode(t: Array, k: float, s: float, B: float, N0: float,
                        K: Optional[float], r: Optional[float]) -> Array:
    """
    Integrate the scalar auxiliary variable q(t), then compute N(t)=N0*M0(q(t)).

    This intentionally uses a bounded fixed-step RK4 integrator rather than solve_ivp.
    During global optimization, SciPy's adaptive ODE solvers can spend a long time on
    pathological parameter proposals. For model fitting, a fast robust scalar integrator
    is preferable; exact recovery tests verify that this is sufficiently accurate for the
    intended synthetic/reference examples.
    """
    t = _as_array(t)
    if len(t) == 0:
        return np.array([])

    order = np.argsort(t)
    ts = t[order]
    t_end = float(np.max(ts))
    if t_end <= 0:
        pred = N0 * trunc_exp_m0(np.zeros_like(t), s, B)
        return pred

    if not np.isfinite(k+s+B+N0) or k <= 0 or s <= 0 or B <= 0 or N0 <= 0:
        return np.full_like(t, np.inf)
    if K is not None and (K <= 0 or r is None or r <= 0):
        return np.full_like(t, np.inf)

    def dqdt(q: float) -> float:
        m0 = trunc_exp_m0_scalar(q, s, B)
        if (not np.isfinite(m0)) or m0 <= 0:
            return 0.0
        N = N0 * m0
        if (not np.isfinite(N)) or N <= 0:
            return 0.0
        if K is None:
            val = k / N
        else:
            # Three-stage model. If N>K, this term is negative, pushing q and N back down.
            # Compute 1 - (N/K)^r in log-space so pathological optimizer
            # proposals do not overflow. For extreme values we only need the
            # direction/magnitude to be penalized, not the exact astronomical number.
            log_term = r * math.log(max(N / K, 1e-300))
            if log_term > 50.0:
                sat = -math.exp(50.0)
            elif log_term < -50.0:
                sat = 1.0
            else:
                sat = 1.0 - math.exp(log_term)
            val = k * sat / N
        if not math.isfinite(val):
            return 0.0
        # Clamp extreme proposals during optimization. Valid fitted solutions are far inside this.
        return float(np.clip(val, -1e6, 1e6))

    # Integrate only to requested observation times. Use a modest number of RK4 substeps
    # between observations; this is much faster and more predictable than adaptive ODE
    # solving inside differential evolution.
    q_vals = np.empty_like(ts)
    q = 0.0
    current_t = 0.0
    for i, target_t in enumerate(ts):
        target_t = float(target_t)
        if target_t <= 0:
            q_vals[i] = 0.0
            continue
        interval = target_t - current_t
        if interval > 0:
            # At least 4 substeps per interval; cap tiny steps to avoid excessive loops.
            n_steps = int(max(3, min(40, math.ceil(interval * 4))))
            h = interval / n_steps
            for _ in range(n_steps):
                k1 = dqdt(q)
                k2 = dqdt(q + 0.5*h*k1)
                k3 = dqdt(q + 0.5*h*k2)
                k4 = dqdt(q + h*k3)
                q += (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
                if not np.isfinite(q):
                    return np.full_like(t, np.inf)
                q = float(np.clip(q, -1e6, 1e6))
            current_t = target_t
        q_vals[i] = q

    pred_sorted = N0 * trunc_exp_m0(q_vals, s, B)
    if np.any(~np.isfinite(pred_sorted)) or np.any(pred_sorted <= 0):
        return np.full_like(t, np.inf)
    pred = np.empty_like(t)
    pred[order] = pred_sorted
    return pred

@dataclass
class ModelSpec:
    name: str
    param_names: List[str]
    predict: Callable[[Sequence[float], Sequence[float]], Array]
    bounds: Callable[[Array, Array], List[Tuple[float, float]]]
    starts: Callable[[Array, Array], List[List[float]]]
    interpretation: str

    @property
    def n_params(self) -> int:
        return len(self.param_names)


def make_model_specs() -> Dict[str, ModelSpec]:
    def y_stats(y):
        yp = y[np.isfinite(y) & (y > 0)]
        ymin = float(np.min(yp)); ymax = float(np.max(yp)); y0 = float(yp[0])
        return ymin, ymax, y0

    def t_stats(t):
        tt = t[np.isfinite(t)]
        return float(np.min(tt)), float(np.max(tt)), max(float(np.max(tt)-np.min(tt)), 1.0)

    def logistic_bounds(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        return [(1e-5/span, 20/span), (max(ymax*1.001, y0*1.01), ymax*1e4), (ymin*0.05, ymax*2)]
    def logistic_starts(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        return [[1/span, ymax*1.5, y0], [3/span, ymax*3, y0], [0.3/span, ymax*10, y0]]

    def gompertz_bounds(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        return [(1e-4, 20), (1e-5/span, 20/span), (ymin*0.05, ymax*2)]
    def gompertz_starts(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        b = max(math.log(ymax / max(y0, 1e-12)), 0.5)
        return [[b, 1/span, y0], [b*2, 0.5/span, y0], [max(b/2,0.1), 3/span, y0]]

    def hyper_bounds(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        # s has same units as q=t here; it can be less than max(t). Do not constrain s>tmax.
        return [(1e-4*span, 20*span), (1e-4/span, 50/span), (ymin*0.05, ymax*2)]
    def hyper_starts(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        return [[0.5*span, 2/span, y0], [span, 1/span, y0], [2*span, 0.5/span, y0], [0.25*span, 5/span, y0]]

    def exp_lin_bounds(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        return [(1e-6*ymax/span, 1e4*ymax/span), (1e-4, 200), (1e-4, 50), (ymin*0.05, ymax*2)]
    def exp_lin_starts(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        return [[y0/span, 4, 2, y0], [ymax/span, 4, 2, y0], [10*y0/span, 2, 5, y0], [0.1*ymax/span, 8, 1, y0], [10*ymax/span, 4, 2, y0]]

    def three_bounds(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        return [(1e-6*ymax/span, 1e4*ymax/span), (1e-4, 200), (1e-4, 50), (ymax*1.001, ymax*1e4), (0.1, 10), (ymin*0.05, ymax*2)]
    def three_starts(t, y):
        ymin, ymax, y0 = y_stats(y); _, _, span = t_stats(t)
        return [[y0/span, 4, 2, ymax*1.5, 2, y0], [ymax/span, 4, 2, ymax*2, 2, y0], [0.1*ymax/span, 8, 1, ymax*5, 1, y0], [10*ymax/span, 4, 2, ymax*1.05, 2, y0]]

    return {
        "Logistic": ModelSpec(
            "Logistic", ["k", "C", "N0"], logistic_predict, logistic_bounds, logistic_starts,
            "Best interpreted as a saturating growth curve. If polymorphic, Table 1 links it to frequency-dependent growth with uniformly distributed external resource; C is unreliable if plateau data are absent.",
        ),
        "Gompertz": ModelSpec(
            "Gompertz", ["b", "k", "N0"], gompertz_predict, gompertz_bounds, gompertz_starts,
            "More consistent with a monomorphic or clonally converged population, or growth deceleration through quiescence/proliferation switching.",
        ),
        "Hyperbolic-exponential": ModelSpec(
            "Hyperbolic-exponential", ["s", "B", "N0"], hyperexp_predict, hyper_bounds, hyper_starts,
            "Polymorphic independent Malthusian clones with truncated-exponential growth-rate distribution; dormancy-like slow phase followed by rapid expansion.",
        ),
        "Exponential-linear": ModelSpec(
            "Exponential-linear", ["k", "s", "B", "N0"], exp_linear_predict, exp_lin_bounds, exp_lin_starts,
            "Polymorphic frequency-dependent F-model with resource shared uniformly; transitions from exponential-like to approximately linear growth. Phenomenologically close to Simeoni-style exponential-linear growth.",
        ),
        "Three-stage": ModelSpec(
            "Three-stage", ["k", "s", "B", "K", "r", "N0"], three_stage_predict, three_bounds, three_starts,
            "Polymorphic F-model with bounded resource: exponential-like, linear-like, then saturation. K is unreliable if saturation/plateau data are absent.",
        ),
    }


@dataclass
class FitResult:
    model: str
    params: Dict[str, float]
    rmse: float
    sse: float
    aic: float
    aicc: float
    bic: float
    n: int
    k_params: int
    success: bool
    message: str
    predictions: Array
    residuals: Array
    interpretation: str
    warnings: List[str]


def _residuals_for_fit(log_params: Array, spec: ModelSpec, t_obs: Array, y_obs: Array, objective: str) -> Array:
    # Optimizers will try absurd parameter values. Return a finite penalty quickly
    # instead of allowing overflow to propagate into SciPy internals.
    if np.any(~np.isfinite(log_params)) or np.any(log_params < -100) or np.any(log_params > 100):
        return np.full_like(y_obs, 1e6, dtype=float)
    params = np.exp(log_params)
    pred = spec.predict(t_obs, params)
    y_max = max(float(np.nanmax(y_obs)), 1.0)
    bad = (~np.isfinite(pred)) | (pred <= 0) | (pred > y_max * 1e8)
    if np.any(bad):
        return np.full_like(y_obs, 1e6, dtype=float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if objective == "log":
            r = np.log(pred) - np.log(y_obs)
        elif objective == "relative":
            r = (pred - y_obs) / y_obs
        elif objective == "raw":
            scale = max(float(np.nanstd(y_obs)), 1.0)
            r = (pred - y_obs) / scale
        else:
            raise ValueError("objective must be 'log', 'relative', or 'raw'")
    if np.any(~np.isfinite(r)):
        return np.full_like(y_obs, 1e6, dtype=float)
    return np.clip(r, -1e6, 1e6)


def fit_model(spec: ModelSpec, t_obs: Array, y_obs: Array, objective: str = "log",
              seed: int = 1, maxiter: int = 120, known_starts: Optional[List[List[float]]] = None) -> FitResult:
    bounds_raw = spec.bounds(t_obs, y_obs)
    log_bounds = [(math.log(lo), math.log(hi)) for lo, hi in bounds_raw]

    def obj(x):
        r = _residuals_for_fit(x, spec, t_obs, y_obs, objective)
        with np.errstate(over="ignore", invalid="ignore"):
            val = float(np.sum(r*r))
        return val if math.isfinite(val) else 1e300

    starts = []
    # Put known starts first. In validation mode (maxiter=0), use only known starts
    # if supplied, so exact recovery tests do not waste time on heuristic starts.
    if known_starts:
        for st in known_starts:
            if len(st) == spec.n_params:
                starts.append(st)
    if not (maxiter == 0 and starts):
        for st in spec.starts(t_obs, y_obs):
            if len(st) == spec.n_params:
                starts.append(st)

    best_x = None
    best_sse = np.inf
    messages = []

    # Global search. Set maxiter=0 to skip this and use only supplied/local starts
    # (useful for fast unit tests and exact synthetic recovery checks).
    if maxiter > 0:
        try:
            de = differential_evolution(
                obj,
                log_bounds,
                seed=seed,
                maxiter=maxiter,
                popsize=8,
                tol=1e-7,
                polish=False,
                updating="immediate",
                workers=1,
            )
            best_x = de.x
            best_sse = de.fun
            messages.append(f"DE sse={de.fun:.4g}")
        except Exception as e:
            messages.append(f"DE failed: {e}")

    # Multi-start local refinement.
    local_x0s = []
    if best_x is not None:
        local_x0s.append(best_x)
    for st in starts:
        clipped = []
        for val, (lo, hi) in zip(st, bounds_raw):
            clipped.append(min(max(val, lo*1.000001), hi/1.000001))
        local_x0s.append(np.log(clipped))

    for x0 in local_x0s:
        try:
            start_sse = obj(x0)
            if start_sse < best_sse:
                best_sse = start_sse
                best_x = x0
            # Exact synthetic starts should return immediately; this keeps validation tests fast.
            if start_sse < 1e-12:
                messages.append(f"Exact/near-exact start sse={start_sse:.4g}")
                if maxiter == 0:
                    break
                continue
            ls = least_squares(
                lambda x: _residuals_for_fit(x, spec, t_obs, y_obs, objective),
                x0=x0,
                bounds=([b[0] for b in log_bounds], [b[1] for b in log_bounds]),
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
                max_nfev=500,
            )
            with np.errstate(over="ignore", invalid="ignore"):
                sse = float(np.sum(ls.fun*ls.fun))
            if not math.isfinite(sse):
                sse = 1e300
            if sse < best_sse:
                best_sse = sse
                best_x = ls.x
            messages.append(f"LS sse={sse:.4g}")
        except Exception as e:
            messages.append(f"LS failed: {e}")

    if best_x is None:
        pred = np.full_like(y_obs, np.nan)
        resid = np.full_like(y_obs, np.nan)
        return FitResult(spec.name, {}, np.inf, np.inf, np.inf, np.inf, np.inf, len(y_obs), spec.n_params, False, "; ".join(messages), pred, resid, spec.interpretation, ["Fit failed."])

    params = np.exp(best_x)
    pred = spec.predict(t_obs, params)
    resid = _residuals_for_fit(best_x, spec, t_obs, y_obs, objective)
    n = len(y_obs)
    k_params = spec.n_params
    with np.errstate(over="ignore", invalid="ignore"):
        sse = float(np.sum(resid*resid))
    if not math.isfinite(sse):
        sse = 1e300
    rmse = float(math.sqrt(sse / max(n, 1)))
    # Information criteria on the residual scale selected.
    sse_for_ic = max(sse, 1e-300)
    aic = n * math.log(sse_for_ic / n) + 2 * k_params if n > 0 else np.inf
    aicc = aic + (2*k_params*(k_params+1))/(n-k_params-1) if n > k_params + 1 else np.inf
    bic = n * math.log(sse_for_ic / n) + k_params * math.log(n) if n > 0 else np.inf
    params_dict = {name: float(val) for name, val in zip(spec.param_names, params)}
    warnings = make_warnings(spec, t_obs, y_obs, params)
    return FitResult(spec.name, params_dict, rmse, sse, aic, aicc, bic, n, k_params, True, "; ".join(messages), pred, resid, spec.interpretation, warnings)


def make_warnings(spec: ModelSpec, t_obs: Array, y_obs: Array, params: Sequence[float]) -> List[str]:
    warnings: List[str] = []
    y = _as_array(y_obs)
    t = _as_array(t_obs)
    ymax = float(np.max(y))
    # crude plateau evidence: last 3 mean values flattening relative to total growth.
    unique_t = np.unique(t)
    if len(unique_t) >= 4:
        means = np.array([np.mean(y[t == tt]) for tt in unique_t])
        total_change = max(float(np.max(means)-np.min(means)), 1e-12)
        late_slope = abs(float(means[-1]-means[-3])) / total_change if len(means) >= 3 else 1.0
    else:
        late_slope = 1.0
    if spec.name == "Logistic":
        C = params[1]
        if C > 2.0*ymax or late_slope > 0.25:
            warnings.append("Logistic carrying capacity C is mostly extrapolated; data do not show a strong plateau.")
    if spec.name == "Three-stage":
        K = params[3]
        if K > 2.0*ymax or late_slope > 0.25:
            warnings.append("Three-stage carrying capacity K is mostly extrapolated; saturation is weakly informed by the data.")
    if len(unique_t) < 6:
        warnings.append("Few timepoints; model discrimination is likely weak.")
    return warnings


def fit_all_models(t: Sequence[float], y: Sequence[float], objective: str = "log", seed: int = 1,
                   maxiter: int = 120, known_starts: Optional[Dict[str, List[List[float]]]] = None) -> List[FitResult]:
    t = shifted_time(t)
    y = _as_array(y)
    ok = np.isfinite(t) & np.isfinite(y) & (y > 0)
    t_obs = t[ok]
    y_obs = y[ok]
    specs = make_model_specs()
    results = []
    for name, spec in specs.items():
        ks = known_starts.get(name, []) if known_starts else []
        results.append(fit_model(spec, t_obs, y_obs, objective=objective, seed=seed, maxiter=maxiter, known_starts=ks))
    return sorted(results, key=lambda r: (r.aicc, r.rmse))


def flatten_replicate_table(table: Array) -> Tuple[Array, Array]:
    """
    Convert a fitter-style table to observation vectors.
    First column = time. Remaining columns = replicate tumor volumes.
    """
    arr = _as_array(table)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Input table must have at least two columns: time and one measurement.")
    t_col = arr[:, 0]
    t_obs, y_obs = [], []
    for i, ti in enumerate(t_col):
        for val in arr[i, 1:]:
            if np.isfinite(ti) and np.isfinite(val) and val > 0:
                t_obs.append(float(ti)); y_obs.append(float(val))
    return np.array(t_obs), np.array(y_obs)

# -----------------------------------------------------------------------------
# Reporting, ambiguity assessment, and sampling suggestions
# -----------------------------------------------------------------------------

@dataclass
class SupportSummary:
    best_model: str
    tier1: List[Tuple[str, float]]
    tier2: List[Tuple[str, float]]
    tier3: List[Tuple[str, float]]
    rmse_best_model: str
    rmse_disagrees_with_aicc: bool
    ambiguity_statement: str
    data_limitations: List[str]
    confidence: str


def delta_aicc(results: List[FitResult]) -> Dict[str, float]:
    finite = [r for r in results if np.isfinite(r.aicc)]
    if not finite:
        return {r.model: np.inf for r in results}
    best = min(r.aicc for r in finite)
    return {r.model: float(r.aicc - best) if np.isfinite(r.aicc) else np.inf for r in results}


def make_support_summary(results: List[FitResult], t_obs: Sequence[float], y_obs: Sequence[float]) -> SupportSummary:
    """Create model-support tiers and data-adequacy statements.

    Tier cutoffs use conventional rough AIC heuristics:
      Tier 1: ΔAICc <= 2, comparable support
      Tier 2: 2 < ΔAICc <= 7, weaker/plausible support
      Tier 3: ΔAICc > 7, poorly supported relative to best
    """
    if not results:
        return SupportSummary("None", [], [], [], "None", False, "No fits available.", ["No fit results were produced."], "insufficient")
    results = sorted(results, key=lambda r: (r.aicc, r.rmse))
    d = delta_aicc(results)
    tier1 = [(r.model, d[r.model]) for r in results if d[r.model] <= 2.0]
    tier2 = [(r.model, d[r.model]) for r in results if 2.0 < d[r.model] <= 7.0]
    tier3 = [(r.model, d[r.model]) for r in results if d[r.model] > 7.0]
    best = results[0]
    rmse_best = min(results, key=lambda r: r.rmse)
    rmse_disagree = rmse_best.model != best.model

    limitations: List[str] = []
    # Combine model-specific warnings, but do not duplicate.
    seen = set()
    for r in results:
        for w in r.warnings:
            if w not in seen:
                limitations.append(w)
                seen.add(w)

    t = _as_array(t_obs)
    y = _as_array(y_obs)
    unique_t = np.unique(t[np.isfinite(t)])
    if len(unique_t) < 6:
        msg = "Few distinct timepoints; model discrimination and parameter identifiability are likely weak."
        if msg not in seen:
            limitations.append(msg); seen.add(msg)
    # Early/late coverage heuristics from time spacing and observed dynamics.
    if len(unique_t) >= 4:
        means = np.array([np.mean(y[t == tt]) for tt in unique_t])
        early_fold = means[1] / max(means[0], 1e-12)
        last_change = abs(means[-1] - means[-2]) / max(abs(means[-1] - means[0]), 1e-12)
        if early_fold > 2.5:
            msg = "Sparse early-growth coverage; onset/lag dynamics may be under-resolved."
            if msg not in seen:
                limitations.append(msg); seen.add(msg)
        if last_change > 0.15:
            msg = "No clear late plateau; carrying-capacity or saturation parameters are likely extrapolated."
            if msg not in seen:
                limitations.append(msg); seen.add(msg)
    if len(tier1) > 1:
        names = ", ".join(m for m, _ in tier1)
        ambiguity = f"The current data do not clearly distinguish among Tier 1 models: {names}."
        limitations.append("Multiple models have comparable AICc support; biological interpretation should be conditional, not single-mechanism.")
        confidence = "low-to-moderate"
    else:
        # Check how separated the winner is.
        if tier2:
            ambiguity = f"{best.model} is best supported, but at least one alternative remains plausible by AICc."
            confidence = "moderate"
        else:
            ambiguity = f"{best.model} is clearly best supported among the tested models under this objective."
            confidence = "moderate-to-high"
    if rmse_disagree:
        limitations.append(f"AICc winner ({best.model}) differs from RMSE winner ({rmse_best.model}); parsimony affects the conclusion.")
    return SupportSummary(best.model, tier1, tier2, tier3, rmse_best.model, rmse_disagree, ambiguity, limitations, confidence)


def _predict_result_at_times(result: FitResult, t_shift_grid: Array) -> Array:
    specs = make_model_specs()
    spec = specs[result.model]
    params = [result.params[pn] for pn in spec.param_names]
    return spec.predict(t_shift_grid, params)


def quick_sampling_suggestion(results: List[FitResult], t_original: Sequence[float], y_obs: Sequence[float],
                              top_delta: float = 4.0, n_suggestions: int = 3,
                              horizon_intervals: float = 5.0) -> Dict[str, object]:
    """Fast heuristic next-sampling recommendation.

    Uses top competing models and recommends future times where their log-scale
    predictions diverge most. This is a heuristic model-discrimination suggestion,
    not a formal optimal design.
    """
    if len(results) < 2:
        return {"times": [], "reason": "Not enough fitted models to suggest discriminating sampling times.", "top_models": []}
    results = sorted(results, key=lambda r: (r.aicc, r.rmse))
    d = delta_aicc(results)
    top = [r for r in results if d[r.model] <= top_delta and r.success]
    second_delta = np.inf
    successful = [r for r in results if r.success]
    if len(successful) > 1:
        second_delta = d.get(successful[1].model, np.inf)
    if len(top) < 2:
        # Use top two anyway for optional confirmation, but mark this as low urgency.
        top = successful[:2]
    if len(top) < 2:
        return {"times": [], "reason": "Only one successful model fit; no model-discrimination sampling suggestion available.", "top_models": [r.model for r in top]}

    t_orig = _as_array(t_original)
    finite_t = t_orig[np.isfinite(t_orig)]
    if len(finite_t) < 2:
        return {"times": [], "reason": "Need at least two timepoints to infer a future sampling grid.", "top_models": [r.model for r in top]}
    t_min = float(np.min(finite_t)); t_max = float(np.max(finite_t))
    unique_t = np.unique(finite_t)
    if len(unique_t) > 1:
        dt = float(np.median(np.diff(unique_t)))
    else:
        dt = 1.0
    dt = max(dt, 1e-6)
    horizon = horizon_intervals * dt
    future = np.linspace(t_max + 0.5*dt, t_max + horizon, 80)
    shifted_future = future - t_min

    preds = []
    valid_models = []
    for r in top:
        p = _predict_result_at_times(r, shifted_future)
        if np.all(np.isfinite(p)) and np.all(p > 0):
            preds.append(np.log(p))
            valid_models.append(r.model)
    if len(preds) < 2:
        return {"times": [], "reason": "Top model projections were not finite over the future window.", "top_models": [r.model for r in top]}
    pred_mat = np.vstack(preds)
    spread = np.nanstd(pred_mat, axis=0)
    # Avoid recommending nearly identical adjacent times: greedily enforce spacing.
    order = np.argsort(spread)[::-1]
    chosen: List[float] = []
    min_gap = 0.8 * dt
    for idx in order:
        cand = float(future[idx])
        if all(abs(cand - c) >= min_gap for c in chosen):
            chosen.append(cand)
        if len(chosen) >= n_suggestions:
            break
    primary_time = float(future[order[0]]) if len(order) else (chosen[0] if chosen else float(t_max + dt))
    chosen = sorted(chosen)
    if second_delta <= 2.0:
        urgency = "high"
        urgency_text = "Recommended: current top models are statistically comparable, so additional data are likely useful for discrimination."
    elif second_delta <= 7.0:
        urgency = "moderate"
        urgency_text = "Potentially useful: one or more alternatives remain plausible, so additional data could improve confidence."
    elif second_delta <= 10.0:
        urgency = "low"
        urgency_text = "Optional: the current best model is moderately separated, but confirmatory sampling may still be useful."
    else:
        urgency = "confirmatory"
        urgency_text = "Optional confirmation only: the current best model is strongly separated by AICc under this objective."
    reason = (
        "Fast heuristic: recommended times are where the top fitted models "
        "diverge most on log-volume scale beyond the current observation window."
    )
    return {
        "times": chosen,
        "primary_time": primary_time,
        "reason": reason,
        "urgency": urgency,
        "urgency_text": urgency_text,
        "top_models": valid_models,
        "last_observed_time": t_max,
        "median_interval": dt,
        "max_log_prediction_spread": float(np.nanmax(spread)),
    }


def summarize_sampling_text(suggestion: Dict[str, object]) -> List[str]:
    times = suggestion.get("times", [])
    if not times:
        return [str(suggestion.get("reason", "No sampling suggestion available."))]
    models = suggestion.get("top_models", [])
    model_txt = ", ".join(models) if models else "top competing models"
    t_txt = ", ".join(f"{t:.3g}" for t in times)
    primary = suggestion.get("primary_time", times[0])
    urgency_text = suggestion.get("urgency_text", "")
    return [
        f"Guidance level: {urgency_text}",
        f"Minimal next step: sample once near t = {float(primary):.3g}.",
        f"Recommended practical design: sample at {t_txt} if feasible.",
        f"Best-case design: collect these timepoints with the same replicate structure as the original experiment, and run the slower simulation/refit sampling-design check.",
        f"Rationale: these times maximize projected separation among {model_txt} on log-volume scale.",
        "This is a quick heuristic, not a full optimal-design/profile-likelihood calculation.",
    ]
