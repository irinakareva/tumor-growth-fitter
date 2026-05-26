"""Optional slower sampling-design calculation.

This script estimates which future sampling schedule is most likely to reduce
model ambiguity. It has two modes:

  fixed  = faster simulation using current fitted parameters, no refitting
  refit  = slower simulation with refitting after simulated future data

Use fixed first. Use refit only when you are prepared to wait.
"""
from __future__ import annotations

import argparse
import numpy as np

from run_fitter import read_table
from tumor_growth_models import (
    fit_all_models,
    fit_model,
    make_model_specs,
    flatten_replicate_table,
    shifted_time,
    delta_aicc,
)


def candidate_designs(t_obs, n_future=3):
    t = np.asarray(t_obs, dtype=float)
    unique_t = np.unique(t[np.isfinite(t)])
    tmax = float(np.max(unique_t))
    if len(unique_t) > 1:
        dt = float(np.median(np.diff(unique_t)))
    else:
        dt = 1.0
    patterns = [
        list(range(1, n_future + 1)),       # near
        list(range(2, n_future + 2)),       # medium
        [1, 3, 5][:n_future],               # spaced
    ]
    designs = []
    seen = set()
    for pat in patterns:
        if len(pat) < n_future:
            continue
        times = tuple(round(tmax + p*dt, 10) for p in pat)
        if times not in seen:
            designs.append(np.array(times, dtype=float))
            seen.add(times)
    return designs


def predict_result(result, times_orig, t_min):
    specs = make_model_specs()
    spec = specs[result.model]
    params = [result.params[pn] for pn in spec.param_names]
    return spec.predict(np.asarray(times_orig, dtype=float) - t_min, params)


def estimate_log_noise(best_result):
    r = np.asarray(best_result.residuals, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return 0.15
    return max(float(np.std(r, ddof=1)), 0.03)


def log_sse_for_fixed_model(result, t_aug, y_aug, t_min):
    pred = predict_result(result, t_aug, t_min)
    bad = (~np.isfinite(pred)) | (pred <= 0) | (~np.isfinite(y_aug)) | (y_aug <= 0)
    if np.any(bad):
        return np.inf
    r = np.log(pred) - np.log(y_aug)
    return float(np.sum(r*r))


def fixed_parameter_design_score(design, top, t_obs, y_obs, t_min, noise_sd, rng, n_sim):
    """Fast approximate simulation: add noisy future observations, compare fixed-parameter SSE/AICc."""
    correct = 0
    unique = 0
    gaps = []
    total = 0
    n_base = len(y_obs)
    for truth in top:
        mu = predict_result(truth, design, t_min)
        if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
            continue
        for _ in range(n_sim):
            y_new = mu * np.exp(rng.normal(0.0, noise_sd, size=len(mu)))
            t_aug = np.concatenate([t_obs, design])
            y_aug = np.concatenate([y_obs, y_new])
            aiccs = []
            for r in top:
                sse = log_sse_for_fixed_model(r, t_aug, y_aug, t_min)
                n = len(y_aug)
                k = r.k_params
                if not np.isfinite(sse):
                    aicc = np.inf
                else:
                    aic = n * np.log(max(sse, 1e-300) / n) + 2*k
                    aicc = aic + (2*k*(k+1))/(n-k-1) if n > k+1 else np.inf
                aiccs.append((r.model, aicc))
            aiccs = sorted(aiccs, key=lambda x: x[1])
            best_model = aiccs[0][0]
            if best_model == truth.model:
                correct += 1
            if len(aiccs) > 1:
                gap = aiccs[1][1] - aiccs[0][1]
                gaps.append(gap)
                if gap > 2.0:
                    unique += 1
            total += 1
    return correct, unique, gaps, total


def refit_models(model_names, t_aug, y_aug, objective, seed, maxiter, known_start_map=None):
    specs = make_model_specs()
    results = []
    for m in model_names:
        ks = []
        if known_start_map and m in known_start_map:
            ks = [known_start_map[m]]
        results.append(fit_model(specs[m], shifted_time(t_aug), y_aug, objective=objective, seed=seed, maxiter=maxiter, known_starts=ks))
    return sorted(results, key=lambda r: (r.aicc, r.rmse))


def refit_design_score(design, top, model_names, known_start_map, t_obs, y_obs, t_min, objective, seed, refit_maxiter, noise_sd, rng, n_sim):
    correct = 0
    unique = 0
    gaps = []
    total = 0
    for truth in top:
        mu = predict_result(truth, design, t_min)
        if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
            continue
        for sim in range(n_sim):
            y_new = mu * np.exp(rng.normal(0.0, noise_sd, size=len(mu)))
            t_aug = np.concatenate([t_obs, design])
            y_aug = np.concatenate([y_obs, y_new])
            res = refit_models(model_names, t_aug, y_aug, objective, seed + sim, refit_maxiter, known_start_map)
            dd = delta_aicc(res)
            best = res[0].model
            if best == truth.model:
                correct += 1
            vals = sorted(dd.values())
            if len(vals) > 1:
                gap = vals[1] - vals[0]
                gaps.append(gap)
                if gap > 2.0:
                    unique += 1
            total += 1
    return correct, unique, gaps, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="CSV/TSV/XLSX: first column time, remaining columns replicate volumes")
    parser.add_argument("--objective", choices=["log", "raw", "relative"], default="log")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--initial-maxiter", type=int, default=20, help="Initial all-model fit iterations")
    parser.add_argument("--refit-maxiter", type=int, default=0, help="Only used in --mode refit")
    parser.add_argument("--n-sim", type=int, default=20, help="Simulated future datasets per truth/design")
    parser.add_argument("--top-delta", type=float, default=4.0, help="Models within this ΔAICc enter the design; if fewer than 2, use top 2")
    parser.add_argument("--n-future", type=int, default=3)
    parser.add_argument("--mode", choices=["fixed", "refit"], default="fixed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    table = read_table(args.input)
    t_obs, y_obs = flatten_replicate_table(table)
    t_min = float(np.min(t_obs))

    print("Initial all-model fit...")
    initial = fit_all_models(t_obs, y_obs, objective=args.objective, seed=args.seed, maxiter=args.initial_maxiter)
    d = delta_aicc(initial)
    top = [r for r in initial if d[r.model] <= args.top_delta and r.success]
    if len(top) < 2:
        top = [r for r in initial if r.success][:2]
    model_names = [r.model for r in top]
    print("Top models used for design:", ", ".join(model_names))
    print("Mode:", args.mode)
    if args.mode == "fixed":
        print("Fixed mode is simulation-based but does not refit after simulated future data. It is faster and approximate.")
    else:
        print("Refit mode refits models after simulated future data. It is slower and more rigorous.\n")

    specs_for_starts = make_model_specs()
    known_start_map = {}
    for r in top:
        spec = specs_for_starts[r.model]
        if all(pn in r.params for pn in spec.param_names):
            known_start_map[r.model] = [r.params[pn] for pn in spec.param_names]

    noise_sd = estimate_log_noise(initial[0])
    designs = candidate_designs(t_obs, n_future=args.n_future)

    rows = []
    for design in designs:
        if args.mode == "fixed":
            correct, unique, gaps, total = fixed_parameter_design_score(design, top, t_obs, y_obs, t_min, noise_sd, rng, args.n_sim)
        else:
            correct, unique, gaps, total = refit_design_score(design, top, model_names, known_start_map, t_obs, y_obs, t_min, args.objective, args.seed, args.refit_maxiter, noise_sd, rng, args.n_sim)
        if total == 0:
            continue
        rows.append({
            "times": design,
            "truth_best_rate": correct / total,
            "unique_rate": unique / total,
            "mean_gap": float(np.mean(gaps)) if gaps else np.nan,
            "total": total,
        })

    rows = sorted(rows, key=lambda x: (x["truth_best_rate"], x["unique_rate"], x["mean_gap"]), reverse=True)
    print("\nCandidate future sampling schedules:")
    print(f"{'rank':>4}  {'times':<28} {'truth-best rate':>15} {'unique rate':>12} {'mean ΔAICc gap':>15} {'sims':>6}")
    for i, row in enumerate(rows, start=1):
        times = ", ".join(f"{x:.3g}" for x in row["times"])
        print(f"{i:>4}  {times:<28} {row['truth_best_rate']:>15.2f} {row['unique_rate']:>12.2f} {row['mean_gap']:>15.3g} {row['total']:>6}")

    if rows:
        best = rows[0]
        times = ", ".join(f"{x:.3g}" for x in best["times"])
        print("\nRecommended schedule:", times)
    print("\nCaveat: fixed mode is approximate; refit mode is slower and closer to the intended rigorous design calculation.")


if __name__ == "__main__":
    main()
