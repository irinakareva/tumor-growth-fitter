"""Run tumor growth model fitting from a CSV/TSV/XLSX file.

Input format: first column is time; remaining columns are replicate tumor volumes.
A header row is allowed.

Default behavior fits all five manuscript/Table 1 models and reports:
  - AICc ranking
  - support tiers
  - ambiguity/data limitation statements
  - quick next-sampling suggestion based on top-model divergence
  - fitted-equation plot with legend ordered best-to-worst
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tumor_growth_models import (
    fit_all_models,
    flatten_replicate_table,
    shifted_time,
    make_model_specs,
    fit_model,
    make_support_summary,
    quick_sampling_suggestion,
    summarize_sampling_text,
    delta_aicc,
)


def read_table(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python")
    numeric = df.apply(pd.to_numeric, errors="coerce")
    # If first row was mistakenly read as header and we have too few numeric rows, retry header=None.
    if numeric.shape[1] < 2 or numeric.dropna(how="all").shape[0] < 2:
        if path.suffix.lower() in [".xlsx", ".xls"]:
            df = pd.read_excel(path, header=None)
        else:
            df = pd.read_csv(path, sep=None, engine="python", header=None)
        numeric = df.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(how="all")
    arr = numeric.to_numpy(dtype=float)
    keep_cols = ~np.all(~np.isfinite(arr), axis=0)
    arr = arr[:, keep_cols]
    arr = arr[np.isfinite(arr[:, 0])]
    if arr.shape[1] < 2:
        raise ValueError("Could not parse file as time + one or more measurement columns.")
    return arr


def plot_results(table: np.ndarray, results, out_png: str | Path, objective: str, sampling=None):
    t_obs, y_obs = flatten_replicate_table(table)
    t_shift = shifted_time(t_obs)
    t_min = float(np.min(t_obs))
    t_max = float(np.max(t_obs))

    # Extend the grid to include sampling suggestions if present.
    future_times = [] if not sampling else list(sampling.get("times", []))
    plot_max = max([t_max] + future_times) if future_times else t_max
    t_grid_orig = np.linspace(t_min, plot_max, 300)
    t_grid = t_grid_orig - t_min

    plt.figure(figsize=(10.5, 6.3))
    plt.scatter(t_obs, y_obs, s=35, alpha=0.75, label="observations", zorder=5)
    specs = make_model_specs()
    d = delta_aicc(results)
    for r in results:  # already best-to-worst by AICc
        if not r.success:
            continue
        spec = specs[r.model]
        params = [r.params[pn] for pn in spec.param_names]
        y_grid = spec.predict(t_grid, params)
        label = f"{r.model} (ΔAICc {d.get(r.model, np.inf):.2g}, RMSE {r.rmse:.3g})"
        plt.plot(t_grid_orig, y_grid, linewidth=2, label=label)

    if future_times:
        ymax = float(np.nanmax(y_obs))
        for st in future_times:
            plt.axvline(st, linestyle="--", linewidth=1.3, alpha=0.55)
            plt.text(st, ymax, "sample\nhere", rotation=90, va="top", ha="right", fontsize=8, alpha=0.8)

    plt.yscale("log" if objective == "log" else "linear")
    plt.xlabel("Time")
    plt.ylabel("Tumor volume")
    plt.title("Tumor growth model fits (legend ordered best-to-worst by AICc)")
    plt.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def print_tier(title: str, items):
    print(title)
    if not items:
        print("  None")
    else:
        for model, delta in items:
            print(f"  - {model} (ΔAICc={delta:.3g})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="CSV/TSV/XLSX: first column time, remaining columns replicate volumes")
    parser.add_argument("--objective", choices=["log", "raw", "relative"], default="log")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--maxiter", type=int, default=20, help="Differential evolution iterations per model; use 0 for synthetic/local-start debugging")
    parser.add_argument("--out", default="fit_results.png")
    parser.add_argument("--models", nargs="+", default=None, help="Optional subset for debugging only, e.g. Logistic Gompertz Three-stage")
    parser.add_argument("--no-sampling", action="store_true", help="Do not compute quick sampling suggestion")
    parser.add_argument("--sampling-delta", type=float, default=4.0, help="Use models within this ΔAICc for quick sampling suggestion")
    args = parser.parse_args()

    table = read_table(args.input)
    t_obs, y_obs = flatten_replicate_table(table)

    if args.models:
        print("Fitting user-selected model subset. For scientific comparison, omit --models to fit all five candidate models.")
        specs = make_model_specs()
        results = []
        for model_name in args.models:
            if model_name not in specs:
                raise ValueError(f"Unknown model {model_name}. Available: {list(specs)}")
            print(f"Fitting {model_name}...")
            results.append(fit_model(specs[model_name], shifted_time(t_obs), y_obs, objective=args.objective, seed=args.seed, maxiter=args.maxiter))
        results = sorted(results, key=lambda r: (r.aicc, r.rmse))
    else:
        print("Fitting all five candidate models: Logistic, Gompertz, Hyperbolic-exponential, Exponential-linear, Three-stage.")
        print("This is the unbiased default comparison. It may take time for Exponential-linear and Three-stage.")
        results = fit_all_models(t_obs, y_obs, objective=args.objective, seed=args.seed, maxiter=args.maxiter)

    print("\nModel ranking: lower AICc is better. RMSE is on the selected residual scale.")
    print(f"Objective: {args.objective}\n")
    print(f"{'rank':>4}  {'model':<24} {'AICc':>12} {'ΔAICc':>10} {'BIC':>12} {'RMSE':>12} {'n':>4} {'p':>3}")
    d = delta_aicc(results)
    for i, r in enumerate(results, start=1):
        print(f"{i:>4}  {r.model:<24} {r.aicc:>12.4g} {d.get(r.model, np.inf):>10.4g} {r.bic:>12.4g} {r.rmse:>12.4g} {r.n:>4} {r.k_params:>3}")

    summary = make_support_summary(results, shifted_time(t_obs), y_obs)
    print("\n=== Model support summary ===")
    print("Best supported among tested models:", summary.best_model)
    print("RMSE-best model:", summary.rmse_best_model)
    print("Confidence level:", summary.confidence)
    print("Ambiguity statement:", summary.ambiguity_statement)
    print_tier("\nTier 1: comparable support (ΔAICc ≤ 2)", summary.tier1)
    print_tier("\nTier 2: weaker/plausible support (2 < ΔAICc ≤ 7)", summary.tier2)
    print_tier("\nTier 3: poorly supported relative to best (ΔAICc > 7)", summary.tier3)

    print("\n=== Data limitations / identifiability flags ===")
    if summary.data_limitations:
        for item in summary.data_limitations:
            print("  -", item)
    else:
        print("  None flagged by current heuristics.")

    # Print interpretation for Tier 1 models and optionally Tier 2 if close.
    print("\n=== Biological interpretation from manuscript/Table 1 model classes ===")
    specs = make_model_specs()
    interpret_models = [m for m, _ in summary.tier1]
    if not interpret_models and results:
        interpret_models = [results[0].model]
    for m in interpret_models:
        r = next((rr for rr in results if rr.model == m), None)
        print(f"\n{m}:")
        print("  ", specs[m].interpretation)
        if r and r.warnings:
            print("  Model-specific warnings:")
            for w in r.warnings:
                print("    -", w)

    sampling = None
    if not args.no_sampling:
        sampling = quick_sampling_suggestion(results, t_obs, y_obs, top_delta=args.sampling_delta)
        print("\n=== Quick next-sampling suggestion ===")
        for line in summarize_sampling_text(sampling):
            print("  -", line)
        print("  - Advanced option: run simulation/refit design with run_sampling_design.py for a slower model-discrimination estimate.")

    best = results[0]
    print("\n=== Best-model fitted parameters ===")
    print(best.model)
    for k, v in best.params.items():
        print(f"  {k} = {v:.6g}")

    plot_results(table, results, args.out, args.objective, sampling=sampling)
    print(f"\nSaved plot: {args.out}")


if __name__ == "__main__":
    main()
