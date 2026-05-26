"""Streamlit interface for the tumor growth model fitter.

Run from this folder with:
    py -m streamlit run streamlit_app.py
"""
from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
import math
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from tumor_growth_models import (
    fit_all_models,
    flatten_replicate_table,
    shifted_time,
    make_model_specs,
    make_support_summary,
    quick_sampling_suggestion,
    summarize_sampling_text,
    delta_aicc,
)
from run_sampling_design import (
    candidate_designs,
    fixed_parameter_design_score,
    refit_design_score,
    estimate_log_noise,
)


st.set_page_config(page_title="Tumor Growth Model Fitter", layout="wide")

MODEL_ORDER = [
    "Logistic",
    "Gompertz",
    "Hyperbolic-exponential",
    "Exponential-linear",
    "Three-stage",
]


def _clean_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(how="all")
    keep_cols = ~np.all(~np.isfinite(numeric.to_numpy(dtype=float)), axis=0)
    numeric = numeric.loc[:, keep_cols]
    return numeric


def parse_text_table(text: str) -> np.ndarray:
    if not text.strip():
        raise ValueError("No pasted data supplied.")
    df = pd.read_csv(StringIO(text), sep=None, engine="python")
    numeric = _clean_numeric_df(df)
    if numeric.shape[1] < 2 or numeric.dropna(how="all").shape[0] < 2:
        df = pd.read_csv(StringIO(text), sep=None, engine="python", header=None)
        numeric = _clean_numeric_df(df)
    arr = numeric.to_numpy(dtype=float)
    arr = arr[np.isfinite(arr[:, 0])]
    if arr.shape[1] < 2:
        raise ValueError("Input must have time in first column and at least one measurement column.")
    return arr


def parse_uploaded_file(uploaded) -> np.ndarray:
    name = uploaded.name.lower()
    data = uploaded.read()
    bio = BytesIO(data)
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(bio)
        numeric = _clean_numeric_df(df)
        if numeric.shape[1] < 2 or numeric.dropna(how="all").shape[0] < 2:
            bio = BytesIO(data)
            df = pd.read_excel(bio, header=None)
            numeric = _clean_numeric_df(df)
    else:
        text = data.decode("utf-8", errors="replace")
        return parse_text_table(text)
    arr = numeric.to_numpy(dtype=float)
    arr = arr[np.isfinite(arr[:, 0])]
    if arr.shape[1] < 2:
        raise ValueError("Input must have time in first column and at least one measurement column.")
    return arr


@st.cache_data
def load_example(filename: str) -> np.ndarray:
    path = Path(__file__).parent / "example_data" / filename
    return pd.read_csv(path).to_numpy(dtype=float)


def table_preview(table: np.ndarray) -> pd.DataFrame:
    cols = ["time"] + [f"rep{i}" for i in range(1, table.shape[1])]
    return pd.DataFrame(table, columns=cols)


def plot_fits(table: np.ndarray, results, objective: str, sampling=None):
    t_obs, y_obs = flatten_replicate_table(table)
    t_shift = shifted_time(t_obs)
    t_min = float(np.min(t_obs))
    t_max = float(np.max(t_obs))
    future_times = [] if not sampling else list(sampling.get("times", []))
    plot_max = max([t_max] + future_times) if future_times else t_max
    t_grid_orig = np.linspace(t_min, plot_max, 350)
    t_grid = t_grid_orig - t_min

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.scatter(t_obs, y_obs, s=34, alpha=0.72, label="observations", zorder=5)
    specs = make_model_specs()
    d = delta_aicc(results)
    for r in results:
        if not r.success or not r.params:
            continue
        spec = specs[r.model]
        params = [r.params[pn] for pn in spec.param_names]
        y_grid = spec.predict(t_grid, params)
        label = f"{r.model} (ΔAICc {d.get(r.model, np.inf):.2g}, RMSE {r.rmse:.3g})"
        ax.plot(t_grid_orig, y_grid, linewidth=2.1, label=label)

    if future_times:
        ymax = float(np.nanmax(y_obs))
        for stime in future_times:
            ax.axvline(stime, linestyle="--", linewidth=1.4, alpha=0.55)
            ax.text(stime, ymax, "sample\nhere", rotation=90, va="top", ha="right", fontsize=8, alpha=0.82)

    if objective == "log":
        ax.set_yscale("log")
    ax.set_xlabel("Time")
    ax.set_ylabel("Tumor volume")
    ax.set_title("Fitted curves; legend ordered best-to-worst by AICc")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    return fig


def plot_top_model_divergence(results, t_original, sampling=None, top_delta=4.0):
    t_orig = np.asarray(t_original, dtype=float)
    finite_t = t_orig[np.isfinite(t_orig)]
    if len(finite_t) < 2:
        return None
    t_min = float(np.min(finite_t)); t_max = float(np.max(finite_t))
    unique_t = np.unique(finite_t)
    dt = float(np.median(np.diff(unique_t))) if len(unique_t) > 1 else 1.0
    future = np.linspace(t_max, t_max + 5 * max(dt, 1e-6), 200)
    shifted_future = future - t_min
    d = delta_aicc(results)
    top = [r for r in results if r.success and d.get(r.model, np.inf) <= top_delta]
    if len(top) < 2:
        top = [r for r in results if r.success][:2]
    if len(top) < 2:
        return None
    specs = make_model_specs()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for r in top:
        spec = specs[r.model]
        params = [r.params[pn] for pn in spec.param_names]
        pred = spec.predict(shifted_future, params)
        if np.all(np.isfinite(pred)) and np.all(pred > 0):
            ax.plot(future, pred, linewidth=2.2, label=r.model)
    if sampling and sampling.get("times"):
        ymax = ax.get_ylim()[1]
        for stime in sampling["times"]:
            ax.axvline(stime, linestyle="--", alpha=0.55)
            ax.text(stime, ymax, "sample", rotation=90, va="top", ha="right", fontsize=8)
    ax.set_title("Future divergence among top competing models")
    ax.set_xlabel("Time")
    ax.set_ylabel("Predicted tumor volume")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def result_table(results):
    d = delta_aicc(results)
    rows = []
    for i, r in enumerate(results, 1):
        rows.append({
            "rank": i,
            "model": r.model,
            "AICc": r.aicc,
            "ΔAICc": d.get(r.model, np.inf),
            "BIC": r.bic,
            "RMSE": r.rmse,
            "n": r.n,
            "parameters": r.k_params,
        })
    return pd.DataFrame(rows)


def params_table(results):
    rows = []
    for r in results:
        for k, v in r.params.items():
            rows.append({"model": r.model, "parameter": k, "estimate": v})
    return pd.DataFrame(rows)


def run_advanced_design(table, results, objective, mode, n_sim, refit_maxiter, top_delta, n_future, seed):
    rng = np.random.default_rng(seed)
    t_obs, y_obs = flatten_replicate_table(table)
    t_min = float(np.min(t_obs))
    d = delta_aicc(results)
    top = [r for r in results if d.get(r.model, np.inf) <= top_delta and r.success]
    if len(top) < 2:
        top = [r for r in results if r.success][:2]
    model_names = [r.model for r in top]
    specs = make_model_specs()
    known_start_map = {}
    for r in top:
        spec = specs[r.model]
        if all(pn in r.params for pn in spec.param_names):
            known_start_map[r.model] = [r.params[pn] for pn in spec.param_names]
    noise_sd = estimate_log_noise(results[0])
    designs = candidate_designs(t_obs, n_future=n_future)
    rows = []
    for design in designs:
        if mode == "fixed":
            correct, unique, gaps, total = fixed_parameter_design_score(design, top, t_obs, y_obs, t_min, noise_sd, rng, n_sim)
        else:
            correct, unique, gaps, total = refit_design_score(
                design, top, model_names, known_start_map, t_obs, y_obs, t_min,
                objective, seed, refit_maxiter, noise_sd, rng, n_sim
            )
        if total:
            rows.append({
                "times": ", ".join(f"{x:.3g}" for x in design),
                "truth-best rate": correct / total,
                "unique rate": unique / total,
                "mean ΔAICc gap": float(np.mean(gaps)) if gaps else np.nan,
                "simulations": total,
            })
    rows = sorted(rows, key=lambda x: (x["truth-best rate"], x["unique rate"], x["mean ΔAICc gap"]), reverse=True)
    return pd.DataFrame(rows), model_names


def initialize_state():
    if "table" not in st.session_state:
        st.session_state.table = None
    if "results" not in st.session_state:
        st.session_state.results = None
    if "summary" not in st.session_state:
        st.session_state.summary = None
    if "sampling" not in st.session_state:
        st.session_state.sampling = None
    if "objective" not in st.session_state:
        st.session_state.objective = "log"


initialize_state()

st.title("Tumor Growth Model Fitter")
st.caption("Local Python interface. Fits all five manuscript/Table 1 candidate models by default and reports ambiguity, data limitations, and sampling suggestions.")

with st.expander("About this tool / methods", expanded=False):
    st.markdown(r"""
### Purpose
This tool implements the growth-curve comparison proposed in the Kareva & Karev manuscript: use the curve class that best describes observed population/tumor growth to generate hypotheses about the underlying population structure. The manuscript compared standard and nonstandard growth laws and linked them to possible biological interpretations, including monomorphic vs polymorphic populations, density- vs frequency-dependent growth, and dependence on external resources.

### Candidate models fit by default
All five manuscript/Table 1 candidate models are fit by default, with no pre-filtering:

1. **Logistic** — saturating growth; if interpreted as polymorphic, compatible with frequency-dependent growth under a shared external resource.
2. **Gompertz** — decelerating growth; often interpreted as more consistent with monomorphic/clonally converged growth or quiescence/proliferation switching.
3. **Hyperbolic–exponential** — polymorphic independent Malthusian clones with truncated-exponential growth-rate distribution; dormancy-like slow phase followed by rapid expansion.
4. **Exponential–linear** — polymorphic frequency-dependent F-model with uniformly shared external resource; phenomenologically close to Simeoni-style exponential-to-linear growth.
5. **Three-stage** — exponential-like → linear-like → saturation, using the same F-model/truncated-exponential structure with a bounded resource term.

### What the settings mean
- **Residual objective = log**: fits proportional/multiplicative error; usually a good default for tumor volume.
- **Residual objective = raw**: fits absolute volume error; large tumors dominate the fit.
- **Residual objective = relative**: fits fractional error; similar intent to log but computed differently.
- **Global optimizer iterations**: larger values search parameter space more thoroughly but take longer.
- **ΔAICc cutoff for sampling suggestions**: controls which top models are treated as relevant competitors when suggesting future sampling.

### How to interpret output
The result is **not** a definitive biological diagnosis. It is a model-support summary: best supported among tested models, comparable alternatives, data limitations, and conditional biological interpretations. If multiple models are in Tier 1, the data are not sufficient to assign a single mechanism.

### Sampling suggestions
The quick suggestion is heuristic: it projects the top competing models forward and marks future times where they separate most on log-volume scale. The slower option simulates future measurements and optionally refits models; it is closer to a model-discrimination design calculation.
""")

with st.sidebar:
    st.header("Run settings")
    objective = st.selectbox("Residual objective", ["log", "raw", "relative"], index=0,
                             help="Log is usually a good default for tumor-volume data with multiplicative error.")
    maxiter = st.slider("Global optimizer iterations", 0, 80, 20, 5,
                        help="Higher is slower. Start with 20 for real data; 0 is useful only for synthetic/debug tests.")
    seed = st.number_input("Random seed", value=1, min_value=0, step=1)
    sampling_delta = st.slider("Models included in quick sampling suggestion: ΔAICc cutoff", 2.0, 10.0, 4.0, 0.5)
    st.divider()
    st.markdown("**Advanced design**")
    adv_mode = st.radio("Advanced sampling mode", ["fixed", "refit"], index=0,
                        help="fixed is faster; refit is slower and closer to simulation/refit design.")
    adv_nsim = st.slider("Advanced simulations", 5, 100, 20, 5)
    adv_refit_iter = st.slider("Refit iterations for advanced/refit mode", 0, 20, 5, 1)

st.header("Step 1. Load tumor growth data")
load_tab, paste_tab, ex_tab = st.tabs(["Upload formatted data", "Paste formatted data", "Examples"])

with load_tab:
    st.markdown("Preferred format: first column = time; remaining columns = replicate tumor measurements.")
    uploaded = st.file_uploader("Upload CSV, TSV, TXT, XLSX, or XLS", type=["csv", "tsv", "txt", "xlsx", "xls"])
    if uploaded is not None:
        try:
            table = parse_uploaded_file(uploaded)
            st.session_state.table = table
            st.success(f"Loaded {table.shape[0]} time rows and {table.shape[1]-1} measurement columns.")
        except Exception as e:
            st.error(f"Could not parse file: {e}")

with paste_tab:
    default_text = "time\trep1\trep2\n0\t10\t12\n5\t30\t28\n10\t80\t95"
    text = st.text_area("Paste table", value=default_text, height=180)
    if st.button("Use pasted data"):
        try:
            table = parse_text_table(text)
            st.session_state.table = table
            st.success(f"Loaded {table.shape[0]} time rows and {table.shape[1]-1} measurement columns.")
        except Exception as e:
            st.error(f"Could not parse pasted data: {e}")

with ex_tab:
    examples = {
        "Synthetic logistic — clear recovery": "synthetic_logistic.csv",
        "Synthetic Gompertz — clear recovery": "synthetic_gompertz.csv",
        "Synthetic hyperbolic-exponential — clear recovery": "synthetic_hyperexp.csv",
        "Synthetic exponential-linear — clear recovery": "synthetic_exp_linear.csv",
        "Synthetic three-stage — clear recovery": "synthetic_three_stage.csv",
        "Ambiguous example — Gompertz vs Logistic": "ambiguous_gompertz_logistic.csv",
        "Ambiguous example — early Three-stage vs simpler deceleration": "ambiguous_three_stage_gompertz_early.csv",
    }
    choice = st.selectbox("Choose example", list(examples.keys()))
    if st.button("Load selected example"):
        st.session_state.table = load_example(examples[choice])
        st.success(f"Loaded {choice}.")

if st.session_state.table is not None:
    st.subheader("Data preview")
    st.dataframe(table_preview(st.session_state.table), use_container_width=True)
    t_obs, y_obs = flatten_replicate_table(st.session_state.table)
    c1, c2, c3 = st.columns(3)
    c1.metric("Distinct timepoints", len(np.unique(t_obs)))
    c2.metric("Total observations", len(y_obs))
    c3.metric("Replicate columns", st.session_state.table.shape[1]-1)

    if st.button("Run all five models", type="primary"):
        with st.spinner("Fitting all five models. Exponential-linear and Three-stage can take longer."):
            results = fit_all_models(t_obs, y_obs, objective=objective, seed=int(seed), maxiter=int(maxiter))
            summary = make_support_summary(results, shifted_time(t_obs), y_obs)
            sampling = quick_sampling_suggestion(results, t_obs, y_obs, top_delta=float(sampling_delta))
        st.session_state.results = results
        st.session_state.summary = summary
        st.session_state.sampling = sampling
        st.session_state.objective = objective
        st.success("Fitting complete.")

if st.session_state.results is not None:
    results = st.session_state.results
    summary = st.session_state.summary
    sampling = st.session_state.sampling
    table = st.session_state.table
    objective_used = st.session_state.objective

    st.header("Step 2. Model support")
    c1, c2, c3 = st.columns(3)
    c1.metric("Best supported", summary.best_model)
    c2.metric("RMSE-best", summary.rmse_best_model)
    c3.metric("Confidence", summary.confidence)

    st.info(summary.ambiguity_statement)
    if summary.rmse_disagrees_with_aicc:
        st.warning("AICc winner differs from RMSE winner; parsimony affects the conclusion.")

    st.subheader("Ranking table")
    st.dataframe(result_table(results), use_container_width=True, hide_index=True)

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("**Tier 1: comparable support**")
        if summary.tier1:
            for m, d in summary.tier1:
                st.write(f"- {m} (ΔAICc={d:.3g})")
        else:
            st.write("None")
    with t2:
        st.markdown("**Tier 2: weaker/plausible**")
        if summary.tier2:
            for m, d in summary.tier2:
                st.write(f"- {m} (ΔAICc={d:.3g})")
        else:
            st.write("None")
    with t3:
        st.markdown("**Tier 3: poorly supported**")
        if summary.tier3:
            for m, d in summary.tier3:
                st.write(f"- {m} (ΔAICc={d:.3g})")
        else:
            st.write("None")

    st.header("Step 3. Data limitations and interpretation")
    st.subheader("Data limitations / identifiability flags")
    if summary.data_limitations:
        for item in summary.data_limitations:
            st.warning(item)
    else:
        st.success("No data limitations flagged by the current heuristics.")

    st.subheader("Biological interpretation from manuscript/Table 1 classes")
    specs = make_model_specs()
    interpret_models = [m for m, _ in summary.tier1] or [results[0].model]
    for m in interpret_models:
        rr = next(r for r in results if r.model == m)
        with st.expander(f"{m} interpretation", expanded=True):
            st.write(specs[m].interpretation)
            if rr.warnings:
                st.markdown("**Model-specific warnings**")
                for w in rr.warnings:
                    st.write(f"- {w}")
    if len(interpret_models) > 1:
        st.caption("Because more than one model is in Tier 1, interpretation should be conditional rather than assigned to a single mechanism.")

    st.header("Step 4. Suggested sampling")
    st.caption("Sampling suggestions are not automatically a statement that more data are required. The guidance level distinguishes required/strongly useful follow-up from optional confirmation.")
    if sampling and sampling.get("times"):
        urgency = sampling.get("urgency", "")
        if urgency == "high":
            st.warning(sampling.get("urgency_text", "Additional sampling is recommended."))
        elif urgency in ("moderate", "low"):
            st.info(sampling.get("urgency_text", "Additional sampling may be useful."))
        else:
            st.success(sampling.get("urgency_text", "Additional sampling is optional confirmation."))
        for line in summarize_sampling_text(sampling):
            st.write(f"- {line}")
    else:
        st.write(sampling.get("reason", "No quick sampling suggestion available.") if sampling else "No sampling suggestion available.")

    with st.expander("Run slower sampling-design calculation", expanded=False):
        st.write("This is optional. Fixed mode is faster; refit mode simulates future measurements and refits models, so it can take several minutes. Use this when Tier 1 contains multiple models or when the quick heuristic gives a high/moderate guidance level.")
        if st.button("Run advanced sampling design"):
            with st.spinner("Running advanced sampling design..."):
                design_df, model_names = run_advanced_design(
                    table, results, objective_used, adv_mode, int(adv_nsim), int(adv_refit_iter),
                    float(sampling_delta), 3, int(seed)
                )
            st.write("Top models used for design: " + ", ".join(model_names))
            st.dataframe(design_df, use_container_width=True, hide_index=True)

    st.header("Step 5. Plots")
    fig = plot_fits(table, results, objective_used, sampling=sampling)
    st.pyplot(fig, clear_figure=True)
    divfig = plot_top_model_divergence(results, flatten_replicate_table(table)[0], sampling=sampling, top_delta=float(sampling_delta))
    if divfig is not None:
        st.pyplot(divfig, clear_figure=True)

    st.header("Step 6. Fitted parameters and equations")
    st.dataframe(params_table(results), use_container_width=True, hide_index=True)
    with st.expander("Model equations", expanded=False):
        st.markdown(r"""
**Logistic:**  \(N(t)=C/[1+(C/N_0-1)e^{-kt}]\)

**Gompertz:**  \(N(t)=N_0\exp[b(1-e^{-kt})]\)

**Hyperbolic-exponential:**  \(N(t)=N_0M_0(t)\), where  
\(M_0(q)=s(1-e^{B(q-s)})/[(1-e^{-Bs})(s-q)]\), with a removable limit at \(q=s\).

**Exponential-linear:**  \(dq/dt=k/N(t)\), \(N(t)=N_0M_0(q(t))\).

**Three-stage:**  \(dq/dt=k[1-(N/K)^r]/N(t)\), \(N(t)=N_0M_0(q(t))\).
""")

    st.download_button(
        "Download ranking CSV",
        result_table(results).to_csv(index=False).encode("utf-8"),
        file_name="model_ranking.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download parameter CSV",
        params_table(results).to_csv(index=False).encode("utf-8"),
        file_name="model_parameters.csv",
        mime="text/csv",
    )
else:
    st.info("Load data, then press 'Run all five models'.")
