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


st.set_page_config(
    page_title="Tumor Growth Model Fitter",
    layout="wide",
    initial_sidebar_state="collapsed",
)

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




def plot_observed_data(table: np.ndarray):
    """Simple observed-data plot for collapsed input preview."""
    t_obs, y_obs = flatten_replicate_table(table)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.scatter(t_obs, y_obs, s=34, alpha=0.72)
    df = pd.DataFrame({"time": t_obs, "volume": y_obs}).dropna()
    if not df.empty:
        med = df.groupby("time", as_index=False)["volume"].median().sort_values("time")
        ax.plot(med["time"], med["volume"], linewidth=2, label="median by time")
        ax.legend(fontsize=8)
    ax.set_xlabel("Time")
    ax.set_ylabel("Tumor volume")
    ax.set_title("Observed tumor volumes")
    fig.tight_layout()
    return fig


def _fmt_delta(x) -> str:
    try:
        if not np.isfinite(float(x)):
            return "NA"
        return f"{float(x):.3g}"
    except Exception:
        return "NA"


def make_rmse_diagnostic(summary) -> str:
    """Phrase RMSE as a diagnostic, not as a second winner."""
    best = getattr(summary, "best_model", None)
    rmse_best = getattr(summary, "rmse_best_model", None)
    if best and rmse_best and best == rmse_best:
        return f"<strong>RMSE diagnostic:</strong> RMSE agrees with the AICc-supported model ({best})."
    if best and rmse_best:
        return (
            f"<strong>RMSE diagnostic:</strong> {rmse_best} has the lowest RMSE, but {best} is the primary supported model "
            "after accounting for model complexity with AICc."
        )
    return "<strong>RMSE diagnostic:</strong> RMSE is shown below as a fit-error diagnostic, not as the primary model-support criterion."


def make_biological_interpretation_text(summary, results) -> tuple[str, str]:
    """Return interpretation and caveat text for the headline card."""
    specs = make_model_specs()
    best = getattr(summary, "best_model", None) or (results[0].model if results else "the top-ranked model")
    interpretation = specs[best].interpretation if best in specs else "Interpretation unavailable for this model."
    tier1 = getattr(summary, "tier1", []) or []
    data_limitations = getattr(summary, "data_limitations", []) or []
    if len(tier1) > 1:
        models = ", ".join(m for m, _ in tier1)
        caveat = (
            f"<strong>Caveat:</strong> Interpretation is conditional because more than one model has comparable AICc support "
            f"({models}). The data do not uniquely identify one biological mechanism."
        )
    elif data_limitations:
        caveat = "<strong>Caveat:</strong> The current heuristics flagged data limitations; see the caveats section below before treating this as mechanistic evidence."
    else:
        caveat = "<strong>Caveat:</strong> This is a model-support summary, not a definitive biological diagnosis."
    return interpretation, caveat


def card_markdown(title: str, body: str, tone: str = "neutral"):
    colors = {
        "neutral": ("#eef4ff", "#d6e4ff", "#17324d"),
        "success": ("#edf8f0", "#cfead6", "#14351f"),
        "warning": ("#fff7e6", "#f2d49b", "#4a3210"),
    }
    bg, border, text = colors.get(tone, colors["neutral"])
    html = f"""
<div style="background:{bg}; border:1px solid {border}; border-radius:12px; padding:18px 20px; margin:10px 0 18px 0; color:{text};">
  <div style="font-size:1.05rem; font-weight:700; margin-bottom:0.5rem;">{title}</div>
  <div style="font-size:0.98rem; line-height:1.45; white-space:pre-wrap;">{body}</div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def make_sampling_recommendation(summary, sampling) -> tuple[str, str, str]:
    """Return headline, reason, tone for fast-vs-slower sampling recommendation."""
    if summary is None:
        return "Sampling design recommendation unavailable", "Run the model fitting first.", "neutral"
    rmse_disagrees = bool(getattr(summary, "rmse_disagrees_with_aicc", False))
    tier1 = getattr(summary, "tier1", []) or []
    confidence = str(getattr(summary, "confidence", "")).lower()
    urgency = sampling.get("urgency", "") if sampling else ""
    ambiguous = len(tier1) > 1 or "low" in confidence or rmse_disagrees or urgency in ("high", "moderate")
    if ambiguous:
        reasons = []
        if len(tier1) > 1:
            reasons.append("multiple models have comparable AICc support")
        if "low" in confidence:
            reasons.append(f"confidence is {getattr(summary, 'confidence', 'low')}")
        if rmse_disagrees:
            reasons.append("RMSE and AICc identify different preferred models")
        if urgency in ("high", "moderate"):
            reasons.append("the quick sampling heuristic suggests additional discrimination would be useful")
        reason = "; ".join(reasons) if reasons else "model support is not clearly separated"
        return "<strong>Recommendation:</strong> Run the slower refit-based sampling design if sampling decisions matter.", f"<strong>Reason:</strong> {reason}.", "warning"
    return "<strong>Recommendation:</strong> Fast sampling design is sufficient for now.", "<strong>Reason:</strong> The primary model is well separated under the current AICc-based objective, so the quick fixed-curve design is adequate for an initial recommendation.", "success"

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
st.caption("Local Python interface for comparing tumor-growth models, interpreting model support, and suggesting follow-up sampling.")

with st.sidebar:
    st.header("Advanced run settings")
    objective = st.selectbox(
        "Residual objective",
        ["log", "raw", "relative"],
        index=0,
        help="Log is usually a good default for tumor-volume data with multiplicative error.",
    )
    maxiter = st.slider(
        "Global optimizer iterations",
        0,
        80,
        20,
        5,
        help="Higher is slower. Start with 20 for real data; 0 is useful only for synthetic/debug tests.",
    )
    seed = st.number_input("Random seed", value=1, min_value=0, step=1)
    sampling_delta = st.slider(
        "Models included in quick sampling suggestion: ΔAICc cutoff",
        2.0,
        10.0,
        4.0,
        0.5,
    )
    st.divider()
    st.markdown("**Advanced sampling design**")
    adv_mode = st.radio(
        "Advanced sampling mode",
        ["fixed", "refit"],
        index=0,
        help="Fixed is faster; refit is slower and closer to simulation/refit design.",
    )
    adv_nsim = st.slider("Advanced simulations", 5, 100, 20, 5)
    adv_refit_iter = st.slider("Refit iterations for advanced/refit mode", 0, 20, 5, 1)

nav_options = ["Data input", "Results", "All outputs", "Sampling recommendations", "Model details", "About"]
data_tab, results_tab, all_outputs_tab, sampling_tab, details_tab, about_tab = st.tabs(nav_options)

with data_tab:
    st.subheader("Load tumor growth data")
    input_mode = st.radio(
        "Choose input type",
        [
            "Upload formatted data",
            "Paste formatted data",
            "Examples",
            "Upload raw spreadsheet for vehicle/control tumor-volume extraction",
        ],
        horizontal=False,
    )

    if input_mode == "Upload formatted data":
        st.markdown("**Preferred format:** first column = time; remaining columns = replicate tumor-volume measurements.")
        uploaded = st.file_uploader(
            "Drag and drop a formatted CSV, TSV, TXT, XLSX, or XLS file here, or click to browse",
            type=["csv", "tsv", "txt", "xlsx", "xls"],
        )
        if uploaded is not None:
            try:
                table = parse_uploaded_file(uploaded)
                st.session_state.table = table
                st.success(f"Loaded {table.shape[0]} time rows and {table.shape[1]-1} replicate columns.")
            except Exception as e:
                st.error(f"Could not parse file: {e}")

    elif input_mode == "Paste formatted data":
        default_text = "time\trep1\trep2\n0\t10\t12\n5\t30\t28\n10\t80\t95"
        text = st.text_area("Paste table", value=default_text, height=180)
        if st.button("Use pasted data"):
            try:
                table = parse_text_table(text)
                st.session_state.table = table
                st.success(f"Loaded {table.shape[0]} time rows and {table.shape[1]-1} replicate columns.")
            except Exception as e:
                st.error(f"Could not parse pasted data: {e}")

    elif input_mode == "Examples":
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

    else:
        card_markdown(
            "Raw-spreadsheet preformatter planned for Phase 2",
            "This path will extract vehicle/control tumor-volume datasets from heterogeneous Excel/CSV files, then let the user review automatic extraction or manually map sheets, groups, time columns, replicate IDs, and model/cell-line labels. For this Phase 1 UI update, use an already formatted table.",
            tone="neutral",
        )
        st.file_uploader(
            "Drag and drop a raw Excel or CSV file here, or click to browse",
            type=["csv", "xlsx", "xls"],
            disabled=True,
            help="Enabled in the next implementation phase.",
        )

    if st.session_state.table is not None:
        table = st.session_state.table
        t_obs, y_obs = flatten_replicate_table(table)
        c1, c2, c3 = st.columns(3)
        c1.metric("Distinct timepoints", len(np.unique(t_obs)))
        c2.metric("Total observations", len(y_obs))
        c3.metric("Replicate columns", table.shape[1] - 1)

        with st.expander("Preview formatted data and observed tumor-volume plot", expanded=False):
            st.dataframe(table_preview(table), use_container_width=True)
            st.pyplot(plot_observed_data(table), clear_figure=True)

        if st.button("Run all five models", type="primary"):
            with st.spinner("Fitting all five models. Exponential-linear and Three-stage can take longer."):
                results = fit_all_models(t_obs, y_obs, objective=objective, seed=int(seed), maxiter=int(maxiter))
                summary = make_support_summary(results, shifted_time(t_obs), y_obs)
                sampling = quick_sampling_suggestion(results, t_obs, y_obs, top_delta=float(sampling_delta))
            st.session_state.results = results
            st.session_state.summary = summary
            st.session_state.sampling = sampling
            st.session_state.objective = objective
            st.success("Fit complete. Open the Results tab or All outputs tab to review the output.")

with results_tab:
    if st.session_state.results is None:
        st.info("Load data in the Data input tab, then run all five models.")
    else:
        results = st.session_state.results
        summary = st.session_state.summary
        sampling = st.session_state.sampling
        table = st.session_state.table
        objective_used = st.session_state.objective

        interpretation, caveat = make_biological_interpretation_text(summary, results)
        rmse_text = make_rmse_diagnostic(summary)
        card_body = (
            f"<strong>Primary supported model:</strong> {summary.best_model}\n"
            f"<strong>Confidence:</strong> {summary.confidence}\n"
            f"{rmse_text}\n\n"
            f"<strong>Biological interpretation:</strong>\n{interpretation}\n\n"
            f"{caveat}"
        )
        card_markdown("Biological interpretation summary", card_body, tone="neutral")

        st.subheader("Main fit plot")
        fig = plot_fits(table, results, objective_used, sampling=sampling)
        st.pyplot(fig, clear_figure=True)

        st.subheader("Model ranking table")
        st.markdown("**Primary ranking:** AICc/model support. **RMSE:** fit-error diagnostic, not the main model-selection criterion.")
        st.dataframe(result_table(results), use_container_width=True, hide_index=True)

        if getattr(summary, "rmse_disagrees_with_aicc", False):
            card_markdown(
                "AICc/RMSE disagreement",
                "<strong>Key point:</strong> The model with the lowest RMSE is not the AICc-supported model. <strong>Interpretation rule:</strong> Treat RMSE as a diagnostic; AICc remains the primary model-support criterion because it penalizes additional model complexity.",
                tone="warning",
            )

        st.subheader("Caveats")
        st.info(summary.ambiguity_statement)
        if summary.data_limitations:
            for item in summary.data_limitations:
                st.warning(item)
        else:
            st.success("No data limitations flagged by the current heuristics.")

with all_outputs_tab:
    if st.session_state.results is None:
        st.info("Load data in the Data input tab, then run all five models.")
    else:
        results = st.session_state.results
        summary = st.session_state.summary
        sampling = st.session_state.sampling
        table = st.session_state.table
        objective_used = st.session_state.objective

        interpretation, caveat = make_biological_interpretation_text(summary, results)
        rmse_text = make_rmse_diagnostic(summary)
        headline, reason, tone = make_sampling_recommendation(summary, sampling)

        card_body = (
            f"<strong>Primary supported model:</strong> {summary.best_model}\n"
            f"<strong>Confidence:</strong> {summary.confidence}\n"
            f"{rmse_text}\n\n"
            f"<strong>Biological interpretation:</strong>\n{interpretation}\n\n"
            f"{caveat}"
        )
        card_markdown("Biological interpretation summary", card_body, tone="neutral")

        st.subheader("Main fit plot")
        st.pyplot(plot_fits(table, results, objective_used, sampling=sampling), clear_figure=True)

        st.subheader("Model ranking table")
        st.markdown("**Primary ranking:** AICc/model support. **RMSE:** fit-error diagnostic, not the main model-selection criterion.")
        st.dataframe(result_table(results), use_container_width=True, hide_index=True)

        card_markdown("Sampling design recommendation", f"{headline}\n\n{reason}", tone=tone)
        if sampling and sampling.get("times"):
            st.markdown("**Suggested follow-up sampling:**")
            for line in summarize_sampling_text(sampling):
                st.write(f"- {line}")
        else:
            st.markdown(f"**Sampling note:** {sampling.get('reason', 'No quick sampling suggestion available.') if sampling else 'No sampling suggestion available.'}")

        st.subheader("Caveats and data limitations")
        st.info(summary.ambiguity_statement)
        if summary.data_limitations:
            for item in summary.data_limitations:
                st.warning(item)
        else:
            st.success("No data limitations flagged by the current heuristics.")

        st.subheader("Fitted parameters")
        st.dataframe(params_table(results), use_container_width=True, hide_index=True)

        with st.expander("Observed input data and plot", expanded=False):
            st.dataframe(table_preview(table), use_container_width=True)
            st.pyplot(plot_observed_data(table), clear_figure=True)

with sampling_tab:
    if st.session_state.results is None:
        st.info("Run model fitting first; sampling recommendations depend on the fitted model-support summary.")
    else:
        results = st.session_state.results
        summary = st.session_state.summary
        sampling = st.session_state.sampling
        table = st.session_state.table
        objective_used = st.session_state.objective

        headline, reason, tone = make_sampling_recommendation(summary, sampling)
        card_markdown("Sampling design recommendation", f"{headline}\n\n{reason}", tone=tone)

        st.subheader("Quick sampling suggestion")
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
            st.markdown("**Use this when needed:** fixed mode is faster; refit mode simulates future measurements and refits models, so it can take several minutes. **Run refit mode** when model support is ambiguous or when sampling decisions matter experimentally.")
            if st.button("Run advanced sampling design"):
                with st.spinner("Running advanced sampling design..."):
                    design_df, model_names = run_advanced_design(
                        table,
                        results,
                        objective_used,
                        adv_mode,
                        int(adv_nsim),
                        int(adv_refit_iter),
                        float(sampling_delta),
                        3,
                        int(seed),
                    )
                st.write("Top models used for design: " + ", ".join(model_names))
                st.dataframe(design_df, use_container_width=True, hide_index=True)

        st.subheader("Future divergence among top competing models")
        divfig = plot_top_model_divergence(
            results,
            flatten_replicate_table(table)[0],
            sampling=sampling,
            top_delta=float(sampling_delta),
        )
        if divfig is not None:
            st.pyplot(divfig, clear_figure=True)
        else:
            st.caption("No divergence plot available for the current fitted result.")

with details_tab:
    if st.session_state.results is None:
        st.info("Run model fitting first to view parameter estimates and technical details.")
    else:
        results = st.session_state.results
        summary = st.session_state.summary

        st.subheader("Fitted parameters")
        st.dataframe(params_table(results), use_container_width=True, hide_index=True)

        st.subheader("Support tiers")
        t1, t2, t3 = st.columns(3)
        with t1:
            card_body = "\n".join([f"- {m} (ΔAICc={_fmt_delta(d)})" for m, d in summary.tier1]) or "None"
            card_markdown("Tier 1: comparable support", card_body, tone="success")
        with t2:
            card_body = "\n".join([f"- {m} (ΔAICc={_fmt_delta(d)})" for m, d in summary.tier2]) or "None"
            card_markdown("Tier 2: weaker/plausible", card_body, tone="neutral")
        with t3:
            card_body = "\n".join([f"- {m} (ΔAICc={_fmt_delta(d)})" for m, d in summary.tier3]) or "None"
            card_markdown("Tier 3: poorly supported", card_body, tone="warning")

        st.subheader("Model-specific interpretation and warnings")
        specs = make_model_specs()
        interpret_models = [m for m, _ in summary.tier1] or [results[0].model]
        for m in interpret_models:
            rr = next(r for r in results if r.model == m)
            with st.expander(f"{m} interpretation", expanded=False):
                st.write(specs[m].interpretation)
                if rr.warnings:
                    st.markdown("**Model-specific warnings**")
                    for w in rr.warnings:
                        st.write(f"- {w}")

        with st.expander("Model equations", expanded=False):
            st.markdown(r'''
**Logistic:**  \(N(t)=C/[1+(C/N_0-1)e^{-kt}]\)

**Gompertz:**  \(N(t)=N_0\exp[b(1-e^{-kt})]\)

**Hyperbolic-exponential:**  \(N(t)=N_0M_0(t)\), where  
\(M_0(q)=s(1-e^{B(q-s)})/[(1-e^{-Bs})(s-q)]\), with a removable limit at \(q=s\).

**Exponential-linear:**  \(dq/dt=k/N(t)\), \(N(t)=N_0M_0(q(t))\).

**Three-stage:**  \(dq/dt=k[1-(N/K)^r]/N(t)\), \(N(t)=N_0M_0(q(t))\).
''')

        st.subheader("Downloads")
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

with about_tab:
    st.subheader("About this tool")
    st.markdown(r'''
This tool implements a local Streamlit interface for fitting and comparing five candidate tumor-growth models. The intended use is exploratory model support: which curve class is best supported by the observed control/vehicle tumor-volume data, which alternatives remain plausible, and what additional sampling could help distinguish competing growth patterns.

### Candidate models fit by default

1. **Logistic** — saturating growth; if interpreted as polymorphic, compatible with frequency-dependent growth under a shared external resource.
2. **Gompertz** — decelerating growth; often interpreted as more consistent with monomorphic/clonally converged growth or quiescence/proliferation switching.
3. **Hyperbolic-exponential** — polymorphic independent Malthusian clones with truncated-exponential growth-rate distribution; dormancy-like slow phase followed by rapid expansion.
4. **Exponential-linear** — polymorphic frequency-dependent F-model with uniformly shared external resource; phenomenologically close to Simeoni-style exponential-to-linear growth.
5. **Three-stage** — exponential-like → linear-like → saturation, using the same F-model/truncated-exponential structure with a bounded resource term.

### How to interpret output

AICc/model support is the primary ranking criterion. RMSE is shown as a fit-error diagnostic. A model with lower RMSE may still be less supported if the improvement is not enough to justify the additional complexity.

The result is not a definitive biological diagnosis. It is a model-support summary: primary supported model, confidence, comparable alternatives, data limitations, and conditional biological interpretation. If multiple models are in Tier 1, the data are not sufficient to assign a single mechanism.

### Sampling suggestions

The fast suggestion is heuristic: it projects top competing models forward and identifies future times where they separate most on log-volume scale. The slower sampling-design option simulates future measurements and can refit models; it is more appropriate when model support is ambiguous or sampling decisions matter experimentally.

### Reference

**Full reference:** Kareva, I., & Karev, G. (2018). *From Experiment to Theory: What Can We Learn from Growth Curves?* Bulletin of Mathematical Biology, 80, 151–174.

**Paper link:** https://doi.org/10.1007/s11538-017-0347-5
''')
