"""Local Streamlit interface for exploring the dataset and running the FinQ experiment."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError

from finq.cli import run_pipeline
from finq.data import (
    DATA_FILENAMES,
    assign_temporal_splits,
    read_elliptic_files,
    resolve_dataset_files,
)
from finq.experiment import SHAP_SAMPLE_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
CLASS_ORDER = ("illicit", "licit", "unknown")
FILE_GUIDES = {
    DATA_FILENAMES[0]: (
        "Transaction features",
        "Headerless CSV: transaction ID, time step, then the numeric features.",
    ),
    DATA_FILENAMES[1]: (
        "Payment edges",
        "Columns txId1 and txId2 — which transaction funded which.",
    ),
    DATA_FILENAMES[2]: (
        "Labels",
        "Columns txId and class (illicit, licit or unknown).",
    ),
}
RESULT_FILES = (
    "model_metrics.csv",
    "shap_importance.csv",
    "shap_summary.png",
    "results.md",
    "temporal_assignments.csv",
    "graph_features.csv",
    "model_features.csv",
)

STYLES = """
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1200px; }
.finq-hero {
  background:
    radial-gradient(circle at 10% 15%, rgba(99, 102, 241, .55), transparent 55%),
    linear-gradient(120deg, #0b1224 0%, #17224a 55%, #312e81 100%);
  border-radius: 22px;
  padding: 2rem 2.2rem 1.8rem;
  color: #f8fafc;
  margin-bottom: 1.5rem;
  box-shadow: 0 24px 48px -32px rgba(15, 23, 42, .85);
}
.finq-hero__eyebrow {
  letter-spacing: .18em; text-transform: uppercase;
  font-size: .72rem; font-weight: 700; color: #a5b4fc;
}
.finq-hero h1 { font-size: 2rem; line-height: 1.2; margin: .4rem 0 .55rem; color: #ffffff; }
.finq-hero p { color: #cbd5f5; max-width: 64ch; margin: 0 0 1rem; font-size: .98rem; }
.finq-pills { display: flex; flex-wrap: wrap; gap: .45rem; }
.finq-pills span {
  background: rgba(148, 163, 255, .16);
  border: 1px solid rgba(165, 180, 252, .35);
  color: #e0e7ff; font-size: .75rem; font-weight: 600;
  padding: .22rem .68rem; border-radius: 999px;
}
[data-testid="stMetric"] {
  background: #ffffff;
  border: 1px solid #e6e8f2;
  border-radius: 16px;
  padding: .85rem 1rem;
  box-shadow: 0 1px 2px rgba(16, 24, 40, .05);
}
[data-testid="stMetricLabel"] p { font-size: .8rem; color: #5b6478; font-weight: 600; }
[data-testid="stMetricValue"] { font-size: 1.5rem; color: #101528; }
[data-testid="stSidebar"] { background: #f6f7fc; border-right: 1px solid #e6e8f2; }
[data-testid="stSidebar"] h3 {
  font-size: .8rem; letter-spacing: .09em; text-transform: uppercase; color: #5b6478;
}
[data-testid="stFileUploaderDropzone"] { background: #fbfbff; }
footer { visibility: hidden; }
</style>
"""

st.set_page_config(
    page_title="FinQ | Transaction Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _env_setting(name: str, default: str = "") -> str:
    """Read a setting from the environment, then from .env in the project root."""
    if os.environ.get(name):
        return os.environ[name]
    if ENV_FILE.is_file():
        for raw_line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.strip() == name:
                return value.strip().strip("'\"")
    return default


def _as_path(text: str, fallback: Path) -> Path:
    """Turn a typed folder into a path, resolving relative entries in the project."""
    raw = text.strip() or str(fallback)
    path = Path(os.path.expandvars(raw)).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def _flash(message: str) -> None:
    st.session_state.setdefault("flash", []).append(message)


def _show_flash() -> None:
    for message in st.session_state.pop("flash", []):
        st.success(message)


def _apply_upload(upload: Any, name: str, data_dir: Path) -> bool:
    """Save an uploaded CSV under its canonical name; True when it changed."""
    payload = upload.getvalue()
    signature = (Path(getattr(upload, "name", "")).name, len(payload))
    if st.session_state.get(f"applied::{name}") == signature:
        return False
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / name).write_bytes(payload)
    except OSError as error:
        st.error(f"Could not save {name} into `{data_dir}`: {error}")
        return False
    st.session_state[f"applied::{name}"] = signature
    _flash(f"Saved {signature[0]} as {name}.")
    return True


@st.cache_data(show_spinner=False, max_entries=3)
def _analyse_dataset(paths: tuple[str, str, str]) -> dict[str, Any]:
    """Summarise a dataset: counts, class balance, activity timeline, and split."""
    features, edges = read_elliptic_files(*(Path(path) for path in paths))
    counts = features["label"].value_counts()
    illicit = int(counts.get("illicit", 0))
    licit = int(counts.get("licit", 0))
    unknown = int(counts.get("unknown", 0))
    class_frame = pd.DataFrame(
        {
            "Class": [name.title() for name in CLASS_ORDER],
            "Transactions": [illicit, licit, unknown],
        }
    )

    labelled = features.loc[features["label"].isin(["illicit", "licit"])]
    if labelled.empty:
        timeline = pd.DataFrame({"Time step": [], "Illicit": [], "Licit": []})
    else:
        timeline = (
            labelled.assign(
                Illicit=labelled["label"].eq("illicit").astype(int),
                Licit=labelled["label"].eq("licit").astype(int),
            )
            .groupby("time_step", as_index=False)[["Illicit", "Licit"]]
            .sum()
            .rename(columns={"time_step": "Time step"})
        )

    steps = features["time_step"]
    activity = pd.concat([edges["source"], edges["target"]]).value_counts().head(10)
    analysis: dict[str, Any] = {
        "transactions": len(features),
        "transfers": len(edges),
        "time_steps": int(steps.nunique()),
        "first_step": int(steps.min()),
        "last_step": int(steps.max()),
        "illicit": illicit,
        "licit": licit,
        "unknown": unknown,
        "class_frame": class_frame,
        "timeline": timeline,
        "split_frame": None,
        "split_note": None,
        "busiest": pd.DataFrame(
            {"Transaction": activity.index, "Transfers": activity.to_numpy()}
        ),
    }

    try:
        assigned = assign_temporal_splits(features)
    except ValueError as error:
        analysis["split_note"] = str(error)
        return analysis
    rows: list[dict[str, Any]] = []
    for split_name in ("train", "validation", "test"):
        part = assigned.loc[assigned["split"] == split_name]
        if part.empty:
            continue
        rows.append(
            {
                "Split": split_name.title(),
                "Transactions": len(part),
                "Time steps": int(part["time_step"].nunique()),
                "First step": int(part["time_step"].min()),
                "Last step": int(part["time_step"].max()),
            }
        )
    analysis["split_frame"] = pd.DataFrame(rows)
    return analysis


def _metric_value(
    metrics: pd.DataFrame, model: str, feature_set: str, column: str
) -> float | None:
    """Read one metric for a model/feature-set pair, or None when it is absent."""
    rows = metrics.loc[
        (metrics["model"] == model) & (metrics["feature_set"] == feature_set), column
    ]
    if rows.empty or pd.isna(rows.iloc[0]):
        return None
    return float(rows.iloc[0])


def _show_metric_cards(metrics: pd.DataFrame) -> None:
    """Show baseline versus graph-augmented PR-AUC and F1 as metric cards."""
    if not {"model", "feature_set", "pr_auc_illicit", "f1_illicit"}.issubset(metrics.columns):
        st.info("model_metrics.csv does not contain the expected metric columns.")
        return
    for model in metrics["model"].drop_duplicates():
        baseline_auc = _metric_value(metrics, model, "original", "pr_auc_illicit")
        graph_auc = _metric_value(metrics, model, "graph_augmented", "pr_auc_illicit")
        baseline_f1 = _metric_value(metrics, model, "original", "f1_illicit")
        graph_f1 = _metric_value(metrics, model, "graph_augmented", "f1_illicit")
        delta_auc = (
            None if baseline_auc is None or graph_auc is None else graph_auc - baseline_auc
        )
        delta_f1 = None if baseline_f1 is None or graph_f1 is None else graph_f1 - baseline_f1
        st.markdown(f"**{str(model).replace('_', ' ').title()}**")
        cards = (
            ("PR-AUC · baseline", baseline_auc, None),
            ("PR-AUC · graph-augmented", graph_auc, delta_auc),
            ("F1 · baseline", baseline_f1, None),
            ("F1 · graph-augmented", graph_f1, delta_f1),
        )
        for column, (label, value, delta) in zip(st.columns(len(cards)), cards):
            if value is None:
                column.metric(label, "n/a")
            else:
                column.metric(
                    label,
                    f"{value:.4f}",
                    delta=None if delta is None else f"{delta:+.4f}",
                )


def _show_model_chart(metrics: pd.DataFrame) -> None:
    """Compare the models and feature sets with grouped bars."""
    if not {"model", "feature_set", "pr_auc_illicit", "f1_illicit"}.issubset(metrics.columns):
        return
    frame = metrics.assign(
        Model=(
            metrics["model"].astype(str).str.replace("_", " ", regex=False).str.title()
            + " · "
            + metrics["feature_set"].astype(str).str.replace("_", " ", regex=False)
        )
    )[["Model", "pr_auc_illicit", "f1_illicit"]].melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score",
    )
    frame["Metric"] = frame["Metric"].map(
        {"pr_auc_illicit": "PR-AUC", "f1_illicit": "F1"}
    )
    try:
        st.bar_chart(frame, x="Model", y="Score", color="Metric", height=320)
    except TypeError:  # older Streamlit builds without the color argument
        st.bar_chart(frame.pivot(index="Model", columns="Metric", values="Score"))


def _show_results(output_dir: Path) -> None:
    metrics_path = output_dir / "model_metrics.csv"
    shap_path = output_dir / "shap_summary.png"
    report_path = output_dir / "results.md"
    if not any(path.is_file() for path in (metrics_path, shap_path, report_path)):
        st.info(
            "No finished run yet. Give the page a dataset in the **Dataset** tab, then "
            "run the experiment — the metrics, report, and SHAP plot land here."
        )
        return

    if metrics_path.is_file():
        metrics = pd.read_csv(metrics_path)
        st.markdown("#### Future test results")
        _show_metric_cards(metrics)
        st.markdown("###### Model comparison")
        _show_model_chart(metrics)
        formatters = {
            column: spec
            for column, spec in (
                ("pr_auc_illicit", "{:.4f}"),
                ("f1_illicit", "{:.4f}"),
                ("threshold_from_validation", "{:.2f}"),
            )
            if column in metrics.columns
        }
        st.dataframe(metrics.style.format(formatters), hide_index=True)
        st.download_button(
            "Download metrics CSV",
            data=metrics.to_csv(index=False).encode("utf-8"),
            file_name="model_metrics.csv",
            mime="text/csv",
        )

    if report_path.is_file():
        with st.expander("Experiment report", expanded=True):
            st.markdown(report_path.read_text(encoding="utf-8"))

    if shap_path.is_file():
        st.markdown("#### SHAP feature importance")
        st.image(str(shap_path))

    with st.expander("Download generated files"):
        columns = st.columns(2)
        for index, filename in enumerate(RESULT_FILES):
            path = output_dir / filename
            if path.is_file():
                columns[index % 2].download_button(
                    f"Download {filename}",
                    data=path.read_bytes(),
                    file_name=filename,
                    key=f"download-{filename}",
                )


def _render_dataset_card(name: str, found: Path | None, data_dir: Path) -> bool:
    """Show one required file with its status and an upload slot."""
    label, description = FILE_GUIDES[name]
    changed = False
    with st.container(border=True):
        st.markdown(f"**{label}**")
        st.caption(description)
        if found is None:
            st.markdown(f":red[**Missing**] · `{name}`")
        else:
            size_mb = found.stat().st_size / 1_000_000
            st.markdown(f":green[**Ready**] · `{found.name}` · {size_mb:.2f} MB")
        upload = st.file_uploader(
            label,
            type=["csv"],
            key=f"upload::{name}",
            label_visibility="collapsed",
        )
        if upload is not None:
            changed = _apply_upload(upload, name, data_dir) or changed
    return changed


def _render_analysis(analysis: dict[str, Any], data_dir: Path) -> None:
    """Show what the supplied dataset contains and how it will be split."""
    total = analysis["transactions"]
    illicit = analysis["illicit"]
    st.markdown("#### Dataset at a glance")
    cards = st.columns(5)
    cards[0].metric("Transactions", f"{total:,}")
    cards[1].metric("Transfers", f"{analysis['transfers']:,}")
    cards[2].metric(
        "Time steps",
        f"{analysis['time_steps']:,}",
        help=f"Steps {analysis['first_step']}–{analysis['last_step']}",
    )
    cards[3].metric("Illicit", f"{illicit:,}")
    cards[4].metric(
        "Illicit share",
        f"{(illicit / total * 100) if total else 0:.2f}%",
        help=f"{analysis['unknown']:,} transactions are unlabelled and are excluded "
        "from training and scoring.",
    )
    st.caption(
        f"Read from `{data_dir}`. Unlabelled transactions stay in the graph but never "
        "reach a model."
    )

    balance_column, timeline_column = st.columns((2, 3))
    with balance_column, st.container(border=True):
        st.markdown("**Class balance**")
        st.bar_chart(
            analysis["class_frame"],
            x="Class",
            y="Transactions",
            color="#4f46e5",
            height=280,
        )
    with timeline_column, st.container(border=True):
        st.markdown("**Labelled activity over time**")
        if analysis["timeline"].empty:
            st.caption("This dataset has no labelled transactions to chart.")
        else:
            st.area_chart(
                analysis["timeline"],
                x="Time step",
                y=["Illicit", "Licit"],
                color=["#dc2626", "#0284c7"],
                height=280,
            )

    st.markdown("#### The temporal split this run uses")
    st.caption(
        "Whole, chronologically ordered time steps: 70% train, 15% validation, "
        "15% future test. Test steps never fit a model or tune its threshold."
    )
    if analysis["split_frame"] is None:
        st.warning(analysis["split_note"])
        return
    split_frame: pd.DataFrame = analysis["split_frame"]
    split_cards = st.columns(len(split_frame))
    for column, (_, row) in zip(split_cards, split_frame.iterrows()):
        column.metric(f"{row['Split']} transactions", f"{int(row['Transactions']):,}")
    st.caption(
        "Time-step ranges — "
        + " · ".join(
            f"{row['Split']} {int(row['First step'])}–{int(row['Last step'])} "
            f"({int(row['Time steps'])} steps)"
            for _, row in split_frame.iterrows()
        )
    )
    with st.expander("Most connected transactions"):
        st.dataframe(analysis["busiest"], hide_index=True)


def main() -> None:
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="finq-hero">
          <div class="finq-hero__eyebrow">Temporal graph analytics</div>
          <h1>FinQ · Illicit transaction intelligence</h1>
          <p>Give FinQ the Elliptic dataset and it reads it immediately: transaction
          and transfer counts, class balance, activity across time, and the exact
          train / validation / test steps the models use. The graph-augmented
          experiment then runs on top of the same leakage-free split.</p>
          <div class="finq-pills">
            <span>Chronological splits</span><span>Neo4j GDS</span>
            <span>PR-AUC &amp; F1</span><span>SHAP explanations</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _show_flash()

    with st.sidebar:
        st.markdown("### Data source")
        data_dir = _as_path(
            st.text_input(
                "Dataset folder",
                value=str(DEFAULT_DATA_DIR),
                help="Folder searched for the three CSVs. Subfolders are included.",
            ),
            DEFAULT_DATA_DIR,
        )
        output_dir = _as_path(
            st.text_input("Results folder", value=str(DEFAULT_OUTPUT_DIR)),
            DEFAULT_OUTPUT_DIR,
        )
        st.caption(
            "The Kaggle download works as-is: subfolders are searched and file names "
            "match in any case."
        )
        st.divider()
        st.markdown("### Neo4j connection")
        neo4j_uri = st.text_input(
            "Neo4j URI", value=_env_setting("NEO4J_URI", "bolt://localhost:7687")
        )
        neo4j_user = st.text_input("Neo4j username", value=_env_setting("NEO4J_USER", "neo4j"))
        neo4j_password = st.text_input(
            "Neo4j password", value=_env_setting("NEO4J_PASSWORD"), type="password"
        )
        st.caption("Needed for the graph features. Start it with `docker compose up -d`.")
        st.divider()
        st.markdown("### Speed")
        max_time_steps = st.number_input(
            "Maximum time steps",
            min_value=0,
            value=0,
            step=1,
            help="Use only the earliest N time steps. 0 uses every step.",
        )
        shap_sample = st.number_input(
            "SHAP rows",
            min_value=0,
            value=SHAP_SAMPLE_SIZE,
            step=100,
            help="Future test rows used for SHAP values. 0 explains every row (slowest).",
        )
        use_cache = st.checkbox(
            "Reuse cached graph features",
            value=True,
            help="Skip Neo4j when graph_features.csv matches this dataset and settings.",
        )
        st.divider()
        st.caption("FinQ · classical ML + Neo4j graph analytics, no quantum computing.")

    dataset_tab, run_tab, results_tab = st.tabs(
        ["1 · Dataset", "2 · Run experiment", "3 · Results"]
    )

    with dataset_tab:
        st.markdown("#### The three Elliptic CSV files")
        st.caption(
            "Upload them below, or put them in the dataset folder in the sidebar. "
            "Each file has one job, so FinQ knows exactly what it is reading."
        )
        dataset_files = resolve_dataset_files(data_dir)
        changed = False
        for column, name in zip(st.columns(3), DATA_FILENAMES):
            with column:
                changed = _render_dataset_card(name, dataset_files[name], data_dir) or changed
        if changed:
            st.rerun()

        missing = [name for name in DATA_FILENAMES if dataset_files[name] is None]
        st.write("")
        if not data_dir.is_dir():
            st.error(
                f"`{data_dir}` does not exist. Create it, point the sidebar at the folder "
                "that holds your CSVs, or upload the files above."
            )
        elif missing:
            st.info(
                "Still needed: " + ", ".join(f"`{name}`" for name in missing) + "."
            )
        else:
            analysis = _analyse_dataset(
                tuple(str(dataset_files[name]) for name in DATA_FILENAMES)
            )
            st.divider()
            _render_analysis(analysis, data_dir)

    with run_tab:
        st.markdown("#### Run the graph-augmented experiment")
        st.caption(
            "Temporal split → Neo4j snapshot per time step → Logistic Regression and "
            "Random Forest with and without graph features → SHAP on the best forest. "
            "The graph stage is the slow part; cache it or cap the time steps."
        )
        dataset_files = resolve_dataset_files(data_dir)
        missing = [name for name in DATA_FILENAMES if dataset_files[name] is None]
        blockers: list[str] = []
        if missing:
            blockers.append("dataset files are missing")
        if not neo4j_password:
            blockers.append("the Neo4j password is empty")

        steps_plan = "all time steps" if not max_time_steps else f"{int(max_time_steps)} steps"
        shap_plan = "every test row" if not shap_sample else f"{int(shap_sample)} test rows"
        plan = st.columns(3)
        plan[0].metric("Dataset", "ready" if not missing else "incomplete")
        plan[1].metric("Plan", steps_plan, help=f"SHAP explains {shap_plan}.")
        plan[2].metric("Neo4j password", "set" if neo4j_password else "missing")

        cache_key_path = output_dir / "graph_features.key"
        if use_cache and cache_key_path.is_file():
            st.info(
                "Cached graph features are present in the results folder. The run reuses "
                "them when they match this dataset and its speed settings."
            )
        if blockers:
            st.warning(
                "The experiment cannot run yet because "
                + " and ".join(blockers)
                + ". Upload the missing CSVs in the **Dataset** tab, or set the Neo4j "
                "password in the sidebar."
            )

        if st.button(
            "Run full experiment",
            type="primary",
            disabled=bool(blockers),
        ):
            try:
                with st.spinner(
                    "Preparing data, computing Neo4j graph features, training models, "
                    "and explaining them. Several minutes is normal on the full dataset."
                ):
                    run_pipeline(
                        data_dir,
                        output_dir,
                        neo4j_uri=neo4j_uri,
                        neo4j_user=neo4j_user,
                        neo4j_password=neo4j_password,
                        max_time_steps=int(max_time_steps) or None,
                        shap_sample_size=int(shap_sample) or None,
                        use_cache=use_cache,
                    )
            except (
                DriverError,
                FileNotFoundError,
                ImportError,
                Neo4jError,
                OSError,
                RuntimeError,
                ValueError,
            ) as error:
                st.error(f"Experiment failed: {error}")
            else:
                st.success("Experiment completed — results are below and in the Results tab.")
                st.divider()
                _show_results(output_dir)

    with results_tab:
        _show_results(output_dir)


main()
