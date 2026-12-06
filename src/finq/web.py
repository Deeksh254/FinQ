"""Local Streamlit interface for running and reviewing the FinQ experiment."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError

from finq.cli import run_pipeline
from finq.data import DATA_FILENAMES, resolve_dataset_files
from finq.experiment import SHAP_SAMPLE_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESULT_FILES = (
    "model_metrics.csv",
    "shap_importance.csv",
    "shap_summary.png",
    "results.md",
    "temporal_assignments.csv",
    "graph_features.csv",
)

st.set_page_config(
    page_title="FinQ | Transaction Intelligence",
    layout="wide",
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


def _store_uploads(uploads: list[object], data_dir: Path) -> list[str]:
    """Save uploaded CSVs under their canonical names so the pipeline can read them."""
    saved: list[str] = []
    data_dir.mkdir(parents=True, exist_ok=True)
    for upload in uploads:
        uploaded_name = Path(getattr(upload, "name", "")).name
        canonical = next(
            (name for name in DATA_FILENAMES if name.lower() == uploaded_name.lower()),
            None,
        )
        if canonical is None:
            saved.append(f"ignored {uploaded_name} (unexpected file name)")
            continue
        payload = upload.getvalue()  # type: ignore[attr-defined]
        target = data_dir / canonical
        if target.is_file() and target.stat().st_size == len(payload):
            saved.append(f"{canonical} already up to date")
            continue
        target.write_bytes(payload)
        saved.append(f"saved {canonical}")
    return saved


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
        st.markdown(f"**{str(model).replace('_', ' ')}**")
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
            metrics["model"].astype(str).str.replace("_", " ", regex=False)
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
        st.bar_chart(frame, x="Model", y="Score", color="Metric")
    except TypeError:  # older Streamlit builds without the color argument
        st.bar_chart(frame.pivot(index="Model", columns="Metric", values="Score"))


def _show_results(output_dir: Path) -> None:
    metrics_path = output_dir / "model_metrics.csv"
    shap_path = output_dir / "shap_summary.png"
    report_path = output_dir / "results.md"
    if not any(path.is_file() for path in (metrics_path, shap_path, report_path)):
        st.info(
            f"No results found in `{output_dir}` yet. Run the experiment from the "
            "**Run** tab, or point the results folder at an earlier run."
        )
        return

    if metrics_path.is_file():
        metrics = pd.read_csv(metrics_path)
        st.subheader("Future test results")
        _show_metric_cards(metrics)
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
        st.subheader("SHAP feature importance")
        st.image(str(shap_path))

    with st.expander("Download generated files"):
        for filename in RESULT_FILES:
            path = output_dir / filename
            if path.is_file():
                st.download_button(
                    f"Download {filename}",
                    data=path.read_bytes(),
                    file_name=filename,
                    key=f"download-{filename}",
                )


def main() -> None:
    st.title("FinQ Transaction Intelligence")
    st.write(
        "Run the temporal illicit-transaction experiment locally and compare "
        "classifiers with original versus graph-derived features."
    )
    st.info(
        "This project uses classical machine learning and Neo4j graph analytics. "
        "It does not use quantum computing."
    )

    with st.sidebar:
        st.header("Run configuration")
        data_dir_text = st.text_input("Dataset folder", value=str(DEFAULT_DATA_DIR))
        data_dir = Path(os.path.expandvars(data_dir_text.strip())).expanduser()
        output_dir = Path(
            st.text_input("Results folder", value=str(DEFAULT_OUTPUT_DIR))
        ).expanduser()
        st.caption(
            "Point this at the folder that holds your Elliptic CSV files. Subfolders "
            "are searched automatically, so the Kaggle download folder works as is."
        )
        uploads = st.file_uploader(
            "Or upload the CSV files",
            type=["csv"],
            accept_multiple_files=True,
            help=(
                "Select elliptic_txs_features.csv, elliptic_txs_edgelist.csv and "
                "elliptic_txs_classes.csv. They are stored in the dataset folder above."
            ),
        )
        st.caption("Start Neo4j with `docker compose up -d` before running the pipeline.")
        neo4j_uri = st.text_input(
            "Neo4j URI",
            value=_env_setting("NEO4J_URI", "bolt://localhost:7687"),
        )
        neo4j_user = st.text_input(
            "Neo4j username",
            value=_env_setting("NEO4J_USER", "neo4j"),
        )
        neo4j_password = st.text_input(
            "Neo4j password",
            value=_env_setting("NEO4J_PASSWORD"),
            type="password",
        )
        st.header("Speed")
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
            help=(
                "Skip Neo4j when graph_features.csv was produced from the same "
                "dataset and settings."
            ),
        )

    if uploads:
        for message in _store_uploads(uploads, data_dir):
            st.sidebar.success(message)

    run_tab, results_tab = st.tabs(["Run", "Results"])

    with run_tab:
        st.subheader("Dataset status")
        dataset_files = resolve_dataset_files(data_dir)
        missing = [name for name in DATA_FILENAMES if dataset_files[name] is None]

        if not data_dir.is_dir():
            st.error(f"Dataset folder `{data_dir}` does not exist.")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "File": name,
                        "Status": "found" if dataset_files[name] else "missing",
                        "Location": str(dataset_files[name]) if dataset_files[name] else "—",
                        "Size (MB)": (
                            round(dataset_files[name].stat().st_size / 1_000_000, 2)
                            if dataset_files[name]
                            else None
                        ),
                    }
                    for name in DATA_FILENAMES
                ]
            ),
            hide_index=True,
        )
        if not missing:
            st.success(
                f"All {len(DATA_FILENAMES)} required CSV files found under `{data_dir}`."
            )
        else:
            st.error(f"Missing dataset files under `{data_dir}`: {', '.join(missing)}")
            st.caption(
                "Put the Elliptic CSV files in that folder (any subfolder is fine), paste "
                "the folder that contains them above, or upload them in the sidebar."
            )

        blockers: list[str] = []
        if missing:
            blockers.append("dataset files are missing")
        if not neo4j_password:
            blockers.append("the Neo4j password is empty")
        if blockers:
            st.warning(
                "The experiment cannot run yet because "
                + " and ".join(blockers)
                + ". Fix that above/in the sidebar to enable the button."
            )

        if st.button("Run experiment", type="primary", disabled=bool(blockers)):
            try:
                with st.spinner(
                    "Running temporal data preparation, Neo4j graph analytics, model training, and SHAP. "
                    "This may take several minutes."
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
                st.success(
                    f"Experiment completed. Results saved to `{output_dir}`. "
                    "Open the **Results** tab to review them."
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

    with results_tab:
        _show_results(output_dir)


main()
