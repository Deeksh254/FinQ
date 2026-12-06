"""Local Streamlit interface for running and reviewing the FinQ experiment."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError

from finq.cli import run_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_DATA_FILES = (
    "elliptic_txs_features.csv",
    "elliptic_txs_edgelist.csv",
    "elliptic_txs_classes.csv",
)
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


def _existing_dataset_files(data_dir: Path) -> list[Path]:
    return [data_dir / name for name in REQUIRED_DATA_FILES if (data_dir / name).is_file()]


def _show_results(output_dir: Path) -> None:
    metrics_path = output_dir / "model_metrics.csv"
    if metrics_path.is_file():
        metrics = pd.read_csv(metrics_path)
        st.subheader("Future test results")
        st.dataframe(
            metrics.style.format(
                {
                    "pr_auc_illicit": "{:.4f}",
                    "f1_illicit": "{:.4f}",
                    "threshold_from_validation": "{:.2f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download metrics CSV",
            data=metrics.to_csv(index=False).encode("utf-8"),
            file_name="model_metrics.csv",
            mime="text/csv",
        )

    report_path = output_dir / "results.md"
    if report_path.is_file():
        with st.expander("Experiment report", expanded=True):
            st.markdown(report_path.read_text(encoding="utf-8"))

    shap_path = output_dir / "shap_summary.png"
    if shap_path.is_file():
        st.subheader("SHAP feature importance")
        st.image(str(shap_path), use_container_width=True)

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
        data_dir = Path(
            st.text_input("Dataset folder", value=str(PROJECT_ROOT / "data" / "raw"))
        ).expanduser()
        output_dir = Path(
            st.text_input("Results folder", value=str(PROJECT_ROOT / "outputs"))
        ).expanduser()
        st.caption("Start Neo4j with `docker compose up -d` before running the pipeline.")
        neo4j_uri = st.text_input(
            "Neo4j URI",
            value=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        )
        neo4j_user = st.text_input(
            "Neo4j username",
            value=os.environ.get("NEO4J_USER", "neo4j"),
        )
        neo4j_password = st.text_input(
            "Neo4j password",
            value=os.environ.get("NEO4J_PASSWORD", ""),
            type="password",
        )

    st.subheader("Dataset status")
    present_files = _existing_dataset_files(data_dir)
    if len(present_files) == len(REQUIRED_DATA_FILES):
        st.success(f"All {len(REQUIRED_DATA_FILES)} required CSV files found in `{data_dir}`.")
        st.dataframe(
            pd.DataFrame(
                [
                    {"File": path.name, "Size (MB)": round(path.stat().st_size / 1_000_000, 2)}
                    for path in present_files
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        missing = sorted(set(REQUIRED_DATA_FILES) - {path.name for path in present_files})
        st.error(f"Missing dataset files in `{data_dir}`: {', '.join(missing)}")
        st.caption(
            "Place the Elliptic CSV files in this folder, or change the dataset folder above."
        )

    can_run = len(present_files) == len(REQUIRED_DATA_FILES) and bool(neo4j_password)
    if not neo4j_password:
        st.warning("Enter your Neo4j password in the sidebar to enable a run.")
    if st.button("Run experiment", type="primary", disabled=not can_run):
        try:
            with st.spinner(
                "Running temporal data preparation, Neo4j graph analytics, model training, and SHAP. "
                "This may take several minutes."
            ):
                metrics = run_pipeline(
                    data_dir,
                    output_dir,
                    neo4j_uri=neo4j_uri,
                    neo4j_user=neo4j_user,
                    neo4j_password=neo4j_password,
                )
            st.success(f"Experiment completed. Results saved to `{output_dir}`.")
            st.dataframe(metrics, width="stretch", hide_index=True)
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

    _show_results(output_dir)


main()
