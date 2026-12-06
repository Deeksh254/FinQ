"""Command-line entry point for the complete temporal graph experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from finq.cache import graph_feature_key, load_cached_graph_features, store_graph_features
from finq.data import (
    add_training_neighbour_features,
    assign_temporal_splits,
    limit_time_steps,
    load_elliptic_dataset,
)
from finq.experiment import SHAP_SAMPLE_SIZE, run_experiment
from finq.graph import Neo4jGraphStore


def run_pipeline(
    data_dir: Path,
    output_dir: Path,
    *,
    neo4j_uri: str | None = None,
    neo4j_user: str | None = None,
    neo4j_password: str | None = None,
    max_time_steps: int | None = None,
    shap_sample_size: int | None = SHAP_SAMPLE_SIZE,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Run each pipeline stage and return the future-test model comparison.

    ``max_time_steps`` keeps only the earliest N time steps so a trial run finishes
    quickly, and ``use_cache`` reuses ``graph_features.csv`` when it was produced from
    the same graph inputs and settings.
    """
    features, edges = load_elliptic_dataset(data_dir)
    features = limit_time_steps(features, max_time_steps)
    if max_time_steps is not None:
        known_ids = set(features["tx_id"])
        edges = edges.loc[
            edges["source"].isin(known_ids) & edges["target"].isin(known_ids)
        ].reset_index(drop=True)
    features = assign_temporal_splits(features)
    output_dir.mkdir(parents=True, exist_ok=True)
    features[["tx_id", "time_step", "label", "split"]].to_csv(
        output_dir / "temporal_assignments.csv", index=False
    )

    cache_key = graph_feature_key(features, edges, max_time_steps=max_time_steps)
    graph_features = (
        load_cached_graph_features(output_dir, cache_key) if use_cache else None
    )
    if graph_features is None:
        with Neo4jGraphStore(
            uri=neo4j_uri,
            user=neo4j_user,
            password=neo4j_password,
        ) as graph:
            graph.load_graph(features, edges)
            graph_features = graph.structural_features(
                features["time_step"].unique().tolist()
            )
        if use_cache:
            store_graph_features(output_dir, cache_key, graph_features)
    graph_features.to_csv(output_dir / "graph_features.csv", index=False)

    combined = features.merge(graph_features, on="tx_id", how="left", validate="one_to_one")
    missing_graph = combined[["pagerank", "community_size", "degree"]].isna().any(axis=1)
    if missing_graph.any():
        raise RuntimeError(
            f"Neo4j graph features are missing for {int(missing_graph.sum())} transactions."
        )
    combined = add_training_neighbour_features(combined, edges)
    combined.to_csv(output_dir / "model_features.csv", index=False)

    return run_experiment(
        combined,
        output_dir,
        shap_sample_size=shap_sample_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinQ's temporal graph experiment.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--max-time-steps",
        type=int,
        default=None,
        help="Use only the earliest N time steps (default: every step).",
    )
    parser.add_argument(
        "--shap-sample",
        type=int,
        default=SHAP_SAMPLE_SIZE,
        help=(
            f"Test rows used for SHAP values (default: {SHAP_SAMPLE_SIZE}; "
            "0 uses every test row)."
        ),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Recompute graph features even when a cached copy matches this dataset.",
    )
    args = parser.parse_args()

    metrics = run_pipeline(
        args.data_dir,
        args.output_dir,
        max_time_steps=args.max_time_steps,
        shap_sample_size=args.shap_sample,
        use_cache=not args.no_cache,
    )
    print(metrics.to_string(index=False))
    print(f"Experiment artifacts written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
