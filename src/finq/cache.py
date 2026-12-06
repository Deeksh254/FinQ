"""Fingerprint graph features so a matching earlier run can be reused."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from finq.data import GRAPH_FEATURE_COLUMNS

CACHE_VERSION = "graph-features-v1"
KEY_FILENAME = "graph_features.key"
FEATURE_FILENAME = "graph_features.csv"
REQUIRED_COLUMNS = ("tx_id", *GRAPH_FEATURE_COLUMNS, "community_id")


def graph_feature_key(
    features: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    max_time_steps: int | None,
) -> str:
    """Fingerprint the graph inputs and the settings that shape the computed features."""
    digest = hashlib.sha256()
    digest.update(f"{CACHE_VERSION}|max_time_steps={max_time_steps}\n".encode("utf-8"))
    digest.update(f"nodes={len(features)}|edges={len(edges)}\n".encode("utf-8"))
    digest.update(features[["tx_id", "time_step"]].to_csv(index=False).encode("utf-8"))
    digest.update(b"--edges--\n")
    digest.update(edges[["source", "target"]].to_csv(index=False).encode("utf-8"))
    return digest.hexdigest()


def load_cached_graph_features(output_dir: Path, key: str) -> pd.DataFrame | None:
    """Return the cached graph features for this key, or None when they cannot be reused."""
    key_path = output_dir / KEY_FILENAME
    feature_path = output_dir / FEATURE_FILENAME
    if not (key_path.is_file() and feature_path.is_file()):
        return None
    try:
        if key_path.read_text(encoding="utf-8").strip() != key:
            return None
        cached = pd.read_csv(feature_path)
    except (OSError, ValueError):
        return None
    if not set(REQUIRED_COLUMNS).issubset(cached.columns):
        return None
    if cached["tx_id"].duplicated().any():
        return None
    return cached[list(REQUIRED_COLUMNS)]


def store_graph_features(output_dir: Path, key: str, graph_features: pd.DataFrame) -> None:
    """Write the features and the key that makes them reusable next time."""
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_features.to_csv(output_dir / FEATURE_FILENAME, index=False)
    (output_dir / KEY_FILENAME).write_text(f"{key}\n", encoding="utf-8")
