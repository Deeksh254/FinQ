# FinQ Financial Crime Intelligence

A reproducible temporal transaction-classification experiment using the Elliptic
Bitcoin transaction dataset, Neo4j Graph Data Science (GDS), scikit-learn, and
SHAP. The headline comparison uses the same classifiers with original tabular
features and with graph-derived features added.

## Pipeline

1. **Load and validate data:** read the three Elliptic CSV files and verify transaction IDs, labels, and edge endpoints.
2. **Temporal split:** assign complete, chronological time steps to 70% train, 15% validation, and 15% future test partitions. Unknown-label rows remain in the graph but are excluded from supervised fitting and metrics.
3. **Load Neo4j graph:** upsert transaction nodes and directed transfer relationships. Only known training labels are stored on nodes. Data is namespaced, so the pipeline does not clear unrelated Neo4j content.
4. **Compute graph signals:** for each time step, project only nodes and edges available up to that step; compute PageRank, Louvain community membership/size, and degree with GDS.
5. **Bridge to tabular features:** join graph measures to the original features. Undirected labelled-neighbour aggregates use only known training labels from strictly earlier time steps.
6. **Paired experiment:** train Logistic Regression and Random Forest on both feature sets. Use validation data to select each F1 threshold; do not tune on test labels.
7. **Evaluate and explain:** report illicit-class average precision (PR-AUC) and F1 on the future test set, and calculate SHAP importance for the graph-augmented Random Forest.
8. **Package evidence:** write a Markdown report, CSV tables, and a SHAP plot. Capture actual Neo4j Browser screenshots using the included queries.

The temporal graph snapshots also avoid using future edges when computing a
node's structural features. Louvain IDs are retained for inspection; community
size, not the arbitrary community ID, is used as a model feature.

## Data

Obtain the [Elliptic Data Set on Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
and put these files anywhere under `data/raw/` (any subfolder works, so the extracted
Kaggle folder can be dropped in unchanged):

- `elliptic_txs_features.csv` — headerless transaction ID, time step, and numeric features.
- `elliptic_txs_edgelist.csv` — columns `txId1`, `txId2`.
- `elliptic_txs_classes.csv` — columns `txId`, `class` (`1`/`illicit`, `2`/`licit`, or `unknown`).

The dataset is not included in this repository. The web page and the loader search
the configured dataset folder recursively and match file names case-insensitively,
so the Kaggle `elliptic_bitcoin_dataset/` folder can stay as downloaded. You can
also upload each of the three CSVs from the web page's **Dataset** tab; they are
saved into the dataset folder above and analysed right away.

The loader fails explicitly if files or expected columns are missing or inconsistent.

## Web page

`streamlit run src/finq/web.py` opens a three-tab page; the colours and fonts live
in `.streamlit/config.toml`.

- **1 · Dataset** — one upload slot per required CSV, labelled by the role it plays
  (*Transaction features*, *Payment edges*, *Labels*), so a file cannot be silently
  skipped for having an unexpected name. Uploads are written under their canonical
  names into the dataset folder from the sidebar. As soon as all three files exist,
  the page reads them and shows the dataset's own output:
  - transactions, transfers, time steps, illicit count and illicit share;
  - class balance and labelled activity per time step;
  - the exact train / validation / test transaction counts and time-step ranges the
    models will use, computed with the same split code the pipeline runs;
  - the most connected transactions, straight from the edge list.

  Reading a large dataset takes a few seconds; the analysis is cached until a file
  changes.
- **2 · Run experiment** — the run plan (dataset state, step and SHAP plan, Neo4j
  password), a plain-language list of blockers when something is missing, and the
  same pipeline as the command line. Results appear inline as soon as a run finishes.
- **3 · Results** — metric cards for baseline versus graph-augmented PR-AUC and F1, a
  model comparison chart, the Markdown report, the SHAP plot, and a download for every
  generated file.

The sidebar holds the dataset and results folders, the Neo4j connection (read from
`.env` when present), and the **Speed** controls. The run button stays disabled until
the three CSV files and the Neo4j password are supplied, and the page states which of
them is still missing.

## Run locally (Windows PowerShell)

Python 3.10+ and Docker Compose are required. From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
$env:NEO4J_PASSWORD = "choose-a-local-password"
docker compose up -d
streamlit run src/finq/web.py --server.address 127.0.0.1
```

Open `http://localhost:8501` in your browser; the server is bound to the local machine
rather than exposed on the network. Keep Neo4j running while the experiment runs. To
run without the web page, use
`python -m finq.cli --data-dir data/raw --output-dir outputs`.

A full run is dominated by the Neo4j snapshot loop and model training, so trial runs can
be shortened without changing the temporal split or leakage rules:

```powershell
python -m finq.cli --data-dir data/raw --output-dir outputs --max-time-steps 20 --shap-sample 200
```

- `--max-time-steps N` keeps only the earliest N time steps (the split still uses whole,
  chronologically ordered steps).
- `graph_features.csv` is reused when a fingerprint of the graph inputs and settings
  matches the cached `graph_features.key`, which skips Neo4j entirely; `--no-cache`
  forces recomputation.
- `--shap-sample N` sets how many future test rows SHAP explains; `0` explains every row.

The web page exposes the same three controls in the sidebar under **Speed**.

The Neo4j container installs the Graph Data Science plugin. Configure a remote
database with `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD` environment
variables. The default local connection is `bolt://localhost:7687` with user
`neo4j`; its initial password is the value of `NEO4J_PASSWORD`.

The temporal split is computed from all unique observed time steps rather than
hard-coded benchmark step numbers. Since Neo4j computes three algorithms for
each time-step snapshot, the full run can take several minutes and requires
enough memory for the largest historical graph.

## Outputs

The run creates (and `.gitignore` excludes) the following under `outputs/`:

- `temporal_assignments.csv` — transaction IDs, time steps, labels, and split.
- `graph_features.csv` — PageRank, community ID/size, and degree.
- `model_features.csv` — joined original and derived model inputs.
- `model_metrics.csv` — paired model results and validation-selected thresholds.
- `shap_importance.csv` and `shap_summary.png` — Random Forest explanations.
- `results.md` — temporal split summary, comparison table, and top SHAP features.

For Neo4j evidence, open Neo4j Browser at `http://localhost:7474`, run the first
query in [`cypher/inspect_graph.cypher`](./cypher/inspect_graph.cypher), then set
the returned namespace with `:param dataset_id => '...'`. Run the remaining
queries and save genuine screenshots in `screenshots/`. Include the screenshots alongside
`outputs/results.md` when sharing the experiment. No metrics or screenshots are
checked in because they must be generated from the actual dataset and database.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'finq'`** — the package is not installed in
  the active environment. Run `python -m pip install -e .` from the repository root,
  or start Streamlit with `PYTHONPATH=src` on the command line.
- **The run button stays disabled** — the page names the blocker above the button:
  missing CSV files, or an empty Neo4j password. Each upload slot accepts exactly one
  of the three known files.
- **The Results tab is empty** — no run has finished in the configured results folder.
  Run the experiment, or point the results folder at an earlier run.
- **Neo4j connection refused** — start it with `docker compose up -d` from the
  repository root and check that `NEO4J_PASSWORD` matches the value the container was
  started with.
- **Uploads land in the wrong place** — they are written into the dataset folder shown
  in the sidebar, under the canonical file name.

## Tests

```powershell
python -m pytest
```

The tests cover chronological split boundaries and prevent same-step or
non-training labels from entering the neighbour features.
