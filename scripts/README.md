# Experiment commands

The [single-model pipeline](../docs/pipeline.md) uses four scripts. Run them from the repository root with the same dataset and output directory at each stage.

| Stage | Script | Default configuration | Output |
|---|---|---|---|
| 1 | [prepare_dataset.py](prepare_dataset.py) | [dataset.yaml](../configs/pipeline/dataset.yaml) | Targets and verified split IDs |
| 2 | [construct_sources.py](construct_sources.py) | [construction.yaml](../configs/pipeline/construction.yaml) | Source graphs and trained curvature MLP |
| 3 | [train_model.py](train_model.py) | [train.yaml](../configs/pipeline/train.yaml) | GW matching logs and flow checkpoint |
| 4 | [generate_evaluate.py](generate_evaluate.py) | [generation.yaml](../configs/pipeline/generation.yaml) | Sample archive and metrics |

To [compare saved evaluations across seeds](../README.md#compare-saved-evaluations-across-seeds), run `python scripts/collect_evaluations.py --dataset grid --flow continuous --policy C4`. Add `--csv outputs/grid_C4_continuous.csv` to export all matching runs.

To [plot the source, training and generated graphs](../README.md#visualize-nine-matched-graphs), run `python scripts/visualize_samples.py --dataset grid --seed 101 --flow continuous --policy C4`. It writes `graph_comparison.png` beside the sample archive.

Use `--help` for a single model or `--study --help` for [the publication study](../docs/study.md#four-stage-workflow). The [rehearsal](rehearse_study.py) exercises the study on small inputs.

Use [the paper experiment guide](../docs/paper.md) for Tables 1–6. The entry point is `python scripts/paper_experiments.py --help`. The other commands below cover the individual model stages and the earlier continuous binary baseline.

For the 200-epoch SBM-50 and QM9 demonstration, see the [POC walkthrough](../README.md#single-seed-poc). Run `python scripts/run_poc.py` to preview the plan or `python scripts/run_poc.py --execute --download` to run it from the repository root with the POC dependencies installed.

For categorical node and edge generation, see the [Linux walkthrough](../README.md#categorical-graphs) and the [synthetic rehearsal](../docs/categorical.md#rehearse-the-main-suite-without-research-data). The categorical workflow adds `profile`, `audit_categorical_data.py`, `select_flow.py` and `--score-existing` to the original commands.

## Direct model entrypoint

Run the model stages from the project root with a Python script:

```bash
python scripts/run_af4_flow.py --help
python scripts/run_af4_flow.py prepare --config configs/datasets/community_small.yaml
python scripts/run_af4_flow.py train --config configs/experiments/af4_batch.yaml --run-dir outputs/af4/community_small_seed7
```

The same script provides `generate`, `evaluate`, `diagnose` and `smoke` stages.
It loads the local `src/` package automatically and shares argument parsing with
the package CLI. Use `.venv/bin/python` in place of `python` when following the
Linux setup in the main README. Existing outputs are protected against overwriting.

The suite lists explicit configurations and independent training seeds. All
relative paths resolve against the repository root. A default invocation only
prints a plan and creates no run directories:

```powershell
python scripts/run_experiments.py
```

Import benchmark inputs into the numeric NPZ paths specified by the dataset
configs before executing the full suite. The repository does not distribute
benchmark data. Do not silently substitute regenerated samples for a canonical
benchmark. Inspect source provenance, frozen splits, and all numerical settings
before using results for comparisons.

Execution prepares missing datasets without overwriting data, trains using
validation selection, generates using seed `training_seed + 10000`, evaluates
on validation graphs, and records held-out flow/profile diagnostics:

```powershell
python scripts/run_experiments.py --execute
python scripts/summarize_results.py --output-root outputs/af4/suite
```

For the two-seed CPU smoke suite:

```powershell
python scripts/run_experiments.py --suite configs/suites/smoke.yaml --output-root outputs/af4/smoke_suite
python scripts/run_experiments.py --suite configs/suites/smoke.yaml --output-root outputs/af4/smoke_suite --execute
python scripts/summarize_results.py --output-root outputs/af4/smoke_suite
```

Each run stores `train/`, a fresh `generation_seedN/`, and
`diagnostics_val.json` with a per-graph JSONL audit. Diagnostics use held-out
endpoints for evaluation; generation needs only the checkpoint. Existing run
paths are rejected before execution. Choose a fresh `--output-root` for another
suite. Failed runs remain available for inspection; the runner does not resume
or silently replace them. It calls Python APIs without shell commands.

Custom suites are YAML mappings with `configs` (repository-relative config
paths) and `seeds` (nonnegative integers). Source and ODE budget overrides retain
the configured model architecture. The following are dry-runs until `--execute`
is added:

```powershell
python scripts/run_experiments.py --source-batch-size 1 --source-iterations 160 --output-root outputs/af4/budget_single
python scripts/run_experiments.py --source-batch-size 8 --source-iterations 20 --output-root outputs/af4/budget_batch
python scripts/run_experiments.py --ode-steps 50 --output-root outputs/af4/ode50
```

Run names record configuration, seed, batch size `B`, iterations `K`, and ODE
steps. The first two examples match maximum `K*B` scoring budgets. Actual valid
candidate counts differ with rejected proposals and zero-error stopping; report
actual diagnostics and runtime too. Overrides apply to every listed config; HH
and Bernoulli ignore switch budgets, and random-switch selects one legal
candidate per iteration. Use a custom suite to sweep AF4 controls alone.

For ODE convergence comparisons, reuse a trained checkpoint through
`python scripts/run_af4_flow.py generate` with equal generation seeds and different step
counts. Use validation results to choose settings. Reserve `--split test` for
the final fixed comparison. Existing samples can be scored with
`python scripts/run_af4_flow.py evaluate`, avoiding retraining selected models for a test
score. Both scripts accept `--split val` (default) or `--split test`.

The summarizer exports `runs.csv` and `aggregate.csv` into
`<output-root>/summary_<split>`. It includes finite generated, source-only,
timing, training, and available held-out diagnostic metrics. Groups preserve
the complete resolved configuration except replicate RNG seeds, actual
generation settings, prepared-data fingerprint, and evaluation split. Different
datasets, architectures, source budgets, or ODE settings remain separate.
Repeated training seeds within a group are rejected so multiple generations
from one model are not counted as independent trained models. Columns give
available counts, means, and sample standard deviations. Standard deviation is
blank with one seed; undefined metrics remain absent. Choose a fresh
`--destination` to generate another summary without overwriting one.

## QM9 and ZINC250k

From the project root, install the optional RDKit dependency with
`python -m pip install -e ".[molecules]"`. The [main README](../README.md#prepare-qm9-and-zinc250k)
has the download commands and graph counts. To use an existing GDSS checkout
beside this repository, run the following offline commands instead.

```bash
python scripts/run_af4_flow.py prepare --config configs/datasets/qm9.yaml --input ../GDSS/data/qm9.csv
python scripts/run_af4_flow.py prepare --config configs/datasets/zinc.yaml --input ../GDSS/data/zinc250k.csv
```

The importer reads `SMILES1` for QM9 and `smiles` for ZINC250k. Place
`valid_idx_qm9.json` or `valid_idx_zinc250k.json` beside the matching CSV.
Checksums bind each index file to the pinned GDSS row order and tolerate
Windows line endings. A different CSV or a reordered table fails verification.
Invalid SMILES and disconnected graphs stop preparation. Single-heavy-atom
exclusions are recorded in the NPZ metadata.

The two prepared files can be passed directly to the AF4 loader. Each includes
the original zero-based CSV row for every graph. For example, inspect the QM9
metadata and the first five original test IDs with this command.

```bash
python - <<'PY'
import json
import numpy as np

with np.load("data/af4/qm9.npz", allow_pickle=False) as data:
    print(json.loads(str(data["metadata"])))
    print(data["source_rows"][data["test_indices"][:5]])
PY
```

## Reconstructing lost numeric inputs

`rebuild_inputs.py` recreates the recorded Community-small recipe and extracts
Ego-small from a local Citeseer adjacency dictionary. These are reconstructed
inputs, not recovered original prepared bytes or verified canonical benchmarks:

```powershell
python scripts/rebuild_inputs.py --remove-citeseer-self-loops
python scripts/run_af4_flow.py prepare --config configs/datasets/community_small.yaml
python scripts/run_af4_flow.py prepare --config configs/datasets/ego_small.yaml
```

The local Citeseer path defaults to `../GDSS/dataset/ind.citeseer.graph`, relative
to the repository; change it with `--citeseer`. The explicit self-loop flag
removes raw Citeseer self-loops before simple-graph ego extraction and records
the operation and count in the rebuild manifest. Without the flag, self-loops
cause an error. Pickle globals remain forbidden; the known `defaultdict(list)`
container wrapper is verified and converted to a plain dictionary before the
restricted loader reads its integer/list payload.

Outputs are numeric NPZ files under `data/processed/`, with frozen split indices,
source labels, and adjacent `.rebuild.json` manifests recording input hashes,
methods and library versions. They contain no ORC targets. AF4 is computed by
the separate preparation commands. Existing outputs are refused unless
`--overwrite` is explicit; `--dataset community_small` or `--dataset ego_small`
reconstructs one input independently.
