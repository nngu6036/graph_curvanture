# AF4-guided sources for graph flow matching

Runnable research starter for **Curvature-Guided Informative Sources and Gromov-Wasserstein Alignment for Graph Flow Matching**. The project implements connected degree-compatible sources, AF4-guided rewiring, degree-restricted GW alignment, a degree-only profile predictor, and standard conditional flow matching.

This project has been regenerated after the workspace files were deleted. See [docs/restoration.md](docs/restoration.md) for the recovery scope. The supplied proposal and sample repository are reference material; no sample archive scripts are executed or copied into the implementation.

## Structure

```text
src/af4_flow/
  curvature.py          exact AF4, including chorded four-cycles
  sources.py            connected HH, legal switches, AF4 batch search
  alignment.py          degree-restricted GW, hard rounding, AF4 refinement
  models.py             degree-only predictor and equivariant velocity
  data.py               numeric storage, exact targets, frozen graph splits
  pipeline.py           training, target-free generation and diagnostics
  evaluation.py         MMD, connectedness, uniqueness, novelty, degree checks
  config.py             YAML inheritance, hashes and manifests
  cli.py                shared command line argument parsing
configs/
  base.yaml             shared initial settings
  smoke.yaml            two-epoch CPU check
  datasets/             Community-small, Ego-small, SBM, regular controls
  experiments/          source, alignment and teacher-forcing ablations
  suite.yaml            36 configuration/seed combinations
  suites/smoke.yaml     small two-seed launcher check
scripts/
  run_af4_flow.py        direct preparation/training/generation/evaluation entrypoint
  rebuild_inputs.py     rebuild deleted numeric benchmark import files
  run_experiments.py    read-only plan by default; --execute launches
  summarize_results.py per-run CSV and seed-level mean/std
tests/                  invariants, models, storage and integration checks
docs/                   method mapping, protocol and restoration notes
data/processed/         numeric import files (ignored)
data/af4/               prepared AF4 datasets (ignored)
outputs/af4/            independent runs and generation artifacts (ignored)
```

## Environment (Linux)

Use Bash and Python 3.11 or newer. **Run every command from the project root**, the directory containing `pyproject.toml`, `configs/` and `src/`. All paths below are relative to that directory.

Commands call Python script files directly, such as `.venv/bin/python scripts/run_af4_flow.py train ...`. They use the virtual environment's interpreter without shared environment variables or environment activation. The entry script loads the local source package automatically. Each stage can be run in a separate terminal opened at the project root once its input files exist.

### 1. Install dependencies

```bash
python3 --version

python3 -m venv .venv

.venv/bin/python -m pip install --upgrade pip

.venv/bin/python -m pip install -e ".[dev]"
```

Check the CLI and CUDA availability:

```bash
.venv/bin/python scripts/run_af4_flow.py --help

.venv/bin/python -c \
  "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The training config uses `device: auto`, selecting CUDA when PyTorch reports it available and CPU otherwise. AF4 search and GW alignment run on CPU. Runtime dependencies are also listed in `requirements-af4.txt`; `requirements.txt` includes that list.

## Community-small: prepare, train, generate and evaluate

### 2. Prepare the dataset

If `data/processed/community_small.npz` is missing, reconstruct the numeric input first:

```bash
.venv/bin/python scripts/rebuild_inputs.py \
  --dataset community_small
```

This Community-small reconstruction needs no Citeseer data or download. It regenerates the recorded SPECTRE-style recipe; it does not establish identity with canonical saved benchmark samples. Provenance and splits are recorded beside the input file.

If `data/af4/community_small.npz` is missing, compute AF4 profiles:

```bash
.venv/bin/python scripts/run_af4_flow.py prepare \
  --config configs/datasets/community_small.yaml
```

The prepared dataset contains **100 graphs**, split into **64 training, 16 validation, and 20 test graphs**. Preparation preserves the input split indices. Skip either preparation command when its output already exists; existing files are protected against overwriting.

### 3. Train the model

```bash
.venv/bin/python scripts/run_af4_flow.py train \
  --config configs/experiments/af4_batch.yaml \
  --run-dir outputs/af4/community_small_seed7
```

Wait for training to finish before generating graphs. The configuration uses:

| Setting | Value |
| --- | --- |
| Training epochs | 200 |
| Training seed | 7 |
| Hidden width / message-passing layers | 64 / 3 |
| AF4 search iterations K / candidates B | 20 / 8 |
| Alignment | Degree-restricted GW with AF4 refinement |
| Teacher probability | Linearly decreases from 1 to 0 |
| Checkpoint selection | Lowest predicted-condition validation flow loss |

The selected checkpoint is `outputs/af4/community_small_seed7/best.pt`. Each epoch prints training flow loss, validation flow loss and validation profile MSE. These settings are initial research choices to validate, not established benchmark results.

### 4. Generate 100 graphs

```bash
.venv/bin/python scripts/run_af4_flow.py generate \
  --checkpoint outputs/af4/community_small_seed7/best.pt \
  --output-dir outputs/af4/community_small_seed7/generation_seed10007 \
  --count 100 \
  --seed 10007 \
  --steps 100 \
  --method euler \
  --device auto
```

Generation loads only the checkpoint and its training degree bank. It samples and relabels a degree vector, predicts an AF4 profile, constructs a source and integrates the flow. No target graph, exact target profile, dataset file or GW matching is used during generation.

### 5. Evaluate generation quality on validation

```bash
.venv/bin/python scripts/run_af4_flow.py evaluate \
  --dataset data/af4/community_small.npz \
  --samples outputs/af4/community_small_seed7/generation_seed10007/samples.npz \
  --split val
```

Read the report:

```bash
.venv/bin/python -m json.tool \
  outputs/af4/community_small_seed7/generation_seed10007/metrics_val.json
```

The report compares both generated graphs and their paired source-only graphs with the validation population. It includes degree, clustering, spectral and AF4 histogram MMD, connectedness, uniqueness, novelty and conditioned degree errors. Orbit MMD remains unavailable until a backend is integrated.

### 6. Measure profile prediction, alignment and flow errors

```bash
.venv/bin/python scripts/run_af4_flow.py diagnose \
  --checkpoint outputs/af4/community_small_seed7/best.pt \
  --dataset data/af4/community_small.npz \
  --output outputs/af4/community_small_seed7/diagnostics_val.json \
  --split val \
  --device auto
```

Inspect the summary and recent training history:

```bash
.venv/bin/python -m json.tool \
  outputs/af4/community_small_seed7/diagnostics_val.json

tail -n 10 outputs/af4/community_small_seed7/history.csv
```

Diagnostics use held-out endpoints to measure profile MSE, source discrepancy, soft/hard alignment errors and flow loss. The companion `diagnostics_val.jsonl` records individual graphs and their motif statistics.

### 7. Evaluate test after fixing the settings

Use validation results for model and hyperparameter selection. Once the protocol is fixed, reuse the same checkpoint and generated samples for final test evaluation:

```bash
.venv/bin/python scripts/run_af4_flow.py evaluate \
  --dataset data/af4/community_small.npz \
  --samples outputs/af4/community_small_seed7/generation_seed10007/samples.npz \
  --split test

.venv/bin/python -m json.tool \
  outputs/af4/community_small_seed7/generation_seed10007/metrics_test.json
```

## Output paths and repeat runs

```text
outputs/af4/community_small_seed7/
  config.yaml                    resolved training configuration
  manifest.json                  provenance, hashes, splits, seeds and timing
  history.csv                    epoch-level training/validation metrics
  training_pairs.jsonl           conditions, permutations and search audits
  best.pt                        validation-selected model checkpoint
  diagnostics_val.json           held-out profile and flow summary
  diagnostics_val.jsonl          per-graph source/alignment diagnostics
  generation_seed10007/
    samples.npz                  generated graphs, sources and degree conditions
    samples.jsonl                per-sample conditions and stage runtimes
    manifest.json                checkpoint/data/sample hashes and generation settings
    metrics_val.json             validation population report
    metrics_test.json            final test population report
```

Existing training directories, generation directories and report files are refused. Choose a fresh run-directory name for another training run and update that name consistently in subsequent commands. Sampling another population from the same checkpoint requires a fresh generation directory. These commands have no shared shell variables; later stages still require the artifacts produced by earlier stages.

## Optional software checks

Run the tests:

```bash
.venv/bin/python -m pytest -q
```

Run the small synthetic smoke check:

```bash
.venv/bin/python scripts/run_af4_flow.py smoke
```

The smoke check uses a separate toy dataset, two training epochs and six generated graphs. It verifies execution and invariants, not Community-small benchmark performance.

## Other datasets and experiment suites

To import another graph population, use `prepare --input` with a JSON list of adjacency matrices or a numeric NPZ containing padded `adjacency`, `num_nodes`, and optionally all three `train_indices`, `val_indices`, `test_indices`. Inputs must be simple, binary, connected undirected graphs with an edge; no silent degree-changing repair occurs. Missing splits use a fixed NumPy permutation with approximate 64/16/20 proportions. [scripts/README.md](scripts/README.md) documents Ego-small reconstruction and other dataset preparation details.

Preview the full suite without launching training:

```bash
.venv/bin/python scripts/run_experiments.py \
  --suite configs/suite.yaml
```

Run and summarize the separate two-seed smoke suite:

```bash
.venv/bin/python scripts/run_experiments.py \
  --suite configs/suites/smoke.yaml \
  --output-root outputs/af4/smoke_suite \
  --execute

.venv/bin/python scripts/summarize_results.py \
  --output-root outputs/af4/smoke_suite
```

Launch the full benchmark workload when the protocol and compute budget are ready:

```bash
.venv/bin/python scripts/run_experiments.py \
  --suite configs/suite.yaml \
  --output-root outputs/af4/suite \
  --execute
```

[scripts/README.md](scripts/README.md) describes source/ODE budget overrides and aggregation. [docs/experiments.md](docs/experiments.md) describes the controls and remaining publication work. [docs/model.md](docs/model.md) maps modules to the proposal.

## Research scope

- Source construction preserves exact labelled degrees. The degree-compatible mathematical training bridge preserves weighted row sums. The learned ODE and threshold decoder can change final degrees; output degree errors are measured.
- The profile predictor is a degree-only DeepSets encoder with a variable-length sorted quantile-query head. The velocity backbone is compact dense message passing. These and the optimizer settings are initial implementation choices for validation.
- GW is an unregularized local conditional-gradient solver with degree-block Hungarian assignment, seeded starts and hard rounding. Soft and hard errors are recorded separately.
- Histogram Gaussian MMD is explicitly defined and is not automatically comparable with published benchmark estimators. Orbit MMD is marked unavailable until a backend is integrated. Nearest-training similarity currently compares degree histograms, not topology distance.
- Full AF4 rescoring and source refresh on each presentation favor correctness on small graphs. Incremental updates, caching, resume, large-graph scaling and external model baselines are future work.
- Full multi-seed benchmark experiments and scientific conclusions remain to be produced. Smoke runs only verify execution and invariants.

