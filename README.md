# AF4-guided sources for graph flow matching

## Source ablation and rewiring tables

Run the [ablation driver](scripts/source_ablation.py) from the repository root. `plan` counts missing evaluations. `run` prepares targets, measures rewiring, trains both flows, generates samples, scores them and writes the two tables. Repeat the command to resume.

```bash
python scripts/source_ablation.py plan
python scripts/source_ablation.py run
```

For the training-graph diagnostic alone use `python scripts/source_ablation.py rewiring`. Refresh the LaTeX and CSV files in `outputs/pipeline/tables/` at any point with `python scripts/source_ablation.py tables`. See [the study settings and subset commands](docs/pipeline.md#source-ablation-and-rewiring-tables) for seed selection and reuse of existing C4 results.

## Grid end to end

Run from the repository root. For a new Python 3.11 environment, install the package once with `python -m pip install -e .`.

### Run seeds 101–105 with both flows

Paste this loop into Bash or Git Bash. It prepares Grid once and shares each seed’s C4 sources and curvature MLP between the two flows. The loop stops if a command fails.

```bash
(
  set -e
  python scripts/prepare_dataset.py --dataset grid

  for seed in 101 102 103 104 105; do
    python scripts/construct_sources.py --dataset grid --seed "$seed"

    for flow in discrete continuous; do
      python scripts/train_model.py --dataset grid --seed "$seed" --flow "$flow"
      python scripts/generate_evaluate.py --dataset grid --seed "$seed" --flow "$flow"
    done
  done
)
```

The [pipeline defaults](configs/pipeline/) give 10 fits of 100 epochs each, with 1,024 samples per fit and 10,240 samples in total.

The default checkpoint and sample paths are

- `outputs/pipeline/models/grid/C4/seed<SEED>/<FLOW>/best.pt`
- `outputs/pipeline/samples/grid/C4/seed<SEED>/<FLOW>/test-<HASH>/samples.npz`
- `outputs/pipeline/samples/grid/C4/seed<SEED>/<FLOW>/test-<HASH>/metrics_test.json`

### Run one Grid seed step by step

These commands run just the seed 101 portion of the loop. Use them independently to run or resume individual stages.

```bash
python scripts/prepare_dataset.py --dataset grid
python scripts/construct_sources.py --dataset grid --seed 101

python scripts/train_model.py --dataset grid --seed 101 --flow discrete
python scripts/generate_evaluate.py --dataset grid --seed 101 --flow discrete

python scripts/train_model.py --dataset grid --seed 101 --flow continuous
python scripts/generate_evaluate.py --dataset grid --seed 101 --flow continuous
```

### Compare saved evaluations across seeds

Run the [evaluation collector](scripts/collect_evaluations.py) after generation. It reads the saved scores under `outputs/pipeline/samples` and prints one column per training seed. Each split and sampling configuration gets its own table.

```bash
python scripts/collect_evaluations.py --dataset grid --flow discrete --policy C4
python scripts/collect_evaluations.py --dataset grid --flow continuous --policy C4
```

Use `--split test` or `--split val` to select one split. Add `--csv` to save one full-precision row per evaluation, including separate `generated.*` and `source_only.*` metrics.

```bash
python scripts/collect_evaluations.py --dataset grid --flow continuous --policy C4 --split test --csv outputs/grid_C4_continuous.csv
python scripts/collect_evaluations.py --dataset qm9 --flow discrete --policy B2 --split test --csv outputs/qm9_B2_discrete.csv
```

If you changed the pipeline output directory, pass the same `--output PATH` here. The collector needs only the metrics JSON files in their original folders. It uses adjacent manifests when available to check the run identity and show the generation seed and solver settings.

### Visualize nine matched graphs

After generation, [visualize_samples.py](scripts/visualize_samples.py) saves one figure with three side-by-side 3×3 panels. From left to right they show the source graphs used for sampling, the training graphs that supplied their degree sequences, and the generated graphs. Compare the same cell across panels.

```bash
python scripts/visualize_samples.py --dataset grid --seed 101 --flow continuous --policy C4
python scripts/visualize_samples.py --dataset grid --seed 101 --flow discrete --policy C4
```

The default file is `graph_comparison.png` beside the selected `samples.npz`. Use `--save figures/grid.pdf` to set a PNG, PDF or SVG destination. If you used a custom pipeline root, pass the same `--output PATH`. For an existing environment missing Matplotlib, run `python -m pip install "matplotlib>=3.6,<4"`.

The script selects nine distinct draws reproducibly using the model seed. It keeps disconnected outputs and source copies. Training graphs can repeat when several draws use the same degree reference. Each caption gives the saved draw or training graph ID and the node and edge counts. Runs need at least nine samples.

The newest test archive takes priority, followed by validation if test draws are unavailable. Use `--split val` for validation or `--run test-<HASH>` with the exact folder name from the evaluation collector to select a specific run.

## DeFoG baseline

The [DeFoG wrapper](scripts/baselines/defog.py) uses the same datasets, connected splits, training budgets and evaluation metrics as the single-model pipeline. Set `DEFOG` to the extracted repository containing `src/graph_discrete_flow_model.py`. For example, in PowerShell with DeFoG beside this repository, run

```powershell
python -m pip install -e ".[defog]"
$env:DEFOG = (Resolve-Path ..\DeFoG).Path
python scripts/defog.py train --dataset grid --seed 101
python scripts/defog.py generate --dataset grid --seed 101
python scripts/defog.py evaluate --dataset grid --seed 101
python scripts/collect_evaluations.py --dataset grid --policy DEFOG --flow discrete
```

In Bash use `export DEFOG=/path/to/DeFoG`. Training prepares missing targets automatically. Evaluation reads the saved samples. See [DeFoG settings and outputs](docs/pipeline.md#defog-baseline) for YAML overrides, validation and the Python API.

## CatFlow baseline

The [CatFlow wrapper](scripts/baselines/catflow.py) shares the project datasets, sampling schedule and evaluation metrics. Set `CATFLOW` to the extracted directory containing `flow_matching.py` and `models/transformer.py`. Run these commands in PowerShell from the project root.

```powershell
python -m pip install -e ".[catflow]"
$env:CATFLOW = (Resolve-Path ..\VFM_CatFlow).Path
python scripts/catflow.py train --dataset grid --seed 101
python scripts/catflow.py generate --dataset grid --seed 101
python scripts/catflow.py evaluate --dataset grid --seed 101
python scripts/collect_evaluations.py --dataset grid --policy CATFLOW --flow continuous
```

In Bash use `export CATFLOW=/path/to/VFM_CatFlow`. See [CatFlow settings and outputs](docs/pipeline.md#catflow-baseline) for the Python API, molecular evaluation and [YAML defaults](configs/pipeline/catflow.yaml).

## Flowette baseline

The [Flowette wrapper](scripts/baselines/flowette.py) fits a source prior from the connected training split and uses the project's size schedule and evaluation metrics. Extract the archive and point `FLOWETTE` to the directory containing `fm_graphex/`. From the project root in PowerShell, run

```powershell
python -m pip install -e ".[flowette]"
$env:FLOWETTE = (Resolve-Path ..\Flowette).Path
python scripts/flowette.py train --dataset mutag --seed 101
python scripts/flowette.py generate --dataset mutag --seed 101
python scripts/flowette.py evaluate --dataset mutag --seed 101
python scripts/collect_evaluations.py --dataset mutag --policy FLOWETTE --flow continuous
```

In Bash use `export FLOWETTE=/path/to/Flowette`. See [Flowette priors and outputs](docs/pipeline.md#flowette-baseline) for dataset adaptations, a small test run and [YAML settings](configs/pipeline/flowette.yaml).

## Other datasets and experiments

Start with [one dataset and one model](docs/pipeline.md). Run the four scripts from the repository root. The example uses C4, discrete flow matching and seed 101. Omitting `--config` selects the same defaults.

```bash
python scripts/prepare_dataset.py --dataset community --config configs/pipeline/dataset.yaml
python scripts/construct_sources.py --dataset community --config configs/pipeline/construction.yaml
python scripts/train_model.py --dataset community --seed 101 --config configs/pipeline/train.yaml
python scripts/generate_evaluate.py --dataset community --seed 101 --config configs/pipeline/generation.yaml
```

Training uses measured curvature from the training targets for guided rewiring. Generation uses the saved degree-to-curvature MLP. Add `--flow continuous` to the training and generation commands to run a second flow on the same sources. The flag overrides the YAML setting for that command. The default output directory is `outputs/pipeline/`.

For the separate [532-fit publication study](docs/study.md), use `--study`. It compares C4 with continuous and discrete flow matching against EDGE and DiGress on eight unlabelled datasets. The QM9 appendix crosses B2 and C2 with both flows. Preview the matrix with `python scripts/study.py plan`. The [cluster launcher](docs/study.md#cluster-execution) uses the settings in [study.yaml](configs/paper/study.yaml).

The [earlier experiment and table guide](docs/paper.md) covers the previous three-seed results, diagnostics and attributed suite. The commands below reproduce the training diagnostics and fixed-degree validation comparison. Run them from the repository root after installing the dependencies.

```bash
python -m pip install -e ".[dev,poc]"
python scripts/paper_experiments.py diagnostics --download
python scripts/paper_experiments.py validation
python scripts/paper_experiments.py tables
```

Open `outputs/paper/tables/tables.md` for the measured rows. Each panel also has a CSV and a LaTeX file. [Tables 2 and 3(a)](docs/paper.md#three-seed-generation) use separate three-seed training runs. The original [Community-small workflow](#community-small-prepare-train-generate-and-evaluate) implements the alternative continuous binary model in Appendix F.

For the supervisor demonstration, start with the [single-seed POC](#single-seed-poc) and its [plan, results and metric definitions](docs/poc.md).

This project has been regenerated after the workspace files were deleted. See [docs/restoration.md](docs/restoration.md) for the recovery scope. The supplied proposal and sample repository are reference material; no sample archive scripts are executed or copied into the implementation.

## Structure

```text
src/af4_flow/
  curvature.py          exact AF4, including chorded four-cycles
  benchmarks.py         Appendix A datasets and grouped splits
  rewiring_diagnostics.py  training screens and degree coverage
  paper_metrics.py      paired structure and fixed validation error
  sources.py            connected HH, legal switches, AF4 batch search
  alignment.py          degree-restricted GW, hard rounding, AF4 refinement
  models.py             degree-only predictor and equivariant velocity
  categorical_data.py   packed labeled graphs, deterministic splits and provenance
  categorical_molecules.py  SMILES, atom and bond labels, raw validity checks
  categorical.py        training priors, source controls and paired GW/FGW
  flows.py              continuous velocity and discrete categorical samplers
  categorical_pipeline.py   frozen predictor, flow fitting and checkpoint sampling
  categorical_evaluation.py structural and categorical scores
  orbits.py             exact graphlet orbit means through four nodes
  poc_metrics.py        paired SBM and QM9 evaluation for the demonstration
  poc_report.py         standalone panel report and numeric comparison
  profiling.py          runtime and memory checks through 250 nodes
  data.py               numeric storage, exact targets, frozen graph splits
  molecules.py          GDSS QM9 and ZINC250k heavy-atom graph preparation
  pipeline.py           training, target-free generation and diagnostics
  evaluation.py         MMD, connectedness, uniqueness, novelty, degree checks
  config.py             YAML inheritance, hashes and manifests
  cli.py                shared command line argument parsing
configs/
  base.yaml             shared initial settings
  smoke.yaml            two-epoch CPU check
  datasets/             Community-small, Ego-small, QM9, ZINC250k, SBM, regular
  experiments/          source, alignment and teacher-forcing ablations
  suite.yaml            36 configuration/seed combinations
  suites/smoke.yaml     small two-seed launcher check
  categorical/          four SBM sizes, three molecular datasets, pilot and main suites
  poc/                  one seed and 200 flow epochs each on SBM-50 and QM9
scripts/
  run_af4_flow.py        direct preparation/training/generation/evaluation entrypoint
  run_poc.py            prepare, fit, generate, evaluate and report both POC runs
  paper_experiments.py  prepare benchmarks, run experiments and score saved fits
  paper_tables.py       export Tables 1–6 from measured results
  rebuild_inputs.py     rebuild deleted numeric benchmark import files
  run_experiments.py    read-only plan by default; --execute launches
  summarize_results.py per-run CSV and seed-level mean/std
  audit_categorical_data.py  training graph motifs and AF4 sensitivity
  select_flow.py         paired validation selection and comparison table
tests/                  invariants, models, storage and integration checks
docs/                   method mapping, protocol and restoration notes
data/processed/         numeric import files (ignored)
data/af4/               prepared AF4 datasets (ignored)
outputs/af4/            independent runs and generation artifacts (ignored)
```

## Environment (Linux)

Use Bash and Python 3.9 or newer. **Run every command from the project root**, the directory containing `pyproject.toml`, `configs/` and `src/`. All paths below are relative to that directory.

Commands call Python script files directly, such as `.venv/bin/python scripts/run_af4_flow.py train ...`. They use the virtual environment's interpreter without shared environment variables or environment activation. The entry script loads the local source package automatically. Each stage can be run in a separate terminal opened at the project root once its input files exist.

### 1. Install dependencies

If you already have an active environment for this project, skip creating a new one and use `python` in place of `.venv/bin/python` throughout this guide.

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

## Single-seed POC

Run these Linux commands from the project root after creating `.venv` above. Use Python 3.11 to match the demonstrated environment. The [protocol and measured results](docs/poc.md) cover both datasets.

1. Install the molecular evaluation packages alongside the model.

```bash
.venv/bin/python -m pip install -e ".[poc]"
```

2. Preview the two fits without starting training.

```bash
.venv/bin/python scripts/run_poc.py
```

3. Run the complete experiment. This command prepares missing archives and fetches missing checksum-verified QM9 inputs. Omit `--download` when working offline with local data.

```bash
.venv/bin/python scripts/run_poc.py --execute --download
```

The runner fits the B2 continuous model with seed 7 for 200 flow epochs on each training subset. It evaluates 200 SBM-50 draws and 1,000 QM9 draws against validation graphs. Open `outputs/poc/panel.html` in a browser. The paired scores are in `outputs/poc/metrics.csv`, with per-draw molecular outcomes in `outputs/poc/qm9/molecules.csv`.

Repeating the command verifies existing checkpoints and samples, then recomputes the scores and report. To continue a stopped training job from its last completed epoch, run

```bash
.venv/bin/python scripts/run_poc.py --execute --download --resume
```

To train from scratch while retaining the original run, use a fresh output directory.

```bash
.venv/bin/python scripts/run_poc.py --execute --download --output-root outputs/poc_repeat
```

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

The report compares both generated graphs and their paired source-only graphs with the validation population. It includes degree, clustering, spectral and AF4 histogram MMD, connectedness, uniqueness, novelty and conditioned degree errors. This binary workflow leaves orbit MMD unset. The [SBM-50 POC](#single-seed-poc) includes exact orbit MMD.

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

## Prepare QM9 and ZINC250k

This section prepares the original binary datasets. For atom and bond labels, use [categorical graphs](#categorical-graphs).

Run these commands from the project root. Install the project with the RDKit extra once.

```bash
.venv/bin/python -m pip install -e ".[molecules]"
```

If Community-small already runs in your active environment, you can install just RDKit instead. The direct scripts load the project from `src/`.

```bash
python -m pip install "rdkit>=2023.9"
```

Each command fetches its missing [GDSS files](https://github.com/harryjo97/GDSS/tree/24cc490e0c5b39cbd265fda33ab2bc8b528d4454/data), verifies SHA-256 checksums, freezes the splits and computes exact AF4 profiles in one step.

```bash
.venv/bin/python scripts/run_af4_flow.py prepare --config configs/datasets/qm9.yaml --download

.venv/bin/python scripts/run_af4_flow.py prepare --config configs/datasets/zinc.yaml --download
```

| Dataset | Graphs | Train | Validation | Test | Ready for training |
| --- | ---: | ---: | ---: | ---: | --- |
| QM9 | 133,882 | 119,800 | 1,000 | 13,082 | `data/af4/qm9.npz` |
| ZINC250k | 249,455 | 223,568 | 1,000 | 24,887 | `data/af4/zinc.npz` |

The original dataset configs preserve **heavy-atom topology only**. Every bond becomes one undirected binary edge. Atom types, bond orders, charges and stereochemistry are omitted. Molecules with identical topologies remain separate rows and can occur in different splits. Graph novelty and uniqueness here refer to topology.

The GDSS QM9 CSV includes three single-heavy-atom molecules (rows 0, 1 and 2). They have no edge for AF4 and are excluded. All ZINC250k rows are retained. The original GDSS test IDs stay fixed. For each dataset, a seeded permutation (42) selects 1,000 validation rows from the remaining pool. This is a project validation split.

The commands cache raw inputs in `data/raw/gdss/`. With those files present, omit `--download` to work offline. For another local directory, see the [offline commands and row mapping](scripts/README.md#qm9-and-zinc250k). Existing prepared datasets are protected unless you pass `--overwrite`. The same dataset configs can be passed to `train` with a fresh run directory. Full training repeats AF4 search and GW alignment for every graph each epoch, so budget accordingly.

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

## Categorical graphs

See [local validation results and resource estimates](docs/categorical-validation.md) for the data checks, sampled curvature signal and limits of the short runs.

All commands below run independently from the project root in Linux after their inputs exist. Use the virtual environment from [installation](#1-install-dependencies). The molecular datasets require RDKit. See [the model and experiment protocol](docs/categorical.md) for the equations, ablations and interpretation of the results.

### 1. Check both flows

```bash
.venv/bin/python -m pip install -e ".[dev,molecules]"
.venv/bin/pytest -q
.venv/bin/python scripts/run_af4_flow.py smoke --config configs/categorical/smoke.yaml
.venv/bin/python scripts/run_af4_flow.py smoke --config configs/categorical/smoke_discrete.yaml
```

The first smoke run uses a continuous flow with AF4 and GW. The second uses a discrete flow with category-aware AF4 and FGW. Each creates its own 50-node data, trains on CPU, generates five samples and prints the path to `metrics_val.json`. These checks establish that the pipeline runs.

### 2. Prepare the seven datasets

Run each preparation command once. If a prepared archive already exists, reuse it. To rebuild one intentionally, supply `--overwrite` and start new runs. Downloads are checksum-verified. Use `--input` for an existing raw file with its corresponding split file alongside it.

```bash
.venv/bin/python scripts/run_af4_flow.py prepare --config configs/categorical/datasets/sbm_50.yaml
.venv/bin/python scripts/run_af4_flow.py prepare --config configs/categorical/datasets/sbm_100.yaml
.venv/bin/python scripts/run_af4_flow.py prepare --config configs/categorical/datasets/sbm_150.yaml
.venv/bin/python scripts/run_af4_flow.py prepare --config configs/categorical/datasets/sbm_250.yaml
.venv/bin/python scripts/run_af4_flow.py prepare --config configs/categorical/datasets/peptides.yaml --download
.venv/bin/python scripts/run_af4_flow.py prepare --config configs/categorical/datasets/qm9.yaml --download
.venv/bin/python scripts/run_af4_flow.py prepare --config configs/categorical/datasets/zinc.yaml --download
```

Only SBM-100 and Peptides are needed for the pilot. The packed archives live in `data/af4/categorical/`. The synthetic datasets have 1,000 graphs per size. The Peptides archive retains all 15,535 records. After removing hydrogen nodes, 15,376 graphs are connected and eligible for the study.

### 3. Check curvature variation and cost

```bash
.venv/bin/python scripts/audit_categorical_data.py --config configs/categorical/datasets/peptides.yaml --output outputs/categorical/audit_peptides.json
.venv/bin/python scripts/audit_categorical_data.py --config configs/categorical/datasets/sbm_250.yaml --output outputs/categorical/audit_sbm_250.json
.venv/bin/python scripts/run_af4_flow.py profile --config configs/categorical/profile.yaml --run-dir outputs/categorical/profile
```

Inspect the single-switch AF4 differences and the time per training example before committing to the suite. Profiling builds synthetic fixtures at four sizes and includes Peptides when prepared. It records CPU process peak memory, CUDA allocations when available, stage timings and the actual number of sampling calls.

### 4. Train and sample a single model

This optional example uses A1 with continuous flow on SBM-50. Change the `categorical.flow` and `categorical.variant` settings in a separate YAML to run another combination. Use new output directories for each run.

```bash
.venv/bin/python scripts/run_af4_flow.py train --config configs/categorical/datasets/sbm_50.yaml --run-dir outputs/categorical/sbm50_a1/train
.venv/bin/python scripts/run_af4_flow.py generate --checkpoint outputs/categorical/sbm50_a1/train/best.pt --output-dir outputs/categorical/sbm50_a1/generation --count 100 --seed 10007
.venv/bin/python scripts/run_af4_flow.py evaluate --dataset data/af4/categorical/sbm_50.npz --samples outputs/categorical/sbm50_a1/generation/samples.npz --split val
.venv/bin/python scripts/run_af4_flow.py diagnose --dataset data/af4/categorical/sbm_50.npz --checkpoint outputs/categorical/sbm50_a1/train/best.pt --output outputs/categorical/sbm50_a1/diagnostics_val.json
```

The checkpoint includes the training degree bank, fitted priors, vocabularies and both networks. Generation only reads the checkpoint. To resume an interrupted categorical fit at its last completed epoch, repeat the training command with `--resume` and the original config.

### 5. Compare both flow frameworks

The first command previews the 24 jobs. The second fits them. The pilot uses 128 training and 32 validation graphs per dataset, A1 and B2, three seeds, five flow epochs, 32 generations and 32 network calls per sample. The selector gives structure and categorical quality 50% each. It requires matching initial graphs, training pairs and budgets.

```bash
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/pilot.yaml --output-root outputs/categorical/pilot
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/pilot.yaml --output-root outputs/categorical/pilot --execute
.venv/bin/python scripts/summarize_results.py --output-root outputs/categorical/pilot --split val
.venv/bin/python scripts/select_flow.py --suite configs/categorical/pilot.yaml --root outputs/categorical/pilot --output outputs/categorical/selection.json
```

Inspect `selection.json` and `selection.comparisons.csv`. Keep the resolved pilot settings fixed for the main study. A tied validation score uses median sampling time at the same evaluation budget. A tie on both measures leaves the selection unresolved.

### 6. Run the selected flow and score saved samples

The main suite runs **126 full fits** with the supplied defaults. Review the dry run and cost report before adding `--execute`. Each job uses its own directory. For an interrupted job, repeat the suite execution command with `--resume-run` followed by the exact run ID shown in the preview.

```bash
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/main.yaml --selection outputs/categorical/selection.json --output-root outputs/categorical/main
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/main.yaml --selection outputs/categorical/selection.json --output-root outputs/categorical/main --execute
.venv/bin/python scripts/summarize_results.py --output-root outputs/categorical/main --split val
```

After fixing the protocol, evaluate the existing samples against the test references once. The runner checks file hashes before scoring. It leaves the trained weights and generated graphs unchanged.

```bash
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/main.yaml --selection outputs/categorical/selection.json --output-root outputs/categorical/main --score-existing --split test
.venv/bin/python scripts/summarize_results.py --output-root outputs/categorical/main --split test
```

Read `summary_test/runs.csv`, `aggregate.csv`, `paired_differences.csv`, `missing_runs.csv` and `missing_pairs.csv` under the main output directory. Use a fresh `--destination` for subsequent summaries.

## Research scope

- Source construction preserves exact labelled degrees. The degree-compatible mathematical training bridge preserves weighted row sums. The learned ODE and threshold decoder can change final degrees; output degree errors are measured.
- The profile predictor is a degree-only DeepSets encoder with a variable-length sorted quantile-query head. The velocity backbone is compact dense message passing. These and the optimizer settings are initial implementation choices for validation.
- GW is an unregularized local conditional-gradient solver with degree-block Hungarian assignment, seeded starts and hard rounding. Soft and hard errors are recorded separately.
- Compare MMD values only when descriptors, kernels, bandwidths and estimators match. The POC computes orbit MMD using mean node counts for 15 orbits. Nearest-training similarity measures agreement between degree histograms.
- The original workflow recomputes AF4. The categorical workflow uses exact sparse switch updates, cached target distances, chunked pair scoring and epoch checkpoints. External model baselines remain future work.
- Full multi-seed benchmark experiments and scientific conclusions remain to be produced. Smoke runs only verify execution and invariants.

