# Run one graph generation experiment

Use Python 3.11 and run the commands from the repository root. Install the package with `python -m pip install -e ".[dev]"`. For molecules use `python -m pip install -e ".[dev,poc]"`. The single-model commands run without the external baselines.

## Four commands

```bash
python scripts/prepare_dataset.py --dataset community --config configs/pipeline/dataset.yaml
python scripts/construct_sources.py --dataset community --config configs/pipeline/construction.yaml
python scripts/train_model.py --dataset community --seed 101 --config configs/pipeline/train.yaml
python scripts/generate_evaluate.py --dataset community --seed 101 --config configs/pipeline/generation.yaml
```

Each `--config` is optional. A partial YAML file overrides the stage defaults. To change the output folder, supply the same `--output PATH` to all four commands. Stages 2–4 accept `--device cpu`, `--device cuda` or `--device cuda:N`. The default selects an available GPU or CPU.

### 1. Prepare targets

The [dataset config](../configs/pipeline/dataset.yaml) uses a local archive when one is available. It copies the verified graphs and preserves the split IDs under the output folder. To prepare from raw inputs instead, set `reuse_archive: false` and optionally set `dataset.input`. Use `--download` for missing downloadable inputs. You can also set `archive` to an existing AF4 categorical archive with matching dataset metadata. The script checks graph integrity and split coverage.

Unlabelled choices are `ego`, `grid`, `collab`, `imdb_binary`, `community`, `planar`, `mutag` and `proteins`. The prepared benchmark definitions fix their generators and splits. Attributed choices include `qm9`, `zinc`, `peptides` and the four categorical SBM sizes. Settings under `dataset` can override the attributed dataset definition.

### 2. Construct sources and fit the curvature MLP

Choose `policy` in [construction.yaml](../configs/pipeline/construction.yaml), [train.yaml](../configs/pipeline/train.yaml) and [generation.yaml](../configs/pipeline/generation.yaml). Use the same value in each file.

| Unlabelled policy | Training source construction |
|---|---|
| HH | Randomized connected Havel–Hakimi graph |
| random | Random legal degree-preserving switches |
| CF | Rewire toward the target Forman curvature profile |
| C3 | Include triangle contributions |
| C4 (default) | Include triangle and four-cycle contributions |

For each connected training graph the script starts with its degrees. The guided policies compare candidate graphs with the **measured, sorted target profile**. HH and random do not use the profile to choose edges. The script also fits a degree-to-curvature MLP using training targets only. This frozen MLP estimates a profile for a fresh degree request during generation. HH and random use C4 profiles for diagnostics.

For attributed graphs set `attributed_policy` to `B2` (default, AF4 plus category mixing) or `C2` (mixing only). These share the same attributed alignment rule.

Set `seed` in the construction config or supply `--seed` to stage 2. Use that same seed for stages 3 and 4. The default is 101. The MLP width, epochs, learning rate and batch size are independent of the flow settings.

By default stage 2 saves one source per training graph. Set `sources_per_graph` to create multiple independently seeded banks. Stage 3 cycles through the banks by epoch. Each NPZ stores the ordered training indices, graph sizes, node labels, flattened upper triangles of typed edges, profile errors and a sample of construction diagnostics.

### 3. Match graphs and train the flow

The trainer loads the saved graphs and frozen MLP. It performs degree-constrained Gromov–Wasserstein matching, then permutes targets into source node order. Attributed variants use fused GW with node-category costs. The training log includes sampled permutations and alignment diagnostics.

Use the same `--flow continuous` or `--flow discrete` flag for training and generation. The flag overrides the YAML choice for that command. If omitted, each script uses its YAML setting, which defaults to discrete. Both flows can reuse the same stage 2 files.

For example, after preparing Grid and constructing its sources for seed 101, run continuous flow matching with these commands.

```bash
python scripts/train_model.py --dataset grid --seed 101 --flow continuous
python scripts/generate_evaluate.py --dataset grid --seed 101 --flow continuous
```

Train each flow once before generating with it. The standalone defaults are 100 epochs for unlabelled graphs and 200 for attributed graphs. To change the training duration, override `training.epochs`. Rerun an interrupted fit with the same settings and device to resume at the last saved epoch.

### 4. Generate and evaluate

Generation verifies the dataset, seed, policy, flow, model and MLP identities. It checks that the frozen MLP in the flow checkpoint has exactly the same tensors as the estimator saved in stage 2. A missing or inconsistent artifact stops the run. No training or graph matching takes place here.

The sampler draws degree sequences from the training bank and predicts their curvature profiles. Reference graphs enter only during scoring. The defaults are 1,024 unlabelled graphs or 10,000 attributed graphs and 32 network evaluations per sample. The discrete sampler uses categorical transitions and the continuous sampler uses Euler steps. Set `generation.count`, `generation.steps` or `generation.seed` to change sampling independently of the model seed. Use `split: val` for development and `split: test` for final metrics.

For continuous flow on unlabelled graphs, each Euler step projects the two edge values onto the probability simplex. For an updated pair `(absent, present)`, set `p = clip((1 + present - absent) / 2, 0, 1)` and feed `(1 - p, p)` into the next step. Heun also projects its intermediate prediction before evaluating the corrector. Node features remain fixed. This bounds the adjacency used in message passing without forcing a particular degree sequence or adding network calls.

If an earlier run stopped with `Nonfinite flow sample`, rerun stage 4 with the same checkpoint. The manifest records `generation.edge_projection: binary_simplex_v1` and the standalone script uses a separate sample folder. Regenerate all continuous unlabelled runs being compared with this solver. Invalid checkpoint tensors or nonfinite predictions stop generation. The error identifies the tensor or the affected draw, including the integration step for invalid edge updates.

The script first saves the draws, then scores source and generated graphs. Structural metrics include degree, clustering, spectral and orbit MMD, connectivity and size error. The QM9 test run also reports validity, radical-free validity, uniqueness, novelty, NSPDK and FCD. The molecular validation shortcut reports the two validity rates. Repeating stage 4 with the same settings verifies the existing samples and recomputes the metrics.

## Source ablation and rewiring tables

[source_ablation.py](../scripts/source_ablation.py) uses the same four stages for Ego, Grid, Community, Planar, COLLAB, IMDB-BINARY, MUTAG and PROTEINS. Run these commands from the repository root.

```bash
python scripts/source_ablation.py plan
python scripts/source_ablation.py run
```

`plan` counts missing evaluations without preparing data or fitting models. `run` does the full study, including the rewiring diagnostic and both table exports. Rerun with the same settings to resume interrupted stages and skip completed evaluations. Use `--download` if raw benchmark inputs are missing. The default output directory is `outputs/pipeline`.

Each policy (HH, random, CF, C3, C4) uses seeds 101–105. The discrete and continuous flows share each policy and seed's source bank and curvature estimator. With the pipeline defaults each fit runs for 100 epochs and generates 1,024 graphs in 32 steps using the training seed plus 10,000. Local scores are checked against the requested settings, connected test split and saved model metadata. Within each dataset and seed, the degree draws and initial HH graphs must agree across local results.

By default the driver reads complete C4 columns from `data/experiments/<dataset>.txt` where available. It checks the reported run, sampler, seeds, budget and split counts. These logs contain rounded scores and omit training settings and HH hashes. With all eight logs available, 80 of the 400 evaluations are supplied, leaving 320 fits. A local score takes precedence for its entire five-seed cell. Partial local cells are completed from local runs. To compute all results locally, add `--no-logs` to each command.

### Run a subset or refresh tables

```bash
python scripts/source_ablation.py run --dataset grid --policy HH Random CF C3 --seed 101 --device cuda
python scripts/source_ablation.py run --dataset community mutag --flow discrete
python scripts/source_ablation.py rewiring
python scripts/source_ablation.py tables
```

The dataset, policy, seed and flow filters limit scheduled work. Tables always cover all eight datasets and both flows. Use disjoint dataset or seed ranges to split jobs between workers. For shorter checks, use a separate `--output` and pass partial YAML files with `--construction-config`, `--train-config` and `--generation-config`. Repeat those flags when refreshing the tables. Custom configs disable log reuse. Keep the test split, automatic solver and default sampling seed rule.

`rewiring` runs the existing training-only screen without fitting flows. Seed 7 selects up to 64 connected training graphs per dataset. Each initial HH graph gets one batch of up to eight legal switches in 256 attempts. Legal counts nonempty batches. Varied counts batches with distinct C4 profiles. Each tie column counts batches where two proposals agree under that column's profile and differ under C4. Oracle gain counts batches containing a proposal closer than HH to the true C4 profile in squared error. Each event is counted at most once per graph.

`tables` only reads saved results and exports the following files under `<output>/tables/`.

| Files | Contents |
|---|---|
| `source_rows.tex`, `source.csv` | Mean of the five test `generated.avg_mmd` scores for each policy, discrete then continuous. Incomplete cells use `--` in LaTeX and an empty CSV field. |
| `rewiring_rows.tex`, `rewiring.csv` | Integer counts for N, Legal, Varied, Tie CF, Tie C3 and Oracle gain. |
| `ablation_runs.csv` | One row per available observation, with its dataset, flow, policy, seed, score and source path. |

Put the two TeX files in the directory used by your manuscript's `\inputrows` macro. Replace the first table's data rows with `\inputrows{source_rows}` and keep `\inputrows{rewiring_rows}` in the second. Each file includes the separator after Planar. Keep the existing headers, top and bottom rules, and the rule below the header.

## DeFoG baseline

Run from the repository root with Python 3.11. Install the wrapper dependencies with `python -m pip install -e ".[defog]"`. For molecular evaluation use `python -m pip install -e ".[defog,poc]"`. Extract DeFoG once and point `DEFOG` at the directory containing `src/graph_discrete_flow_model.py`. In PowerShell, for example, use `$env:DEFOG = 'E:\git\ANU\DeFoG'`.

```bash
export DEFOG=/path/to/DeFoG
python scripts/defog.py train --dataset grid --seed 101
python scripts/defog.py generate --dataset grid --seed 101
python scripts/defog.py evaluate --dataset grid --seed 101
```

Training reuses the target archive prepared in stage 1 or prepares it with the usual defaults. Use `--download` for missing downloadable inputs or run stage 1 first with a custom dataset config. DeFoG uses the connected training rows directly and learns the node and edge marginals from these rows. It uses the upstream transformer, training loss, AdamW optimizer and discrete sampler. Graphs retain their original node and edge vocabularies. The wrapper uses generic graph features for all datasets, including molecules.

The [wrapper config](../configs/pipeline/defog.yaml) follows the pipeline's `model`, `training`, `generation` and `attributed` sections. Supply a partial YAML file with `--config PATH`. All commands accept `--output PATH` and default to `outputs/pipeline`. Training and generation accept `--device auto`, `cpu`, `cuda` or `cuda:N`. Lower the batch sizes for large graphs because the transformer uses dense edge tensors.

For a quick check, save this as `check.yaml` and add `--config check.yaml --output outputs/defog-check` to each command.

```yaml
training: {epochs: 1, batch_size: 4}
generation: {count: 8, steps: 4}
```

Repeating training resumes from the last completed epoch or checks the finished fit. Use a fresh output directory when changing training settings for the same dataset and seed. Generation restores the final epoch and saved model settings. It samples sizes from the same training rows as the other baselines, using the training seed plus 10,000 unless `generation.seed` is set. DeFoG receives only the requested sizes. It has no AF4 sources or degree conditions.

Pass the same sampling settings to generation and evaluation. Both default to test. Add `--split val` to both for validation. Evaluation checks the dataset, checkpoint and samples and works without the DeFoG checkout. The report contains generated-graph metrics, including the same molecular scoring rules for QM9 and ZINC. Compare seeds with `python scripts/collect_evaluations.py --dataset grid --policy DEFOG --flow discrete`.

```text
outputs/pipeline/
  data/grid/targets.npz
  models/grid/DEFOG/seed101/discrete/
    progress.pt
    epoch_100.pt
    manifest.json
    trained.json
  samples/grid/DEFOG/seed101/discrete/test-<sampling-settings-hash>/
    samples.npz
    manifest.json
    metrics_test.json
```

The same stages are available from Python in the repository root. Each returns the path to its output.

```python
from scripts.baselines.defog import DeFoGWrapper

model = DeFoGWrapper("grid", seed=101)
checkpoint = model.train()
samples = model.generate()
metrics = model.evaluate()
```

## CatFlow baseline

Run from the repository root. Install the graph dependencies with `python -m pip install -e ".[catflow]"`. Use `python -m pip install -e ".[catflow,poc]"` for molecular scoring. CatFlow imports TorchVision and RDKit even on unlabelled datasets. Use a TorchVision build matching your PyTorch installation.

Set `CATFLOW` to the extracted directory containing `flow_matching.py`, `utils.py`, `structural.py` and `models/transformer.py`. In PowerShell use `$env:CATFLOW = 'E:\git\ANU\VFM_CatFlow'`. In Bash the complete workflow is

```bash
export CATFLOW=/path/to/VFM_CatFlow
python scripts/catflow.py train --dataset grid --seed 101
python scripts/catflow.py generate --dataset grid --seed 101
python scripts/catflow.py evaluate --dataset grid --seed 101
python scripts/collect_evaluations.py --dataset grid --policy CATFLOW --flow continuous
```

Training prepares missing targets with the pipeline defaults. For custom data, run stage 1 first with the same `--output PATH`. Only connected training rows supply examples and generation sizes. CatFlow uses its Gaussian source, so it skips AF4 source construction. The wrapper uses CatFlow's graph transformer and conditional velocity with the categorical endpoint loss from `train_graph_epoch`. The project training loop runs AdamW at a fixed learning rate, resumes interrupted fits and saves the final epoch for generation.

CatFlow integrates a continuous ODE before decoding categorical labels. The wrapper uses the upstream `ODEFuncGraph` and fixed-step Euler path with the project's network evaluation budget. Each batch is padded to its largest graph. Decoding keeps the requested sizes, original node and edge vocabularies, isolated nodes and disconnected samples. The project scores the saved draws, including molecular metrics for QM9 and ZINC. Evaluation works without `CATFLOW`.

The [CatFlow config](../configs/pipeline/catflow.yaml) defaults to 100 epochs and 1,024 draws for unlabelled graphs, 200 epochs and 10,000 draws for attributed graphs, and 32 steps for both. The sampling seed defaults to the training seed plus 10,000. Pass a partial file with `--config PATH` to override these settings. Reduce `training.batch_size` and `generation.batch_size` for large graphs. Use `--split val` on both generation and evaluation for validation. Reuse the same output root and sampling settings to score existing samples.

```text
outputs/pipeline/
  data/grid/targets.npz
  models/grid/CATFLOW/seed101/continuous/
    progress.pt
    epoch_100.pt
    manifest.json
    trained.json
  samples/grid/CATFLOW/seed101/continuous/test-<sampling-settings-hash>/
    samples.npz
    manifest.json
    metrics_test.json
```

In Python each stage returns the path to its output.

```python
from scripts.baselines.catflow import CatFlowWrapper

model = CatFlowWrapper("grid", seed=101)
checkpoint = model.train()
samples = model.generate()
metrics = model.evaluate()
```

## Flowette baseline

Extract Flowette once. Set `FLOWETTE` to the directory containing `fm_graphex/models/velocity_field.py`. In Bash use `export FLOWETTE=/path/to/Flowette`. In PowerShell, run the following from the project root with Python 3.11. Use `python -m pip install -e ".[flowette,poc]"` for the full molecular evaluation dependencies.

```powershell
python -m pip install -e ".[flowette]"
$env:FLOWETTE = 'E:\git\ANU\Flowette'
python scripts/flowette.py train --dataset mutag --seed 101
python scripts/flowette.py generate --dataset mutag --seed 101
python scripts/flowette.py evaluate --dataset mutag --seed 101
python scripts/collect_evaluations.py --dataset mutag --policy FLOWETTE --flow continuous
```

Training uses the project's `targets.npz` and prepares missing archives with the normal pipeline defaults. Use `--download` for missing downloadable inputs or run stage 1 first for custom datasets. The wrapper builds the source prior itself. It reads no upstream split, cycle file or pretrained checkpoint.

### Source priors

The [Flowette YAML](../configs/pipeline/flowette.yaml) selects `model.prior: auto`. Only connected training rows contribute to the prior, encoder and flow. The wrapper runs the supplied Flowette model with these dataset adaptations. Report the selected prior alongside the baseline results.

| Project datasets | Prior | Construction |
| --- | --- | --- |
| `ego` | `ego` | Flowette's Ego graphon, cycles estimated from training graphs and star attachments |
| `community`, `sbm_*` | `sbm` | Flowette's fitted stochastic block mixture. Training matches the estimated block count of each target. Generation samples the fitted mixture. |
| `mutag`, `qm9`, `zinc`, `peptides` | `rings` | Flowette's sparsified constant graphon fitted to training density, with cycle counts sampled at the nearest available training size. MUTAG uses a minimum cycle basis. Larger molecular datasets use a cycle basis. |
| `collab`, `imdb_binary` | `hub` | A project prior with one hub and cliques fitted to the residual density after removing the highest-degree vertex |
| `grid`, `grid_55`, `planar`, `proteins`, `proteins_full` | `sparse` | A project block prior using the training mean degree and Flowette's component repair. The prior does not enforce lattice structure or planarity. |

Override `model.prior` to compare source families. By default the topology fit uses up to 256 seeded examples and encoder pretraining uses up to 2,000. Set `model.prior_limit` or `training.encoder_limit` to `null` to remove the respective cap. The flow, label counts and edge-count distributions use the full connected training split. Training pretrains a GIN encoder, freezes it, then runs Flowette's fused Gromov–Wasserstein alignment, equal-size assignment and flow-matching loss. The prior and encoder are saved with the velocity field. Repeating the training command resumes from the last completed epoch, including the checkpoint immediately after pretraining. Use a fresh `--output` when changing training settings.

Generation uses the saved model settings, samples sizes from the training split and integrates Flowette's velocity field with Euler steps. The seed defaults to the training seed plus 10,000. The edge target for each size comes from the training counts using `generation.edge_budget` (`sample`, `mean` or `median`). Flowette's threshold keeps tied edges, so the result can exceed that target.

MUTAG is unlabelled in this project. For attributed archives the wrapper keeps the project's node and edge IDs. Molecular node labels include charge and hydrogen count. The molecular loss and optional `generation.prune_valence` use maximum observed heavy-bond orders per label. The wrapper retains every draw, including disconnected graphs and invalid molecules, so the project scorer can account for failures. These choices differ from the standalone molecule decoder and its filtering.

### Running and checking a fit

Defaults are 100 epochs and 1,024 draws for unlabelled graphs, 200 epochs and 10,000 draws for attributed graphs, and 32 integration steps for both. Online graph matching and dense edge tensors are costly on large graphs. Lower `training.batch_size` if memory is limited. For a quick CPU check, save this partial config as `quick.yaml` and add `--device cpu --config quick.yaml --output outputs/flowette-quick` to all three stage commands.

```yaml
model: {hidden: 8, layers: 1, encoder_hidden: 8, encoder_dim: 4, encoder_layers: 1}
training: {epochs: 1, batch_size: 4, encoder_epochs: 1, encoder_limit: 32}
generation: {count: 8, steps: 2}
```

Use the same output root and generation settings for evaluation. Use `--split val` for both generation and evaluation to score validation draws. Evaluation reads the saved graphs and works without `FLOWETTE`. The structural score is `generated.avg_mmd` in the metrics JSON. For the default MUTAG example the main files are

```text
outputs/pipeline/
  data/mutag/targets.npz
  models/mutag/FLOWETTE/seed101/continuous/
    progress.pt
    epoch_100.pt
    manifest.json
    trained.json
  samples/mutag/FLOWETTE/seed101/continuous/test-<sampling-settings-hash>/
    samples.npz
    manifest.json
    metrics_test.json
```

The same stages are available from Python.

```python
from scripts.baselines.flowette import FlowetteWrapper

model = FlowetteWrapper("mutag", seed=101)
checkpoint = model.train()
samples = model.generate()
metrics = model.evaluate()
```

## Output files

For Community, C4, seed 101 and discrete flow, the default output is organized as follows.

```text
outputs/pipeline/
  data/community/
    targets.npz
    prepared.json
    sources/C4/seed101/
      construction.json
      manifest.json
      epoch_1.npz
  models/community/C4/seed101/
    curvature_mlp.pt
    discrete/
      config.yaml
      training_pairs.jsonl
      history.csv
      best.pt
      trained.json
  samples/community/C4/seed101/discrete/test-<sampling-settings-hash>/
    samples.npz
    manifest.json
    metrics_test.json
```

A changed policy or seed selects a different source directory. A changed flow selects a different checkpoint. Use a fresh output directory when changing the dataset, construction settings or training hyperparameters for an existing identity.

Use the separate [publication workflow](study.md) with `--study` to schedule all 532 fits, select common validation checkpoints, run size sensitivity and export the comparison tables.
