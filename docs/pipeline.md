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
