# Publication experiments for AF4

For a single policy, seed and flow, see [the standalone commands](pipeline.md). The commands below use `--study` for the publication matrix. New studies use measured training-target profiles during guided rewiring and the frozen curvature MLP at inference. Earlier `outputs/study-v2` manifests retain their original prediction-guided construction.

The [study configuration](../configs/paper/study.yaml) sets the policies, seeds, epoch candidates, evaluation budgets and external models. The [unlabelled](../configs/paper/unlabelled.yaml) and [QM9](../configs/paper/qm9.yaml) files supply shared model settings. Work from the repository root. Use `outputs/study-target` for the full experiment. The [original 406-fit design](../configs/paper/study_v1.yaml) and results under `outputs/study` remain available through `python scripts/study.py --root outputs/study status`.

## Fit budget

| Comparison | Datasets | Validation fits | Reporting fits |
|---|---:|---:|---:|
| Discrete HH, random, CF, C3 and C4 | 8 | 80 | 200 |
| Continuous C3 and C4 | 8 | 32 | 80 |
| EDGE | 8 | 16 | 40 |
| DiGress | 8 | 16 | 40 |
| QM9 B2 and C2 with both flows | 1 | 8 | 20 |
| **Total** | | **152** | **380** |

A fit is one training trajectory. Three validation checkpoints share that trajectory. The size study reuses the selected models. Short profiling jobs and shared predictors are outside the 532 fits. The two retrained external baselines are EDGE and DiGress. A verified CurvDiff implementation was unavailable. Its published scores use different graph populations and size sampling. A future matched CurvDiff adapter would add 56 fits.

## Environment and inputs

Use Python 3.11. Install PyTorch and the matching PyG torch-scatter wheel for your compute system first. The CPU rehearsal used PyTorch 2.3.1 and torch-scatter 2.1.2. The [adapter dependencies](../requirements-study.txt) pin the remaining versions tested locally. Install the molecular dependencies on the reporting node as well.

```bash
python -m pip install -e ".[dev,poc]" -r requirements-study.txt
python scripts/baselines/fetch.py
python scripts/study.py plan
python scripts/prepare_dataset.py --study --download
python scripts/study.py status
```

`fetch.py` obtains the pinned upstream source revisions in `tmp/graph-generation-EDGE` and `tmp/DiGress`. The adapters import their real model and diffusion modules. Each worker checks the revision and tracked changes. Use a separate process per task because the two upstream projects use overlapping module names.

The plan command only counts jobs. Preparation builds missing archives, then writes resolved settings, jobs, archive hashes, connected split hashes and eligible size counts to `manifest.json`. Omit `--download` with local inputs. For an offline cluster, stage the environment, repository, pinned source checkouts and `data/af4` on shared storage. Keep relative paths and archive bytes the same across nodes.

A changed study requires a fresh output directory. For `study.py`, place `--root PATH` before the subcommand. The fixed archives keep all graph IDs in their original splits. Connectivity filtering follows splitting, with both orientations of a Grid shape kept together. Ego denotes the two-hop CiteSeer reconstruction. Community is the connected two-block generator. PROTEINS keeps graphs below 100 nodes.

The local Ego reconstruction contains 1,195 graphs. Distinct ego centers can share underlying publications, so the graph split does not ensure disjoint publications. Local Community contains connected two-block graphs with mean size 8 and mean density 0.3512. Published numbers for other Ego and Community populations or reference-derived size sampling are unsuitable for the matched ranking. The earlier MUTAG test run was exploratory. Keep it outside selection and all new seed averages.

## Four-stage workflow

The following example prepares just QM9. The first four commands run validation. The last three use fresh reporting seeds. Each stage runs sequentially on one device. Add `--device cpu` or `--device cuda:0` to stages 2–4 to override automatic device selection.

```bash
python scripts/prepare_dataset.py --study --dataset qm9
python scripts/construct_sources.py --study --dataset qm9
python scripts/train_model.py --study --dataset qm9
python scripts/generate_evaluate.py --study --dataset qm9

python scripts/construct_sources.py --study --dataset qm9 --phase reporting
python scripts/train_model.py --study --dataset qm9 --phase reporting
python scripts/generate_evaluate.py --study --dataset qm9 --phase reporting
```

Choose `ego`, `grid`, `collab`, `imdb_binary`, `community`, `planar`, `mutag`, `proteins` or `qm9`. A single dataset gets its own directory, such as `outputs/study-target-qm9`. Keep `--study` and omit `--dataset` throughout for all nine datasets. A single-dataset manifest and a full study have different identities. Supply the same `--root PATH` to all stages to choose a custom location. To filter an existing full study, give both its root and the desired dataset to stages 2–4.

1. [Prepare datasets](../scripts/prepare_dataset.py) accepts `--config FILE` and `--download`. Edit a copy of the study YAML in its original directory for new settings, then use a fresh output directory. Subsequent stages read only the frozen manifest.
2. [Construct sources](../scripts/construct_sources.py) uses the measured curvature profiles of training graphs for guided switches and fits the generation MLP and priors on training data. It writes one compressed upper-triangle archive per training epoch under `sources/PHASE/DATASET/POLICY/seedN/`. Each epoch uses fresh draws. CFM and DFM share these files. Each completed epoch is recoverable. Plan disk space for every training graph at every epoch. EDGE and DiGress handle their own starting distributions.
3. [Match and train](../scripts/train_model.py) reads the saved sources, aligns each to its training graph and trains the flow. It verifies archive digests and labelled degrees, logs sampled matches, and saves checkpoints under the job's `train/` directory. Resume by rerunning the command. Keep the same device setting when resuming a fit.
4. [Generate and score](../scripts/generate_evaluate.py) requires completed training. It writes samples and scores without fitting. When all validation jobs finish it freezes `selection.json`. After reporting it computes joint QM9 scores and exports `tables/tables.md`, CSV and LaTeX. Use `--replay` to verify existing scores without generating. Rebuild just the tables with `python scripts/study.py --root outputs/study-target-qm9 report`.

For a single job, add `--method C4 --flow continuous --seed 37` to stages 2–4 of an unlabelled validation run. Alternatively pass `--index N` for one job in the phase. In parallel workers, add `--no-reduce` to stage 4. Run `study.py select` or `study.py report` once afterwards with the chosen root. Reporting is blocked until the entire validation phase of that manifest has passed.

## Verify before allocating the full study

```bash
python -m pytest -q
python scripts/rehearse_study.py outputs/study-target-rehearsal --external --qm9
python scripts/hpc/local.py outputs/study-target-rehearsal validation --devices cpu,cpu
python scripts/study.py --root outputs/study-target-rehearsal select
python scripts/hpc/local.py outputs/study-target-rehearsal reporting --devices cpu,cpu
python scripts/study.py --root outputs/study-target-rehearsal report
```

This 39-fit CPU rehearsal uses six toy cycles and six QM9 rows, shortened schedules, one validation seed and two reporting seeds. It generates eight primary graphs per unlabelled run and 64 QM9 attempts per variant and seed. Use a new directory for a new fixture. Omitting `--external` and `--qm9` exercises AF4 alone without upstream checkouts or molecular dependencies.

The following probes use actual training examples near the median and upper tail of graph size. They measure source construction, alignment, model execution, sampling, scoring and peak memory. Random flow weights and a shortened predictor fit make the timings useful for planning only. Use a fresh profile directory for each hardware configuration.

```bash
python scripts/study.py profile --dataset mutag --device cuda
python scripts/study.py profile --dataset grid --device cuda
python scripts/study.py profile --dataset collab --device cuda
```

CPU usage is the ratio of process CPU time to elapsed time. When the CUDA driver and PyTorch expose utilization through NVML, the profile includes a device-wide sample. Use a dedicated GPU and check the scheduler's job statistics before choosing concurrency. A worker records its device, hardware, visible GPU allocation, training time, sampling time and peak allocated CUDA memory.

Check memory separately for the external models. The dense DiGress attention tensors can exceed the memory needed by AF4. Its Grid and COLLAB batches default to two graphs. Adjust settings in a new manifest if the accelerator requires smaller batches.

## Cluster execution

Run `bash scripts/hpc/submit.sh outputs/study-target --preview` to inspect the job arrays without submitting. The Slurm example runs validation indices 0–151, selects checkpoints after all validation tasks succeed, runs reporting indices 0–379 and then exports tables. It derives both array sizes from the manifest. Each model job requests one GPU. The two reducers run on CPU.

```bash
# Set ACCOUNT, GPU_PARTITION and CPU_PARTITION if your scheduler requires them.
# Resource values are examples. Set the time and memory limits from a pilot.
MAX_PARALLEL=4 CPUS=4 JOB_MEM=32G JOB_TIME=24:00:00 \
  bash scripts/hpc/submit.sh outputs/study-target --submit
```

The launcher inherits the active environment. The cluster must see the repository at the submit directory. Set `GPU_RESOURCE`, `REDUCE_MEM` and `REDUCE_TIME` as needed. On a different scheduler, give each task a zero-based phase index. One complete sequence for a server without Slurm is below.

```bash
python scripts/hpc/local.py outputs/study-target validation --devices cuda:0,cuda:1 --resume
python scripts/study.py select
python scripts/hpc/local.py outputs/study-target reporting --devices cuda:0,cuda:1 --resume
python scripts/study.py report
```

Use `python scripts/study.py status --missing` to list pending phase indices. A single worker can resume a failed fit or replay a completed score. The following commands illustrate both operations on index 0.

```bash
python scripts/hpc/worker.py outputs/study-target --phase validation --index 0 --device cuda --resume
python scripts/hpc/worker.py outputs/study-target --phase validation --index 0 --replay
```

Use the same device setting when resuming. Each job has a separate directory and a lock. The first job needing a profile trains it under a per-cache lock. Other workers reuse the finished predictor. Interrupted AF4 and baseline fits resume at committed epochs. Completed receipts are verified and skipped. Replay reads checkpoints and samples without calling training or generation. The final reducer recomputes joint molecular metrics from saved outputs. For an interrupted Slurm dependency chain, rerun the submission after fixing the failure. Finished tasks can be reused.

## Training and selection

C4 is the main model. The controlled ablation includes all five discrete policies and C3 and C4 with continuous flow. For unlabelled graphs, continuous flow regresses edge velocities and projects each Euler update onto the [binary probability simplex](pipeline.md#4-generate-and-evaluate). Node features remain fixed. Discrete flow uses categorical transitions. Both use 32 network evaluations per sample. The unlabelled model uses width 64, three layers, batch size 8, Adam at 0.001, gradient clipping at 10 and ten profile epochs. All rewiring policies share 20 rounds, up to eight proposals from 256 attempts per round and temperature 0.1. HH skips rewiring. Binary alignment turns off curvature and category penalties.

| Dataset | Train | Validation | Test | Supported test rows | AF4 checkpoint epochs |
|---|---:|---:|---:|---:|---|
| Ego | 764 | 191 | 240 | 240 | 50, 100, 150 |
| Grid | 63 | 15 | 22 | 0 | 100, 200, 400 |
| COLLAB | 3,200 | 800 | 1,000 | 967 | 25, 50, 100 |
| IMDB-BINARY | 640 | 160 | 200 | 197 | 50, 100, 150 |
| Community | 640 | 160 | 200 | 200 | 50, 100, 150 |
| Planar | 128 | 32 | 40 | 40 | 50, 100, 200 |
| MUTAG | 120 | 30 | 38 | 37 | 50, 100, 200 |
| PROTEINS | 645 | 157 | 205 | 204 | 50, 100, 150 |

The pilot uses seeds 37 and 47 and three matched batches per checkpoint. Each batch matches the connected validation count. Minimize average validation MMD across all seven policy and flow combinations, pilot seeds and batches for one shared AF4 duration per dataset. Select each external method with its own three checkpoint candidates. Ties favor the earlier checkpoint. The validation receipts and decisions are recorded in `selection.json`. Reporting requires that record and uses fresh seeds 101, 211, 307, 401 and 503.

The [EDGE adapter](../scripts/baselines/edge.py) uses the [official degree-guided model](https://github.com/tufts-ml/graph-generation-EDGE/tree/4dcb17d735e4e195fa7b711c8332b000a964b63b) and the shared empirical degree draws. The [DiGress adapter](../scripts/baselines/digress.py) uses the [official discrete model](https://github.com/cvignac/DiGress/tree/bdfa10cdedc9e274c755ac17dc42d633ea8f5909) with training marginals, cycle features and explicit node counts. Its one node class has zero classification loss. Only the edge loss contributes. These are retraining configurations for this study. Record the exact settings alongside any external comparison.

## Evaluation and export

For each unlabelled method, dataset and reporting seed, draw 1,024 training degree vectors with replacement and share node counts with external methods. Evaluate every output against all connected test references. For sensitivity, restrict the references to test sizes seen in training and sample a training degree vector of each requested size. Grid remains in the primary table with an unavailable sensitivity score. Planar has only one size. Padding is removed by recorded node count, preserving real isolates.

The structural evaluator gives every graph unit mass. It uses degree histograms, 20 clustering bins and 40 normalized Laplacian spectral bins. Gaussian kernels include diagonal terms and use bandwidth 1. Average the three MMD values after taking square roots. Report orbit MMD separately with bandwidth 30. Size TV is the total variation distance between generated and reference node-count distributions. Negative C4 minus C3 differences favor C4. Report the mean and sample standard deviation of paired per-seed differences on the fixed split.

QM9 uses 119,800 training, 1,000 validation and 13,082 test molecules. C2 uses category mixing and B2 adds AF4 source guidance. Train both policies with both flows, matching atom draws, degrees, initial graphs and alignment. The validation fits run for 200 epochs at batch size 64. Compare epochs 50, 100 and 200. Select one duration for all four combinations by mean validation radical-free validity across policies, flows, pilot seeds and batches. Generate 10,000 attempts per combination and reporting seed for a total of 200,000. Positive B2 minus C2 differences in percentage points favor B2.

Count every attempt, including disconnected and invalid molecules. Count as valid a single connected, sanitized graph whose canonical non-isomeric SMILES reparses. Radical-free validity additionally requires zero radical electrons. Report uniqueness among valid outputs and novelty among unique valid molecules against the full training set. Compute NSPDK MMD² and FCD on all valid draws, then again using the first equally many valid draws across all eight source and output groups for each seed. Keep duplicates. FCD is unavailable with fewer than two valid molecules.

`report` verifies the validation evidence, final seeds, pairing, checkpoints and sample hashes. It writes `tables/tables.md`, individual CSV and LaTeX panels, `per_seed.csv`, `paired_seeds.csv`, `paired.csv`, per-seed molecular audits and `provenance.json`. For wide LaTeX panels, load `graphicx` and use `\resizebox{\linewidth}{!}{\input{main.tex}}` from the tables directory. The main table covers Ego, Grid, COLLAB and IMDB-BINARY. The supplement covers the other four datasets. A separate source panel reports degree fidelity, copying, Grid structure and planarity.

Main and supplementary panels compare C4-DFM and C4-CFM to EDGE and DiGress. `source_ablation` reports the seven internal models. `ablation`, `external`, `flow` and `qm9_paired` give paired differences. The flow comparison subtracts discrete from continuous for a fixed source. `runs.csv` gives software versions, timings and result paths. Shared source construction time appears for both flow variants and should be counted once. `splits.csv` tracks each archive index, original row, graph ID, connectivity and size eligibility. Relative paths start in the tables directory. Full QM9 reporting audits 200,000 generated attempts and 200,000 corresponding source rows.

`report --partial` writes to `preview/` and lists missing runs. It leaves incomplete metrics unavailable. Never combine legacy three-seed runs or the 256-molecule QM9 pilot with these results.
