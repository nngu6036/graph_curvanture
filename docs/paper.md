# Reproducing the paper tables

For the current five-seed study, see [Publication experiments](study.md). That guide covers validation, dataset settings, independent EDGE and DiGress runs, the controlled QM9 appendix and cluster execution. Use `scripts/study.py` for those results. The commands below retain the earlier three-seed workflow under `outputs/paper`.

## Publication workflow checks

From the repository root, `python scripts/study.py plan` lists 152 validation fits and 380 reporting fits. After setup and training, use `python scripts/study.py report` to verify saved runs and rebuild the paper panels. The report requires all five reporting seeds. `report --partial` produces a separate preview. The main comparison retains all 22 Grid test references. The size-conditioned Grid score is unavailable. The earlier exploratory MUTAG result and QM9 pilot are excluded.

The local CPU rehearsal exercised 39 shortened fits with six cycle graphs and six QM9 molecules. It covered both upstream baseline samplers, molecular scoring and LaTeX export. The 512 molecular attempts in this exercise check the audit procedure only. The full experiment requires 200,000 generated attempts.

The earlier discrete CPU probes below used Python 3.11.7 and PyTorch 2.3.1+cpu on Windows. Each row gives the median across three selected training graphs. A training example includes source construction, alignment and forward and backward passes. These measurements omit the optimizer step and use random flow weights. Run the [hardware probes](study.md#verify-before-allocating-the-full-study) on the intended GPU before allocating the full study.

| Dataset | Nodes in probe graphs | Alignment (s) | Training example (s) | 32-step sampler (s) |
|---|---|---:|---:|---:|
| MUTAG | 18, 22, 26 | 0.0028 | 0.0432 | 0.0390 |
| Grid | 216, 255, 342 | 0.1753 | 0.3627 | 1.2279 |
| COLLAB | 53, 81, 336 | 0.0139 | 0.1022 | 0.1532 |

## Earlier three-seed reports

Run from the repository root. Python 3.11 with `python -m pip install -e ".[dev,poc]"` provides the test and molecular evaluation dependencies. The scripts use the repository's existing data and checkpoint formats. The numerical tables come from measurements. No script edits the manuscript.

| Table | Population and measurement | Command in this guide |
|---|---|---|
| 1 | Eight training populations, one HH proposal batch per sampled graph | `diagnostics` |
| 2(a) | Paired source and after-flow topology, C4 or B2, three seeds | `unlabelled` and `attributed` |
| 2(b) | Raw QM9 and ZINC250k draws at both stages | `attributed` |
| 3(a) | After-flow structural average for five policies, three seeds | `unlabelled` |
| 3(b) | Predictor, HH and four policies at fixed validation degrees | `validation` |
| 4 and 5 | Population statistics, connected splits and degree coverage | `diagnostics` |
| 6 | Appendix B training populations with separate sampling orders | `diagnostics` |

Table 7 specifies the six attributed policies in `configs/categorical/main.yaml`. A1 and A2 minimize profile error. B1 and B2 combine profile and mixing errors. C1 accepts a uniform legal proposal, and C2 uses only mixing. The suffix selects GW (1) or FGW (2) with common-edge AF4 refinement.

## Prepare the benchmarks

```bash
python scripts/paper_experiments.py prepare --download
python scripts/paper_experiments.py diagnostics
python scripts/paper_experiments.py validation
```

Preparation skips existing archives. Omit `--download` to work offline. Each command accepts repeated `--dataset` options. For example, `diagnostics --dataset grid --dataset grid_55` computes the two Grid populations. The diagnostics and validation commands can also prepare missing inputs directly with `--download`.

* The eight unlabelled archives in `data/af4/benchmarks/` are `ego`, `grid`, `collab`, `imdb_binary`, `community`, `planar`, `mutag` and `proteins`. The default raw location is `data/raw/benchmarks/` for `ind.citeseer.graph`, `COLLAB.zip`, `IMDB-BINARY.zip`, `MUTAG.zip` and `PROTEINS.zip`. Existing files in `../GDSS/dataset/` and `tmp/af4_benchmarks/` are also checked against pinned hashes.
* Ego uses two-hop neighborhoods in the largest CiteSeer component. Grid assigns both orientations to the same split. Community and Planar use separate seed-42 generators. PROTEINS keeps fewer than 100 vertices. Splitting uses a seed-1234 group permutation with floor counts of 64% and 16% for training and validation. Connectivity filtering follows splitting. Table 4 describes all rows before filtering and counts eligible rows within each split.
* Table 6 uses `ego_small`, `community_small`, `grid_55` and `proteins_full` for the four populations that differ from Appendix A. The small reconstructions use `scripts/rebuild_inputs.py`. The 15 rows are sampled from their stored training orders. The Move column is the fraction of legal observed moves that change the sorted cycle contributions. The JSON records include the numerator and denominator.
* The attributed archives in `data/af4/categorical/` are `sbm_50`, `sbm_100`, `sbm_150`, `sbm_250`, `peptides`, `qm9` and `zinc`. They retain the stored synthetic, Peptides-func and GDSS splits. See [categorical preparation](categorical.md) for raw inputs.

The main rewiring diagnostic samples up to 64 connected training rows without replacement after sorting by source row. Each HH batch has at most eight legal candidates in 256 attempts. A missing batch contributes zero to each event. The two tie tests are independent. Only oracle scoring compares candidate errors to the true training profile.

Table 3(b) verifies and reuses the Appendix C.1 continuous B2 fits in `outputs/poc`. It trains a missing fit with the corresponding 200-epoch configuration. Use `--poc-root PATH` for another set of checkpoints or `--resume` for an interrupted fit. The two rows cover 160 SBM-50 and 1,000 QM9 validation graphs. For every row the policies share the requested degrees, HH start and sampled node labels. The target is read for scoring after candidate construction. Each graph contributes one mean squared profile error. See `outputs/paper/validation/` for per-graph errors. The [paired validation demonstration](poc.md) also generates samples using these fits.

## Three-seed generation

### Unlabelled graphs

```bash
python scripts/paper_experiments.py unlabelled --dataset mutag --policy HH --size-conditioned
python scripts/paper_experiments.py unlabelled --size-conditioned
```

The first command runs one baseline over the three seeds. The second covers 120 fits across eight datasets, five policies and seeds 7, 17 and 27. Restrict jobs with repeated `--dataset`, `--policy` or `--seed` options. Repeating the command checks and reuses finished artifacts. Use `--resume` after an interrupted training epoch. Full training repeatedly constructs and aligns a fresh pair per graph and epoch. Dense COLLAB and large Grid graphs can be expensive.

The binary model uses a constant node class and predicts absence or presence on every unordered pair. It uses the pair loss alone. HH stops at initialization. Random rewiring accepts one uniform candidate per nonempty batch. CF, C3 and C4 each fit their own profile predictor and scale errors by the corresponding pooled training edge variance. All five use degree-constrained GW and set the curvature and label terms in refinement to zero.

Appendix D fixes matching across policies but leaves the binary training duration and step count open. The [unlabelled configuration](../configs/paper/unlabelled.yaml) uses 10 predictor epochs, 100 flow epochs and 32 discrete steps, matching the attributed main budget. The shared defaults are 20 rewiring rounds, eight candidates and 256 attempts. Sampling uses the training seed plus 10,000 across policies, following the existing suite convention. Each fit makes one unconditional draw per connected test graph with replacement from training degrees. Only the prepared archive and its connected splits determine graph sizes and counts.

The optional sensitivity check draws one training degree sequence per retained test size. Files ending in `_by_size.json` report the retained fraction. If no sizes overlap, both stage scores are null. The main table always uses the full connected test split.

### Attributed graphs

```bash
python scripts/run_experiments.py --suite configs/categorical/pilot.yaml --output-root outputs/categorical/pilot --execute
python scripts/select_flow.py --root outputs/categorical/pilot --output outputs/categorical/selection.json
python scripts/run_experiments.py --suite configs/categorical/main.yaml --selection outputs/categorical/selection.json --output-root outputs/categorical/main --execute
python scripts/paper_experiments.py attributed --selection outputs/categorical/selection.json
```

The pilot has 24 fits with identical training pairs, predictor and generation sources within each continuous/discrete comparison. Its structure and category groups have equal weight and use squared MMD. A quality tie uses median sampling time. An unresolved tie leaves the main study blocked. Both suites use a uniform initialization within degree blocks.

The 126 main fits use the selected flow and 100 draws per fit. The final command verifies the saved B2 artifacts and scores them against the connected test split. It reads `outputs/categorical/main` by default. Supply `--main-root PATH` for another location. Only QM9 and ZINC250k receive molecular distances. Every attempt contributes to validity and radical-free validity. Uniqueness uses valid draws. Novelty compares distinct valid molecules with the fit subset. NSPDK is squared MMD with EDeN features. FCD uses ChemNet v0.13. Both retain duplicates and use the first matching number of valid draws for the matched-count columns. FCD is undefined with fewer than two valid draws.

## Export and inspect

```bash
python scripts/paper_experiments.py tables
```

Each measurement command refreshes `outputs/paper/tables/`. Use `python scripts/paper_experiments.py --root PATH tables` to assemble an independent output tree. CSV files preserve unrounded numbers. The LaTeX files contain body rows for the corresponding panels. `tables.md` shows all rows in manuscript order. Missing or undefined values stay blank in CSV and appear as dashes in the formatted tables.

The exporter checks matched degree draws and HH starts across policies, along with data, protocol and reference fingerprints. A test cell requires all three seeds. Each run computes the square root of the biased Gaussian MMD² including the kernel diagonal. Degree uses a normalized histogram, clustering uses 20 bins on [0, 1], and normalized Laplacian spectra use 40 bins on [0, 2]. All three kernels have bandwidth one. Their arithmetic mean gives Avg. The 15 orbit means use bandwidth 30 and are reported separately. Exact compares the labelled degree vector in sampled order. The exporter averages the resulting scores over seeds.

The clustering bin edges are the exact fractions `j / 20` represented as doubles. A value on an interior boundary belongs to the higher bin. This corrects a rounding difference in older NumPy histograms for values such as 0.30. Recompute scores before comparing with older runs.

Per-run JSON under `outputs/paper/results/` includes degree errors, connectivity, copying, runtime, Grid square counts and isomorphism or Planar planarity where applicable. The source and generated graphs use the same reference rows, including when a generated graph is disconnected or chemically invalid. The Appendix F continuous binary suite remains available separately via `scripts/run_experiments.py --suite configs/suite.yaml`.
