# Categorical AF4 experiment protocol

Use the [Linux commands](../README.md#categorical-graphs) from the repository root. The original [topology model](model.md) remains available with its existing configs and version 1 checkpoints. Categorical checkpoints use version 2.

## What a graph contains

A node has one categorical state. Each unordered pair of distinct nodes has one state, including state 0 for no edge. The network processes exactly `n(n−1)/2` pairs per graph. The decoder mirrors each pair once. A graph's unweighted topology is the set of pairs with positive edge state. It supplies all degrees and all AF4 calculations.

The data archives contain offsets, packed node IDs, one upper triangle of edge triples, row IDs, categorical dictionaries, sorted AF4 values, split membership, connectivity, and integrity and input hashes. Only a requested graph is expanded to a dense adjacency matrix. Dataset row identity, labeled isomorphism and topology isomorphism serve different purposes.

### Synthetic graph sizes

Each of the four SBM configurations has two equal latent blocks of size b. Independent edges have probabilities `6.4/(b−1)` inside blocks and `1.6/b` across blocks. This gives expected degree 8 before conditioning on connectivity. The generator resamples disconnected draws and records the rejection count. It randomly permutes the vertices and flips the block label with probability 0.1 to create the observed node role.

An existing edge is type 1 with probability 0.8 between equal observed roles and 0.2 across roles. The other present edges are type 2. The network never sees the latent blocks. Separate models use 640 training, 160 validation and 200 test graphs per size. Generation and split seeds are independent of training seeds.

### Molecular graphs

Use the original GDSS split files for QM9 and ZINC250k and the [LRGB Peptides-func split](https://github.com/vijaydwivedi75/lrgb/blob/main/graphgps/loader/dataset/peptides_functional.py) for Peptides. The raw molecular graphs in Peptides-func and Peptides-struct overlap, so the study uses one population. Download checksums and the RDKit version are recorded. The splitter reads verified integer buffers from the Peptides split file without executing pickle instructions.

Each heavy atom is a tuple of element, formal charge and total attached hydrogen count. The edge classes are single, double, triple and aromatic. For example, the nitrogen in `[NH+]` is `(N, +1, 1)`. Hydrogen atoms add no graph vertices. The representation omits stereochemistry. The decoder sets the hydrogen count once and reconstructs aromatic flags from bonds.

| Dataset | Connected train | Connected validation | Connected test |
| --- | ---: | ---: | ---: |
| QM9 | 119,800 | 1,000 | 13,082 |
| ZINC250k | 223,568 | 1,000 | 24,887 |
| Peptides | 10,768 | 2,303 | 2,305 |

QM9 excludes three singleton records. Peptides keeps all 15,535 rows in the archive. Of 160 raw multi-fragment rows, one loses only isolated hydrogen fragments during heavy-atom conversion. The 159 disconnected heavy-atom graphs remain in their original splits but are ineligible for connected source and shortest-path training and evaluation. All generated samples count, including disconnected and invalid ones.

Category dictionaries use connected training data. Unsupported atom tuples have an explicit unknown ID. Priors in a limited pilot use only its selected training rows. The preparation audit checks sanitization, preserved fields and projected molecular identity. Raw generation reports both the sanitization rate and the fraction with consistent retained fields. It does not repair molecules, resample failures or remove disconnected components.

## How the six configurations differ

| ID | Switch score | Training alignment | Paired comparison |
| --- | --- | --- | --- |
| A1 | AF4 | GW | A1 vs C1 measures AF4 against random switching |
| A2 | AF4 | FGW | A2 vs A1 measures alignment |
| B1 | AF4 and mixing | GW | B1 vs A1 measures category guidance |
| B2 | AF4 and mixing | FGW | B2 vs A2 measures category guidance. B2 vs B1 measures alignment |
| C1 | Uniform legal switch | GW | Keep the same candidate limits as A1 |
| C2 | Mixing only | FGW | B2 vs C2 measures AF4 with category guidance |

Set `categorical.variant` to choose a row. This setting controls the source and aligner in categorical mode. The inherited topology-only `kind` fields do not override it. All controls keep the same predictor and corresponding refinement settings. These comparisons isolate curvature during source rewiring in two settings.

### Source and profile objective

1. For each edge, compute `F = 4 − dᵤ − dᵥ + 3T + 2Q`. T and Q count incident triangles and all four-cycles, including cycles with chords. A sorted profile has one entry per undirected edge.
2. Fit the [degree-only predictor](../src/af4_flow/models.py) by minimizing mean squared error per profile entry, averaged across graphs. Freeze its weights. Suites reuse the predictor for the same dataset, subset and seed. The categorical loss has no gradient through the source search or hard matching. The original model retains its joint predictor and flow training.
3. Use the target degrees to build training pairs. At generation sample and relabel a degree vector from the checkpoint's training bank. Build a connected Havel–Hakimi graph and score legal degree-preserving switches against the predicted profile.
4. Sample node states conditional on degree before the search for B and C2, or after the search for A and C1. Sample edge states conditional on the unordered endpoint states after the search. One training marginal pseudo-observation smooths each conditional distribution.
5. For B the score is `profile_MSE / af4_scale + lambda_mix × mixing_error / mix_scale`. The mixing error is the squared distance between endpoint category frequencies and training frequencies. The two fixed scales are the pooled training curvature variance and mean training mixing error, with a fallback of one. The default mixing weight is 1.
6. Choose the lowest scoring candidate. Accept improvements and accept a positive change Δ with probability `exp(−Δ/temperature)`. C1 accepts one uniformly selected legal switch. Record the actual search effort. The default limit is 20 rounds of 8 candidates with 256 attempts per round.

The source retains exact labeled degrees. During evaluation compare the final samples with `source_only`. The saved `hh_adjacency` is the connected graph before rewiring. Each stochastic stage uses a distinct seed. The flow comparison verifies that the training pairs and generation sources agree.

### Alignment

The solver compares unweighted shortest-path distances under a uniform transport plan P. Each row and column sums to `1/n`. Unequal degrees forbid a match. [FGW](https://proceedings.mlr.press/v97/titouan19a.html) adds `gamma × sum(P[i,j] × mismatch[i,j])` to squared GW loss. The mismatch compares the entire node category. A soft cost permits different category counts. The default FGW weight is 1. GW sets it to zero.

The local conditional-gradient solver rounds within degree blocks by Hungarian assignment. Hard swaps refine adjacency error, common-edge AF4 error and, for FGW, the categorical mismatch fraction. A permutation p sends the target to `x[p]` and `e[p][:,p]`. The target and its permutation are unnecessary during generation.

## Two flows and one selection rule

Both networks receive current graph states, requested degrees and time. A typed message channel per present edge category updates node embeddings. Symmetric endpoint sums, absolute differences, current edge state, two-step paths and time drive pair predictions. Pair blocks bound activation storage. Per-graph gradient accumulation avoids padding and preserves equal graph weighting.

- **Continuous.** For one-hot endpoints, use `Z(t) = (1−t)Z₀ + tZ₁`. Regress velocity `Z₁−Z₀` with squared Euclidean loss. Integrate using Euler or Heun, then decode each position by argmax. The training interpolation preserves weighted degrees. Learned integration and decoding can change them.
- **Discrete.** Switch each position independently to its target with probability t during training. Fit the full target with ordinary cross-entropy, including unchanged and no-edge positions. For step h, retain the current state with probability `1−h/(1−t)` and otherwise draw from the predicted target distribution. All updates use the same current graph. The last step draws with probability one and never evaluates at t = 1. This follows the linear mixture construction in [Discrete Flow Matching](https://arxiv.org/html/2407.15595v1). The training degree is preserved in expectation.

Average nodes and unordered pairs separately, then average those two means with equal weight. Record present-edge loss separately. The pilot compares completed rollouts because the training losses have different units and continuous interpolation can reveal endpoint labels.

Each pilot comparison shares the data, ordered training pairs, generated sources, predictor, parameter count, updates, sample count and network calls. The pilot uses the final update under a fixed budget. `best.pt` is the selected checkpoint filename for compatibility. A stored `progress.pt` holds the most recent epoch, optimizer and shuffle state for interrupted runs.

| Group | Validation metrics | Weight |
| --- | --- | ---: |
| Structure | Conditioned degree MAE, degree MMD², clustering MMD² and normalized Laplacian spectrum MMD² | 50% |
| Categories | MMD² for node classes, present edge types and unordered endpoint classes jointly with edge type | 50% |

Lower values win. The selector assigns 1, ½ or 0 per metric, averages within each group, combines groups equally and averages the 12 paired comparisons. The declared tolerances are in [pilot.yaml](../configs/categorical/pilot.yaml). MMD² uses the biased Gaussian estimator with diagonal terms, unit bandwidth and normalized per-graph histograms. Edge histograms include an edgeless indicator. Spectral values and bin edges use ten decimal places for consistent boundary behavior.

Inspect raw paired differences, exact degree fraction, AF4, connectivity, labeled and topology novelty, runtime and molecular validity. The molecular output includes metrics by heavy-atom count when both populations have samples in that band. The seven correlated validation metrics are not independent replicates.

Check `generated.exact_source_copy_fraction` for unchanged node and pair categories in the original node order. `topology_source_copy_fraction` ignores labels. Compare `mean_edge_density` between sources and outputs. These diagnostics expose copying or overproduction of edges even when a distribution score looks promising.

## Rehearse the main suite without research data

These root-relative Linux commands exercise the paired selector and all six policies using small synthetic fixtures. They also exercise scoring saved samples. The research suite requires its own pilot.

```bash
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/pilot_smoke.yaml --output-root outputs/categorical/demo/pilot --execute
.venv/bin/python scripts/select_flow.py --suite configs/categorical/pilot_smoke.yaml --root outputs/categorical/demo/pilot --output outputs/categorical/demo/selection.json
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/main_smoke.yaml --selection outputs/categorical/demo/selection.json --output-root outputs/categorical/demo/main --execute
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/main_smoke.yaml --selection outputs/categorical/demo/selection.json --output-root outputs/categorical/demo/main --score-existing --split test
.venv/bin/python scripts/summarize_results.py --output-root outputs/categorical/demo/main --split test
```
