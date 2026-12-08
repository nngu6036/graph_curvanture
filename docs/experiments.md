# Experiment protocol

Settings are executable starting points, not results. Select hyperparameters on validation and reserve test for the fixed final protocol.

## Data

Community-small uses 100 graphs and 64/16/20 splits; Ego-small uses 200 and 128/32/40. Reconstructed import files use the original recipe and split seed 1234, with new provenance records. They are not recovered copies of the deleted prepared bytes. Community-small's regenerated SPECTRE recipe is not guaranteed to match a canonical saved benchmark draw. Check identities and split membership against baseline manifests.

Only training graph IDs contribute gradients and the empirical degree bank. Validation checkpoint selection uses predicted source profiles and real validation endpoints. Generation uses no endpoints. The explicit diagnostic command may use held-out endpoints to assess flow loss and profile prediction without changing model weights or generation conditions.

## Controls

| Config | Source | Alignment |
| --- | --- | --- |
| `conventional` | Bernoulli adjacency | Identity |
| `hh` | Connected randomized HH | GW + AF4 refinement |
| `random_switch` | HH + random legal switches | GW + AF4 refinement |
| `af4_single` | HH + AF4, B=1 | GW + AF4 refinement |
| `af4_batch` | HH + AF4, B=8 | GW + AF4 refinement |
| `degree_random` | Batched AF4 | Degree-compatible random |
| `degree_gw` | Batched AF4 | Degree-restricted GW |
| `gw_af4_refine` | Batched AF4 | GW + AF4 refinement |
| `rho_zero` | Predicted-profile training only | GW + AF4 refinement |
| `rho_one` | Exact-profile training only | GW + AF4 refinement |

`af4_batch` and `gw_af4_refine` are equivalent full-V1 anchors. The suite includes only the former to avoid redundant runs. Ego-small, SBM and regular dataset anchors extend the comparisons. The default 36 runs are 12 configs times three training seeds. Expand the source/alignment Cartesian product with inherited YAML files for the final study.

Keep backbone, splits, optimizer, epoch budget, generation count and reference population fixed across paired controls. Sweep B in {1,8,16,32}, K and temperature. Fixed K with changing B changes scoring cost: report actual valid candidates, rejection overhead and runtime, then compare matched K*B and matched wall time. Sweep teacher probability and integration budgets; Heun costs two velocity evaluations per step. Reuse checkpoints and common sampling seeds for ODE-step comparisons.

## Outputs and metrics

Training writes `config.yaml`, `manifest.json`, `history.csv`, `training_pairs.jsonl`, and validation-selected `best.pt`. Sampling stores paired source/output graphs and degree conditions in numeric NPZ, and profile predictions, source trajectories, acceptance probabilities and stage timings in JSONL. Hashes tie datasets, checkpoints and samples together. Existing runs are not overwritten.

Population evaluation reports:

- Degree, clustering, normalized Laplacian spectrum and signed AF4 histogram Gaussian MMD squared, using normalized histograms, bandwidth 1 and a biased estimator including diagonal terms. Exact bins and estimator are recorded. Published evaluator compatibility needs separate verification.
- Connectedness, isomorphism-based uniqueness and novelty, and conditioned labelled degree match/MAE. WL hashes only prefilter exact isomorphism checks.
- Nearest-training degree-histogram similarity, explicitly a descriptor comparison rather than topology distance.
- Orbit MMD as null with a reason until an orbit-count backend is available. Edgeless decoded graphs are retained and scored.

Held-out `diagnose` reports profile MSE and full Frobenius velocity loss at fixed times. Its JSONL includes degree variation, triangle/four-cycle prevalence, achieved source discrepancy, soft and hard GW costs, aligned adjacency error and common-edge AF4 mismatch.

Generation runtime includes degree resampling, profile prediction, HH, mutation, validity checks, ODE and decoding, and excludes model loading and artifact serialization. GW costs are recorded during training/diagnostics, not generation. Summaries report seed-level means, sample standard deviations and available replicate counts without merging distinct settings.

## Remaining publication work

1. Verify canonical data/splits and integrate orbit and nearest-topology backends; align MMD conventions with the chosen evaluator.
2. Tune predictor/backbone on validation and inspect ambiguity across graphs sharing degree sequences.
3. Complete cross-product controls, matched-cost searches, teacher schedules and ODE budgets.
4. Integrate external baselines with their actual dependencies/licenses. Internal FM controls are not implementations of DiGress, EDGE or Flowette.
5. Run the locked multi-seed protocol and report test once, alongside novelty/diversity and training-graph similarity.
6. Profile larger graphs before incremental motif updates or controlled source caching.

Two-epoch smoke experiments demonstrate software execution only, not improved generation quality.

