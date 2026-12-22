# Categorical AF4 implementation checks

These observations come from local Windows CPU runs with Python 3.11.7, PyTorch 2.3.1+cpu and RDKit 2026.03.2. Their purpose is to verify the pipeline and estimate the cost of the planned experiments. The [Linux walkthrough](../README.md#categorical-graphs) includes the research commands.

## Coverage

- Prepared four 1,000-graph SBM archives, 133,882 QM9 rows, 249,455 ZINC250k rows and 15,535 Peptides rows. All retained reference molecules reconstructed successfully under the chosen heavy-atom representation with stereochemistry removed.
- The raw Peptides files contain 160 rows with more than one fragment. One of those rows loses only hydrogen fragments. On heavy-atom graphs, 105 training, 28 validation and 26 test graphs are disconnected. Their IDs and original splits remain in the archive. The connected study population has 15,376 graphs.
- Exercised both samplers, both alignment methods and six policies. A synthetic rehearsal fit eight small pilot models, selected a flow, fit the six variants, then scored the saved samples on a separate synthetic test split. The resulting summary contained no missing runs or pairs.
- Ran a separate integration check with SBM-100 and Peptides across all 24 pilot combinations. Each fit used **8 training and 3 validation graphs, 1 flow epoch and 4 generated samples**. The matched inputs and source metrics agreed across all 12 comparisons. A regression test covers spectral bin boundaries after floating-point eigensolver variation caused different histograms on identical graphs.
- The research pilot calls for 128 training and 32 validation graphs, 5 flow epochs and 32 generated samples per fit. The main suite requires a selection tied to that pilot's configuration. The small checks do not establish a winning framework. No real test split was used to score model performance.
- Loaded an existing version 1 checkpoint and sampled three graphs. A separate one-epoch Community-small fit completed training, generation and validation.

In the 24 short checks, the validation selector scored continuous flow 0.833 and discrete flow 0.167. Continuous flow copied the complete labeled source in 30 of 48 generations. Discrete flow copied zero of 48. None of the 48 Peptides generations passed raw molecular validation. With only one flow update per fit, these observations highlight the value of measuring source copying, edge density and raw validity before drawing conclusions.

To reproduce the 24 short checks after preparing SBM-100 and Peptides, run from the repository root with a fresh output directory.

```bash
.venv/bin/python scripts/run_experiments.py --suite configs/categorical/pilot_check.yaml --output-root outputs/categorical/quick_check --execute
.venv/bin/python scripts/select_flow.py --suite configs/categorical/pilot_check.yaml --root outputs/categorical/quick_check --output outputs/categorical/quick_check/check_only.json
.venv/bin/python scripts/summarize_results.py --output-root outputs/categorical/quick_check --split val
```

## Curvature signal

The [data audit](../scripts/audit_categorical_data.py) sampled 64 connected training graphs from each dataset with seed 7. It tried up to 128 proposals for one random connected degree-preserving switch. Each percentage below counts edges in at least one incident triangle or four-cycle, pooled across the sample. The last columns compare sorted AF4 vectors before and after a legal switch.

| Dataset | Mean nodes | Mean degree | Triangle edges | Four-cycle edges | Changed profiles / legal switches | Mean profile MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SBM-50 | 50 | 7.97 | 77.98% | 99.48% | 64/64 | 0.5853 |
| SBM-100 | 100 | 8.01 | 52.97% | 96.52% | 64/64 | 0.1413 |
| SBM-150 | 150 | 7.95 | 39.72% | 92.30% | 64/64 | 0.0688 |
| SBM-250 | 250 | 7.98 | 26.76% | 82.56% | 64/64 | 0.0288 |
| QM9 | 8.75 | 2.15 | 14.95% | 22.59% | 39/63 | 0.4419 |
| ZINC250k | 23.22 | 2.14 | 0.75% | 0.25% | 28/64 | 0.0920 |
| Peptides | 153.83 | 2.04 | 0% | 0% | 25/64 | 0.0202 |

The SBM graph sizes have similar average degrees. The prevalence of short cycles declines with size. One switch also changes a smaller share of edges as size increases. Compare the actual motif counts and both normalized and unnormalized profile changes when interpreting this trend.

For the sampled Peptides graphs the starting score on each edge reduces to `4 − dᵤ − dᵥ`. A switch can change which endpoint degrees meet or introduce a short cycle. The degree term changed in 24 of 64 cases and the motif term in two. These effects can overlap. A larger graph alone does not establish a stronger curvature signal.

## Molecular output checks

Two short runs each used eight training graphs, four validation graphs, a single predictor epoch and a single flow epoch. They were deliberately small enough to inspect individual failures.

| Check | Observed result |
| --- | --- |
| QM9 A1 continuous | All four outputs copied the labeled source exactly. All four failed sanitization. |
| ZINC250k B2 discrete | Generated 114–187 edges from sources with 20–24 edges. One output failed decoding and three failed sanitization. |

No generated sample was filtered, repaired or replaced. These checks demonstrate failure accounting. They do not estimate validity after training. Inspect source-copying, no-edge calibration, degree drift and validity on larger validation runs before interpreting structural scores.

## Local cost probe

Measured the time for one training example through source construction, alignment, forward and backward passes. Each entry is the range of median times over A1 and B2 with the two flows, using three examples per combination. The networks were untrained. The probe excludes optimizer updates and uses five calls for its sampling check.

| Graphs | Seconds per example | Seconds for five sampler calls |
| --- | ---: | ---: |
| SBM-50 | 0.049–0.058 | 0.013–0.016 |
| SBM-100 | 0.083–0.090 | 0.037–0.054 |
| SBM-150 | 0.141–0.153 | 0.077–0.109 |
| SBM-250 | 0.295–0.345 | 0.178–0.230 |
| Peptides at 137, 203 and 379 nodes | 0.219–0.246 | 0.121–0.174 |

Cumulative process peak memory reached about 398 MiB through the 250-node cases and 603 MiB after the Peptides probes. This excludes full training data, large evaluation populations and optimizer state. GPU performance remains unmeasured.

The main configuration specifies 126 fits, 100 epochs per fit and around 642 million training graph presentations across the seven populations, excluding predictor training. For scale, one 100-epoch SBM-250 fit at 640 graphs per epoch and 0.295–0.345 seconds per example projects to roughly 5.2–6.1 CPU hours before sampling and evaluation. This is a planning estimate. Actual timings vary with hardware and configuration. Profile the intended machine before committing to the suite.
