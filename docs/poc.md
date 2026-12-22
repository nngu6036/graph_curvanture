# Supervisor demonstration plan

This is a single-seed, held-out **validation** experiment. It asks how the trained flow changes the distribution of its own source graphs. It leaves the test splits and the multi-seed flow selection study untouched.

| Dataset | Fit graphs | Validation graphs | Generated draws | Flow epochs | Seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attributed SBM, 50 nodes | 64 | 160 | 200 | 200 | 7 |
| QM9, heavy atoms | 256 | 1,000 | 1,000 | 200 | 7 |

1. Use the existing dataset splits. Draw fixed training subsets without replacement using the dataset split settings. Fit the priors, degree bank and a 10-epoch AF4 predictor on those subsets only.
2. Freeze the predictor. Fit the continuous categorical flow with variant B2, using connected Havel–Hakimi initialization, AF4 and attribute mixing, and degree-constrained fused Gromov–Wasserstein alignment. Use the final epoch without tuning on validation. This configuration is fixed for the demonstration.
3. Use 50 Euler steps per draw. Save each generated graph alongside its actual source. Measure exact labeled copies and topology copies to expose cases where the flow makes few changes.
4. For SBM, compare degree, clustering and graphlet orbit distributions using MMD. For QM9, score raw validity, uniqueness and novelty, plus NSPDK and Fréchet ChemNet Distance (FCD) on valid molecules. Keep invalid draws in the validity denominator. Do not repair or resample.
5. Report the paired source and flow results together. Interpret a single seed and small training sets as preliminary evidence. A gain over the source alone cannot establish the effect of curvature or robustness across seeds.

## Measured results

Both CPU runs completed 200 flow epochs with the settings above. The [printable panel handout](../output/pdf/af4-poc-panel.pdf) includes both training curves. See the [Linux instructions](../README.md#single-seed-poc) to reproduce the experiment from the project root.

| Dataset | Metric | Preferred | Paired sources | Trained flow |
| --- | --- | --- | ---: | ---: |
| SBM-50 | Degree MMD | Lower | 0.011799 | 0.011817 |
| SBM-50 | Clustering MMD | Lower | 0.091008 | 0.090941 |
| SBM-50 | Orbit MMD | Lower | 0.217136 | 0.217060 |
| QM9 | NSPDK MMD² | Lower | 0.017290 | 0.015985 |
| QM9 | FCD | Lower | 8.043372 | 6.647472 |
| QM9 | Validity | Higher | 24.2% | 43.9% |
| QM9 | Uniqueness among valid draws | Higher | 100% | 100% |
| QM9 | Novelty among unique valid draws | Higher | 100% | 100% |

**SBM-50.** The flow returned 198 of 200 labeled sources unchanged. All three MMDs moved by less than 0.0001. The loss fell from 0.552 to 0.232, yet the decoded graphs show little change. The model drew its requested degree sequences from training, so the source already had a strong degree match.

**QM9.** The flow returned 11 of 1,000 labeled sources unchanged and preserved the topology in 354 cases. Of 1,000 draws, 335 failed sanitization and 226 more were disconnected. The remaining 439 produced unique canonical SMILES absent from the 256 training molecules. Of these, 367 contained radicals. **72 of 1,000 flow draws passed validity without radicals**, compared with 14 of 1,000 sources. The reported validity criterion alone cannot establish chemical suitability.

**Supplementary size check.** The primary molecular distances use 439 valid generated molecules and 242 valid sources. To check sensitivity to that imbalance, we also compared the first 242 valid draws from each population against the same 1,000 validation molecules. FCD fell from 8.043 to 7.450, while NSPDK MMD² rose from 0.01729 to 0.01972. The direction of the NSPDK comparison depends on the sample used. This additional check uses saved outputs and preserves the original draw order. It did not affect training or checkpoint selection.

## Protocol details

The two configs inherit the existing categorical SBM and QM9 preprocessing settings. Dataset generation and split seeds are fixed independently of the single model and sampling seed. The connected training pools contain 640 and 119,800 graphs respectively. The POC uses smaller fixed subsets for a CPU demonstration. QM9 retains the archive's atom vocabulary, defined on the training split. Learning, source priors, degree sampling and novelty comparisons use the 256 selected training rows.

Each fit uses two graph network layers of width 32, batches of eight graphs, and Adam at 0.001. Each training pair starts with a new source. The search budget is four rounds with up to three proposals per round. Training alignment uses at most six FGW iterations with one refinement step. The frozen AF4 predictor guides source construction. The flow loss averages node and unordered-pair velocity errors with equal weight. Generation receives the checkpoint and its training degree bank. The baseline is the typed source immediately before integration.

### How to read the metrics

- **Degree and clustering.** Each graph contributes a normalized degree histogram and a 20-bin local clustering histogram over [0, 1]. Both use a Gaussian kernel on Euclidean distance with bandwidth 1. The biased empirical estimator includes diagonal terms. The panel shows MMD, the square root of MMD². Both forms are saved in JSON.
- **Orbit counts.** [The orbit counter](../src/af4_flow/orbits.py) computes the graph-wide mean counts for the 15 node orbits of connected induced graphlets with two to four vertices. It counts each induced graphlet and multiplies by orbit multiplicities, following the [ORCA orbit convention](https://github.com/thocevar/orca). The Gaussian bandwidth of 30 follows the [GDSS orbit evaluation](https://github.com/harryjo97/GDSS/blob/master/evaluation/stats.py). All nodes, including isolates, contribute to the denominator.
- **Validity.** The raw graph must decode from element, formal charge, total hydrogen count and bond type, pass RDKit sanitization, form one connected component and produce readable canonical SMILES. Sanitization can change aromaticity or other labels. The audit records field changes and radicals separately. No bond edits, largest-fragment selection or retrying are used.
- **Uniqueness and novelty.** Divide distinct valid canonical SMILES by all valid draws. Divide distinct valid SMILES absent from the training subset by distinct valid SMILES. Stereochemistry is omitted throughout. Novelty is relative to the training subset only.
- **NSPDK.** The [EDeN kernel](https://pypi.org/project/eden-kernel/) uses discrete features at complexity 4 with 16-bit hashing. Integer atom and bond labels encode atomic number and bond type, with a distinct aromatic category. The score is the squared Euclidean distance between mean feature vectors, equivalent to biased linear-kernel MMD². This follows the [GDSS kernel aggregation](https://github.com/harryjo97/GDSS/blob/master/evaluation/mmd.py) with the label encoding specified here.
- **FCD.** [fcd-torch](https://pypi.org/project/fcd-torch/) computes the raw Fréchet distance using ChemNet v0.13. Both distances retain duplicate valid draws. Undefined ratios, NSPDK with no valid molecules and FCD with fewer than two valid molecules are reported as unavailable.

Compare numbers across studies only when preprocessing, validity rules, sampling budgets, split, feature encoding and kernel choices agree.

## Run files and verification

The runner writes under `outputs/poc/` by default.

| File | Contents |
| --- | --- |
| `panel.html` | Standalone report with training curves. Print in landscape for a one-page PDF. |
| `metrics.csv` | Eight primary comparisons. Rate values are fractions. |
| `sbm_50/metrics_val.json`, `qm9/metrics_val.json` | Full scores, sample counts, loss histories, timings and fingerprints. Each molecular population includes the supplementary `matched_valid` check. |
| `qm9/molecules.csv` | A row per source and output with sample ID, status, canonical SMILES, radical and field mismatch flags. |
| `<dataset>/train/` | Resolved config, training pairs, loss history, resume state, final checkpoint and manifest. |
| `<dataset>/generation/` | Paired padded categorical tensors, sample audit and manifest. |

The reported run used Windows, Python 3.11.7, PyTorch 2.3.1 CPU, NumPy 1.26.4, SciPy 1.14.0, NetworkX 3.5, RDKit 2026.03.2, EDeN 0.3.1350 and fcd-torch 1.0.7. Training took about 261 seconds for SBM-50 and 507 seconds for QM9, with both jobs running concurrently. Sampling took about 19 and 49 seconds respectively. The single-command runner processes the datasets sequentially.

For the automated checks, install the test and POC dependencies together. The tests compare orbit counts with exhaustive induced-subgraph enumeration, exercise the real EDeN and ChemNet backends and check artifact reuse.

```bash
.venv/bin/python -m pip install -e ".[dev,poc]"
.venv/bin/python -m pytest -q tests/test_poc.py
```
