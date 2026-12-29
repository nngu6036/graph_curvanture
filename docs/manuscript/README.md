# Degree-preserving sources for discrete graph flow matching

The paper uses discrete flow matching throughout. The two scripts in this directory use the project at commit `a7435e4`. They keep the baseline configurations and earlier runs intact and write the new experiments to `outputs/discrete_manuscript`. Neither script uses test metrics.

## Models and evidence

* **Section 4.2, binary graphs.** `binary_discrete.py` specializes `GraphFlow` to one constant node class and two possible pair states, uses the AF4-only search and degree-constrained GW, and trains on the mean pair cross-entropy. Use this entry point for the binary experiments in the paper. The legacy adjacency training script implements a different model.
* **Section 4.3, categorical graphs.** `discrete_validation.py` loads the two demonstration configurations, explicitly selects the discrete model and categorical sampler, and reuses the project validation metrics. The B2 search uses AF4 and category mixing with FGW. The loss gives equal weight to the node mean and the pair mean.
* **Sections 4.4–4.5.** The source and aligned target match degrees exactly. The training path preserves degrees in expectation. Individual sampled outputs can change degrees or connectivity. All four models use 200 training epochs and 50 sampling steps, with seed 7. The experiment estimates the change from source to output for one seed.
* **Table 2.** `screen.py` and `topology.csv` describe the training-only screen. Its oracle comparison uses a known target profile. The remaining comparisons use only candidate profiles.
* **Table 3.** `source_check.py` and `source_check.csv` compare different searches from the same start using validation degrees and training estimates. This is a source diagnostic that requires no flow updates.
* **Paired generation.** `discrete_results.csv` summarizes the four new runs. The first row for each dataset contains the source measurements. Copy counts compare the original ordering, including categories when present. Exact degrees are checked against the sampled vector vertex by vertex.

## Build and reproduce

Choose `main.tex` with pdfLaTeX and BibTeX in Overleaf or use `make` with latexmk. The supplied ICLR style and bibliography style are unchanged. The compiled manuscript is `paper.pdf` in the archive.

Run these commands from the repository root with the prepared data in `data/af4`. The validation scripts use the project's Python environment and QM9 metric dependencies. The two binary runs create fresh output directories. The categorical launcher reuses matching completed runs and accepts `--resume` for an interrupted fit. Screening additionally needs the four TU archives in `tmp/af4_benchmarks`. No Python code is required to compile the manuscript.

```text
python -B docs/manuscript/binary_discrete.py --dataset community_small
python -B docs/manuscript/binary_discrete.py --dataset ego_small
python -B docs/manuscript/discrete_validation.py
python -B docs/manuscript/source_check.py
python -B docs/manuscript/screen.py --tu tmp/af4_benchmarks
```

Local validation used Python 3.11.7 with PyTorch 2.3.1 CPU and single-threaded numerical libraries. Checkpoints, raw samples and data files remain in the workspace and are excluded from the LaTeX archive.

## Which benchmarks should we add?

**Start with rectangular grids and IMDB-BINARY in the binary workflow.** Use Community-small and Ego-small as local controls and keep the attributed SBM and molecular experiments separate. Run the Planar comparison next. The screen covers 15 populations. It measures the choices available to the search. Generation on the added populations remains untested.

| Population from Qi, Yang and Bai | Evidence and recommendation |
| --- | --- |
| Grid | Test the four-cycle term here first. In 30 of 35 starting batches at least two candidates agreed on their sorted triangle-augmented profile but differed in AF4. All sampled reference edges were in squares, none in triangles. We used one representative per rectangle shape. |
| IMDB-BINARY | Use as a small, clustered real-world contrast. AF4 separated candidates tied on ordinary Forman scores in 47 of 64 batches, and on triangle-augmented scores in 9. Only 52 batches produced any legal moves. |
| Ego | Keep a constrained comparison. The local Ego-small reconstruction is smaller than the paper's Ego. Only 17 of 128 local training rows admit any connected switch changing sorted AF4. Check the full Ego preprocessing before transferring this result. |
| COLLAB | Defer the expensive dense case. Only 1 of 64 batches broke a triangle-augmented tie. Measure rejection rates, sparse-update cost and memory first. |
| Community | Retain local Community-small as an immediate positive control for switch availability. All 64 training rows admit a switch changing AF4. Its 100 graphs differ from the paper's 1,000. |
| Planar | Test the 64-node triangulation proxy next. All 64 starts had different candidate profiles, and 60 offered some improvement against an exact training profile. Include planarity as a separate outcome. |
| MUTAG | Useful for testing removal of spurious cycles. No sampled target edge was in a triangle or square, yet 49 of 64 initial batches broke a triangle-augmented tie. This is a topology-only check. |
| PROTEINS | Promising follow-up with 31 of 64 such ties broken. Reconcile the public 1,113 rows with the paper's 1,045 before benchmarking. We used 682 connected rows from a 712-row training split. |

The attached CurvDiff paper uses ordinary Forman curvature in its main model (Appendix B.3, Eq. 34) alongside mixed latent geometry. Its Tables 1, 3, 5 and 11 and Appendix E.4 motivate comparisons across graph families. The paper does not establish a gain for AF4 rewiring. Its square-cycle share cannot be substituted for our fraction of edges in any four-cycle, which includes chorded cycles.

### Suggested comparison

1. Use the binary import route in `src/af4_flow/data.py` for these unlabelled graphs. Keep simple connected graphs and explicit split indices, log excluded rows, and group transposed grids together. Check for isomorphic duplicates across splits. Keep two evaluations separate. Draw training degrees for the main generation task and use explicitly supplied degrees for a conditional diagnostic. The training bank cannot produce unseen sizes.
2. Compare HH, random switching, ordinary Forman, AF3 and AF4 search with the same backbone, seeds, degree draws, initializations and candidate budgets. Train separate predictors and calibrate the score scale for each target. Use `alignment.beta: 0` for the first pass, then add the AF4 term in refinement separately. Ordinary Forman and AF3 search are proposed additions. The current binary implementation scores AF4. Only the supplementary diagnostic computes all three descriptors.
3. Pair each source with its output. Report legal candidates, predictor error, degree retention, source copying, clustering, spectrum, orbits and runtime. Add grid shape validity and square counts for grids. Include raw molecular validity and radicals when reporting chemistry. Choose settings on validation and reserve test evaluation for the fixed protocol.
4. In categorical experiments, compare A1 with C1 and B2 with C2. The paired generation study uses B2. The source diagnostic reuses the predictors and priors across policies.

### Benchmark provenance

* [TUDataset releases](https://chrsmrrs.github.io/datasets/docs/datasets/) supply [IMDB-BINARY](https://www.chrsmrrs.com/graphkerneldatasets/IMDB-BINARY.zip), [COLLAB](https://www.chrsmrrs.com/graphkerneldatasets/COLLAB.zip), [MUTAG](https://www.chrsmrrs.com/graphkerneldatasets/MUTAG.zip) and [PROTEINS](https://www.chrsmrrs.com/graphkerneldatasets/PROTEINS.zip). The screening code pins each archive hash. It reads only numeric graph indicators and edge lists, projects to undirected simple topology in memory and records loop counts.
* [GraphRNN grid generator](https://github.com/snap-stanford/GraphRNN/blob/master/create_graphs.py) supplies the side range. The screen collapses the 100 ordered pairs to 55 shapes before splitting. Planar uses a local 200-graph Delaunay construction. No identity with the CurvDiff splits is claimed.
* Local binary reconstructions have provenance in `data/processed/*.rebuild.json`.
