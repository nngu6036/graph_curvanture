# Regenerated workspace

The project folder was empty when regeneration began. The AF4 project source was reconstructed from the earlier implementation retained in this chat, including its public interfaces, configurations, scripts, diagnostics and tests. It was revalidated with fresh runs; this is not a byte-for-byte filesystem undelete.

## Regenerated

- The complete `src/af4_flow/` package and command line entrypoint.
- Packaging/dependency files, YAML configurations, experiment planning/execution and aggregation.
- All 50 tests belonging to the AF4 project, including source invariants, GW, model equivariance, numeric data, held-out split isolation and target-free generation, plus three checks for the new input-rebuild script.
- Method and experiment documentation.
- Reproducible small smoke training, sampling, evaluation and diagnostic artifacts.

The optional `scripts/rebuild_inputs.py` reconstructs numeric Community-small and Ego-small import files from the previous sampling recipe and a local Citeseer source. Its manifests record new provenance, preprocessing and split indices. These inputs contain graphs and splits for the AF4 pipeline, not the deleted legacy ORC targets.

## Not recovered from deleted files

The earlier, separate `curvature_gnn/` ORC-to-manifold study existed before this AF4 project. Complete copies of its model/training source were not available in the retained context, so an incomplete substitute was not installed. Historical trained weights, curvature predictions, plots and metrics were also unavailable. Fresh smoke checkpoints are new artifacts and do not replace historical research results.

The prior 61-test total included 11 tests from that separate study. The regenerated project has 50 restored AF4 tests plus three input-rebuild tests. Full benchmark experiments remain unrun.

The generated source ZIP under `dist/` can be copied outside the project as a backup. It includes source, configs, tests, scripts and documentation; it excludes datasets and run artifacts.
