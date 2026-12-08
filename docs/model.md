# V1 implementation map

The proposal specifies curvature-guided sources and training-time endpoint alignment. The unrelated sample project supplies organizational examples, not this method's network or rewiring algorithm.

| Proposal component | Module | Implementation |
| --- | --- | --- |
| Eq. 2-4: AF4 | `curvature.py` | Exact integer triangle and all-four-cycle counts; sorted edge profile |
| Eq. 5: degree-conditioned profile | `models.ProfilePredictor` | DeepSets degree encoder, variable m quantile queries, sorted output, exact m-vector MSE |
| Section 4.2: HH | `sources.py` | Random tie resolution, original labels, connectedness repair by legal switches |
| Eq. 6-7: search | `sources.build_source` | Distinct proposals from the same current state, batch-best selection, stochastic acceptance, exact rescoring |
| Eq. 8: conditioning | `pipeline.train` | Linear teacher schedule, detached predictions, search refreshed each presentation |
| Eq. 9: GW | `alignment.py` | Shortest-path square loss, uniform marginals, exact equal-degree support, conditional gradient |
| Eq. 10: refinement | `alignment.py` | Degree-block Hungarian rounding and same-degree assignment swaps |
| Eq. 11-13: FM | `models.py`, `pipeline.py` | Linear bridge, full Frobenius loss, coordinated predictor and velocity updates |
| Section 4.6: generation | `pipeline.generate` | Sample/relabel training degree vector, predict AF4, construct source, integrate, threshold |
| Appendix A.6: records | `config.py`, `pipeline.py` | Configs, hashes, splits, degree conditions, trajectories, permutations, runtimes |

For an edge uv, exact AF4 uses:

```text
T_uv = (A^2)_uv
Q_uv = (A^3)_uv - degree(u) - degree(v) + 1
AF4_uv = 4 - degree(u) - degree(v) + 3*T_uv + 2*Q_uv
```

The Q identity removes length-three walks with repeated endpoints. It includes chorded four-cycles. Triangle, square, K4 and explicit combinatorial-oracle tests verify motif conventions; integer matrix multiplication avoids uint8 overflow.

The profile predictor takes only degrees and graph size. It emits m sorted values, where m is half the degree sum. Both supervision and rewiring use the full sorted m-vector. Predictions need not be integral, realizable or unique for a degree sequence.

The velocity network uses conditioned degrees, current weighted degrees, time, message passing and symmetric pair features including A and A squared. Its output is permutation equivariant, symmetric and hollow. It does not project onto a fixed-degree affine subspace.

Search returns the final accepted stochastic state, with the best visited error recorded separately. Its final error can exceed the best visited error. It is a heuristic optimizer, not an unbiased graph sampler. Each candidate batch starts from the same current state; connectivity is established before connectivity-preserving proposals.

The GW solver uses block-uniform and seeded random starts. Its soft coupling has marginals 1/n and zero support across unequal degrees. Hard rounding and refinement preserve degree compatibility. The soft objective, hard GW objective, adjacency mismatch and common-edge AF4 error are distinct recorded quantities. Refinement cannot worsen its combined configured objective, although individual terms can trade off.

The Bernoulli conventional control uses identity alignment and does not have the informative source's degree invariant. All variants use the same configurable backbone and objective conventions.

No gradients pass through motif counts, HH, switch decisions, GW or hard rounding. Coordinated training does not claim a flow-loss gradient through search into the predictor.

