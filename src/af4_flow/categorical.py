"""Training-only priors, binary and attributed source controls and alignment.

Node IDs encode whole categories. Edge ID 0 is absence, and positive edge
IDs are assigned to present edges only after the binary source is fixed.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from .alignment import align_graphs
from .curvature import SparseAF4, curvature_profile
from .sources import _degree_vector, _switch_batch, randomized_havel_hakimi


BINARY_POLICIES = ("HH", "random", "CF", "C3", "C4")
ATTRIBUTED_POLICIES = ("A1", "A2", "B1", "B2", "C1", "C2")


def profile_kind(variant):
    """HH and random record C4 error for diagnostics without using it for search."""
    return variant if variant in ("CF", "C3") else "C4"


def _typed_graph(nodes, edges):
    x, e = np.asarray(nodes), np.asarray(edges)
    if x.ndim != 1 or len(x) < 2 or e.shape != (len(x), len(x)):
        raise ValueError("Expected one category per node and an n by n edge matrix")
    if (
        x.dtype.kind not in "iu"
        or e.dtype.kind not in "iu"
        or x.min() < 0
        or e.min() < 0
        or np.any(np.diag(e))
        or not np.array_equal(e, e.T)
    ):
        raise ValueError("Expected nonnegative integer categories and symmetric, hollow edge IDs")
    return x.astype(np.int64, copy=False), e


def _pair_ids(x, u, v, width):
    """Use the upper triangle of a flat table for unordered categories."""
    return np.minimum(x[u], x[v]) * width + np.maximum(x[u], x[v])


def fit_priors(nodes, edges, num_nodes: int, num_edges: int, *, profiles=None, kind="C4") -> dict:
    """Fit only on the supplied training rows. Vocabulary sizes include edge 0.

    Each conditional table receives one pseudo-observation distributed
    according to its empirical training marginal. Unseen conditions fall
    back exactly to that marginal. No mass is assigned to unseen outcomes.
    Optional precomputed profiles must match the requested kind and training row order.
    """
    if len(nodes) != len(edges) or not len(nodes) or num_nodes < 1 or num_edges < 2:
        raise ValueError("Need paired training graphs and a nonempty vocabulary for nodes and bonds")
    if profiles is not None and len(profiles) != len(nodes):
        raise ValueError("Expected one profile per training graph")
    if kind not in ("CF", "C3", "C4"):
        raise ValueError(f"Unknown curvature profile {kind!r}")
    k = int(num_nodes)
    node_counts = np.zeros((max(map(len, nodes)), k), dtype=np.int64)
    edge_counts = np.zeros((k * k, num_edges - 1), dtype=np.int64)
    mix_sum = np.zeros(k * k)
    mix_norm = af_sum = af_sq = 0.0
    for idx, (node, edge) in enumerate(zip(nodes, edges)):
        x, e = _typed_graph(node, edge)
        if x.max() >= k or e.max() >= num_edges:
            raise ValueError("Training label outside the vocabulary")
        a = (e > 0).astype(np.uint8)
        d = a.sum(1, dtype=np.int64)
        if not d.all():
            raise ValueError("Training graphs must not contain isolated nodes")
        np.add.at(node_counts, (d, x), 1)
        u, v = np.nonzero(np.triu(a, 1))
        pairs = _pair_ids(x, u, v, k)
        np.add.at(edge_counts, (pairs, e[u, v] - 1), 1)
        g = np.bincount(pairs, minlength=k * k) / len(u)
        mix_sum += g
        mix_norm += float(g @ g)
        if profiles is not None:
            f = np.asarray(profiles[idx], dtype=float)
            if f.shape != (len(u),) or not np.isfinite(f).all():
                raise ValueError("Expected one finite training curvature value per edge")
        elif kind != "C4" or len(x) < 64 or len(u) > 6 * len(x):
            f = curvature_profile(a, kind).astype(float)
        else:
            f = np.fromiter(SparseAF4(a).scores.values(), dtype=float)
        af_sum += float(f.sum())
        af_sq += float(f @ f)

    def smooth(counts):
        marginal = counts.sum(0) / counts.sum()
        return (counts + marginal) / (counts.sum(1, keepdims=True) + 1)

    total = int(edge_counts.sum())
    mixing = edge_counts.sum(1) / total
    # Fixed scales: pooled edge curvature variance and mean graph mixing distance.
    # A zero training variance provides no usable unit, so fall back to 1.
    f_scale = af_sq / total - (af_sum / total) ** 2
    m_scale = (mix_norm - 2 * float(mix_sum @ mixing)) / len(nodes) + float(mixing @ mixing)
    priors = {
        "num_nodes": k,
        "num_edges": int(num_edges),
        "node_probs": smooth(node_counts).tolist(),
        "node_seen": (node_counts.sum(1) > 0).tolist(),
        "edge_probs": smooth(edge_counts).tolist(),
        "edge_seen": (edge_counts.sum(1) > 0).tolist(),
        "mixing": mixing.tolist(),
        "profile_kind": kind,
        "profile_scale": f_scale if f_scale > 1e-12 else 1.0,
        "mix_scale": m_scale if m_scale > 1e-12 else 1.0,
        "profile_scale_fallback": f_scale <= 1e-12,
        "mix_scale_fallback": m_scale <= 1e-12,
    }
    if kind == "C4":
        # Preserve the public AF4 fields for existing categorical runs.
        priors.update(af4_scale=priors["profile_scale"], af4_scale_fallback=f_scale <= 1e-12)
    return priors


def _draw(probabilities, uniforms):
    # Avoid rounding error at the last cumulative boundary.
    cutoffs = np.cumsum(probabilities, axis=1)
    cutoffs[:, -1] = 1.0
    return np.sum(uniforms[:, None] >= cutoffs, axis=1, dtype=np.int64)


def _variant(config):
    variant = config["categorical"]["variant"]
    if variant not in ATTRIBUTED_POLICIES + BINARY_POLICIES:
        raise ValueError(f"Unknown source variant {variant!r}")
    return variant


def _mix_counts(a, x, k):
    u, v = np.nonzero(np.triu(a, 1))
    return np.bincount(_pair_ids(x, u, v, k), minlength=k * k)


def _candidate_counts(counts, switch, x, k):
    u, v, i, j = (int(x[r]) for r in switch)
    result = counts.copy()
    for a, b, delta in ((u, v, -1), (i, j, -1), (u, i, 1), (v, j, 1)):
        result[min(a, b) * k + max(a, b)] += delta
    return result


def build_source(degrees, prediction, priors, config, seed, *, return_hh=False):
    """Create a typed source and report its search diagnostics.

    Set return_hh to also return the initial binary Havel–Hakimi adjacency
    as a fourth value. Each accepted proposal occupies a separate array.
    """
    start = time.perf_counter()
    variant = _variant(config)
    kind = profile_kind(variant)
    if priors.get("profile_kind", "C4") != kind:
        raise ValueError("Source policy and training profile scale differ")
    use_profile = variant in ("CF", "C3", "C4", "A1", "A2", "B1", "B2")
    before = variant[0] == "B" or variant == "C2"
    weight = float(config["categorical"].get("lambda_mix", 1.0))
    use_mix = before and weight > 0
    cfg = config["source"]
    rounds = 0 if variant == "HH" else int(cfg.get("iterations", 20))
    batch = int(cfg.get("batch_size", 8))
    attempts = int(cfg.get("proposal_attempts", 256))
    temperature = float(cfg.get("temperature", 0.1))
    if (
        rounds < 0
        or batch < 1
        or attempts < 1
        or temperature <= 0
        or weight < 0
        or not np.isfinite([weight, temperature]).all()
    ):
        raise ValueError("Invalid switch budget, temperature or mixing weight")
    d = _degree_vector(degrees)
    m = int(d.sum() // 2)
    target = np.asarray(prediction, dtype=float)
    if target.shape != (m,) or not np.isfinite(target).all() or (np.diff(target) < 0).any():
        raise ValueError("Expected a finite sorted predicted profile with one value per edge")
    k = priors["num_nodes"]
    f_scale = priors["profile_scale"] if "profile_scale" in priors else priors["af4_scale"]
    m_scale = priors["mix_scale"]
    mixing = np.asarray(priors["mixing"])
    if min(f_scale, m_scale) <= 0 or not np.isfinite([f_scale, m_scale]).all():
        raise ValueError("Training scales must be positive and finite")
    hh_rng, node_rng, proposal_rng, select_rng, edge_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(int(seed)).spawn(5)
    )
    initial = current = randomized_havel_hakimi(d, hh_rng, connected=True)
    init_seconds = time.perf_counter() - start
    # Degree 0 never occurs during fitting and has the marginal distribution.
    lookup = np.where(d < len(priors["node_probs"]), d, 0)

    def draw_nodes():
        return _draw(np.asarray(priors["node_probs"])[lookup], node_rng.random(len(d)))

    def f_error(profile):
        return float(np.mean((profile - target) ** 2))

    def m_error(counts):
        return float(np.sum((counts / m - mixing) ** 2))

    def score(f, mix):
        return (f / f_scale if use_profile else 0.0) + (weight * mix / m_scale if use_mix else 0.0)

    x = draw_nodes() if before else None
    counts = _mix_counts(current, x, k) if use_mix else None
    search_start = time.perf_counter()
    # Enumerating affected motifs becomes expensive on dense collaboration graphs.
    sparse = kind == "C4" and m <= 6 * len(d) and cfg.get("sparse_af4", True)
    state = SparseAF4(initial) if sparse and use_profile else None

    def audit_profile(a):
        return SparseAF4.profile(SparseAF4(a).scores) if sparse else curvature_profile(a, kind)

    initial_f = f_error(state.profile(state.scores) if state else audit_profile(initial))
    current_f = initial_f if use_profile else None
    current_m = m_error(counts) if use_mix else None
    f_constant, m_constant = True, True
    current_score = initial_score = score(current_f, current_m)
    trace = [] if cfg.get("trace", False) else None
    attempted = valid = accepted = scored = 0
    scoring_seconds = 0.0
    stop = "hh_only" if variant == "HH" else "iteration_budget"
    for step in range(rounds):
        if (use_profile or use_mix) and current_score == 0:
            stop = "zero_error"
            break
        proposals, used = _switch_batch(current, proposal_rng, batch, attempts)
        attempted += used
        valid += len(proposals)
        if not proposals:
            stop = "no_proposal_found"
            break
        previous = current_score
        if not use_profile and not use_mix:
            # Random controls accept one uniform candidate per nonempty batch.
            chosen = int(select_rng.integers(len(proposals)))
            candidate_score, probability = None, 1.0
        else:
            tic = time.perf_counter()
            best = None
            for idx, (candidate, switch) in enumerate(proposals):
                new_af = state.candidate(switch) if state else None
                f = None
                if use_profile:
                    f = f_error(state.profile(new_af) if state else curvature_profile(candidate, kind))
                new_counts = _candidate_counts(counts, switch, x, k) if use_mix else None
                mix = m_error(new_counts) if use_mix else None
                f_constant &= f == current_f
                m_constant &= mix == current_m
                value = score(f, mix)
                if best is None or value < best[0]:
                    best = value, idx, f, mix, new_af, new_counts
            candidate_score, chosen, new_f, new_m, new_af, new_counts = best
            scored += len(proposals)
            scoring_seconds += time.perf_counter() - tic
            delta = candidate_score - current_score
            probability = 1.0 if delta <= 0 else float(np.exp(-delta / temperature))
        accept = probability == 1.0 or select_rng.random() < probability
        if accept:
            current, switch = proposals[chosen]
            accepted += 1
            if candidate_score is not None:
                current_score, current_f, current_m = candidate_score, new_f, new_m
                counts = new_counts
                if state:
                    state.accept(switch, new_af)
        if trace is not None:
            trace.append(
                {
                    "round": step + 1,
                    "attempted": used,
                    "valid": len(proposals),
                    "switch": list(proposals[chosen][1]),
                    "accepted": accept,
                    "score_before": previous if candidate_score is not None else None,
                    "candidate_score": candidate_score,
                    "acceptance_probability": probability,
                }
            )
    search_seconds = time.perf_counter() - search_start
    if not before:
        x = draw_nodes()
    # Sample one uniform per possible pair so common edges share the same draw
    # even if the occupied pairs differ between policies.
    u, v = np.nonzero(np.triu(current, 1))
    pairs = _pair_ids(x, u, v, k)
    uniforms = edge_rng.random(current.shape)[u, v]
    e = np.zeros(current.shape, dtype=np.int64)
    e[u, v] = e[v, u] = 1 + _draw(np.asarray(priors["edge_probs"])[pairs], uniforms)
    if not np.array_equal((e > 0).sum(1), d):
        raise AssertionError("A categorical source changed requested degrees")
    diag = {
        "variant": variant,
        "seed": int(seed),
        "preserves_labelled_degrees": True,
        "connected": True,
        "initial_error": initial_f,
        "final_error": current_f if use_profile else f_error(audit_profile(current)),
        "initial_mix_error": m_error(_mix_counts(initial, x, k)),
        "final_mix_error": m_error(_mix_counts(current, x, k)),
        "initial_score": initial_score if use_profile or use_mix else None,
        "final_score": current_score if use_profile or use_mix else None,
        "profile_kind": kind,
        "profile_scale": f_scale,
        "mix_scale": m_scale,
        "lambda_mix": weight if use_mix else 0.0,
        "profile_constant": f_constant if use_profile and scored else None,
        "mix_constant": m_constant if use_mix and scored else None,
        "node_fallbacks": int(np.sum(~np.asarray(priors["node_seen"])[lookup])),
        "edge_fallbacks": int(np.sum(~np.asarray(priors["edge_seen"])[pairs])),
        "attempted": attempted,
        "valid": valid,
        "accepted": accepted,
        "stop_reason": stop,
        "profile_scored": scored if use_profile else 0,
        "mix_scored": scored if use_mix else 0,
        "hh_adjacency_sha256": hashlib.sha256(initial.tobytes()).hexdigest(),
        "final_adjacency_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
        "initialization_seconds": init_seconds,
        "scoring_seconds": scoring_seconds,
        "search_seconds": search_seconds,
        "elapsed_seconds": time.perf_counter() - start,
    }
    if kind == "C4":
        diag.update(af4_scale=f_scale, af4_scored=diag["profile_scored"],
                    af4_constant=diag["profile_constant"])
    if trace is not None:
        diag["trajectory"] = trace
    if return_hh:
        return x, e, diag, initial
    return x, e, diag


def align_pair(x0, e0, x1, e1, config, seed):
    """Align a supervised pair. The same permutation acts on both categorical tensors."""
    variant = _variant(config)
    x0, e0 = _typed_graph(x0, e0)
    x1, e1 = _typed_graph(x1, e1)
    if x0.shape != x1.shape:
        raise ValueError("Both graphs must have the same number of nodes")
    cfg = dict(config["alignment"])
    cfg["kind"] = "degree_gw_refine"
    if variant in BINARY_POLICIES:
        cfg["beta"] = 0.0
    cfg["gamma"] = float(cfg.get("gamma", 1.0)) if variant.endswith("2") else 0.0
    cfg.setdefault("target_cache_mb", 32)
    mismatch = (x0[:, None] != x1[None, :]).astype(float)
    aligned = align_graphs(e0 > 0, e1 > 0, cfg, np.random.default_rng(int(seed)), category_cost=mismatch)
    p = aligned.permutation
    diagnostics = dict(
        aligned.diagnostics,
        permutation=p.tolist(),
        seed=int(seed),
        variant=variant,
        transport="FGW" if cfg["gamma"] else "GW",
    )
    return x1[p], e1[np.ix_(p, p)], diagnostics
