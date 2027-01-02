"""Fit Flowette source topologies on the project's connected training graphs."""

from collections import Counter
import random

import networkx as nx
import numpy as np


def training_statistics(data):
    """Keep edge budgets and categorical marginals independent of the topology fit cap."""
    import fm_graphex.config as cfg
    from af4_flow.categorical_molecules import BONDS

    edge_counts = {}
    nodes = np.zeros(len(data.node_vocab), dtype=np.int64)
    bonds = np.zeros(len(data.edge_vocab), dtype=np.int64)
    limits = np.zeros(len(nodes))
    molecular = data.metadata["molecular"]
    if molecular:
        if data.edge_vocab != BONDS:
            raise ValueError("Flowette requires the project bond order vocabulary")
        orders = np.r_[0.0, cfg.BOND_ORDERS.numpy()]
    for i in data.connected_splits["train"]:
        e = data.edges[i]
        n = len(e)
        m = int(np.count_nonzero(e)) // 2
        edge_counts.setdefault(n, []).append(m)
        if len(nodes) == 1 and len(bonds) == 2:
            nodes[0] += n
            bonds[1] += m
            continue
        x = data.nodes[i]
        nodes += np.bincount(x, minlength=len(nodes))
        bonds += np.bincount(e[e != 0], minlength=len(bonds)) // 2
        if molecular:
            # Each project label already encodes element, charge and hydrogen count.
            np.maximum.at(limits, x, orders[e].sum(axis=1))
    if not bonds.sum():
        raise ValueError("Flowette requires training graphs with edges")
    return dict(
        edge_counts=edge_counts,
        node_counts=nodes.tolist(),
        bond_counts=bonds[1:].tolist(),
        valence_limits=limits.tolist(),
    )


def resolve_prior(dataset, mode):
    if mode == "auto":
        if dataset == "ego":
            return "ego"
        if dataset == "community" or dataset.startswith("sbm_"):
            return "sbm"
        if dataset in ("collab", "imdb_binary"):
            return "hub"
        if dataset in ("mutag", "qm9", "zinc", "peptides"):
            return "rings"
        return "sparse"
    if mode not in ("ego", "sbm", "hub", "rings", "sparse"):
        raise ValueError("Choose a Flowette prior from auto, ego, sbm, hub, rings or sparse")
    return mode


def fit_prior(data, mode, seed, limit=None):
    """Return serializable parameters. No upstream dataset or cycle files are read."""
    name = data.metadata["name"]
    mode = resolve_prior(name, mode)
    ids = data.connected_splits["train"]
    if not len(ids):
        raise ValueError("Flowette requires connected training graphs")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("Flowette prior fit limit must be a positive integer or null")
        if limit < len(ids):
            ids = np.random.default_rng(seed).choice(ids, limit, replace=False)
    prior = dict(mode=mode, fit_count=len(ids))
    graphs = (data.graphs[i] for i in ids)
    if mode == "hub":
        # Fit the residual edge density after removing the highest-degree node.
        densities = []
        for a in graphs:
            n = len(a)
            d = a.sum(1)
            remaining = int(d.sum()) - 2 * int(d.max())
            densities.append(remaining / ((n - 1) * (n - 2)) if n > 2 else 0.0)
        return dict(prior, densities=densities)
    if mode == "sparse":
        return dict(prior, mean_degree=float(np.mean([a.sum() / len(a) for a in graphs])))
    if mode == "rings":
        basis = nx.minimum_cycle_basis if name == "mutag" else nx.cycle_basis
        pool = {}
        edges = possible = 0
        for a in graphs:
            edges += int(a.sum()) // 2
            possible += len(a) * (len(a) - 1) // 2
            counts = Counter(map(len, basis(nx.from_numpy_array(a))))
            pool.setdefault(len(a), []).append(dict(sorted(counts.items())))
        return dict(prior, rings=pool, density=edges / possible if possible else 0.1)

    from fm_graphex.data import synthetic_graphex_noise as syn

    examples = [syn.nx_to_pyg_graph(nx.from_numpy_array(a)) for a in graphs]
    if mode == "ego":
        pool = syn.load_ego_ring_pool("", train_dataset=examples, fallback_max_graphs=len(ids))
        return dict(prior, rings=pool)
    mixture = syn.estimate_sbm_mixture_from_train(examples, seed=seed)
    return dict(
        prior,
        blocks={
            k: dict(weight=mixture.pk[k], pi=p.pi.tolist(), matrix=p.P.tolist())
            for k, p in mixture.params.items()
        },
    )


def _hub(n, density):
    # Mix adjacent block counts so two non-hub nodes share a clique with
    # probability equal to the sampled residual density.
    if density:
        k = max(1, int(1 / density))
        p = (density - 1 / (k + 1)) / (1 / k - 1 / (k + 1))
        k += int(np.random.rand() > p)
        labels = np.random.randint(k, size=n)
        a = labels[:, None] == labels[None, :]
    else:
        a = np.zeros((n, n), dtype=bool)
    hub = np.random.randint(n)
    a[hub, :] = a[:, hub] = True
    np.fill_diagonal(a, False)
    return nx.from_numpy_array(a)


def _sparse(n, degree):
    """Size-dependent block prior. Reserve k - 1 edges for bridges."""
    from fm_graphex.data import synthetic_graphex_noise as syn

    k = max(1, round(n / (degree + 2)))
    p = np.clip((n * degree - 2 * (k - 1)) * k / (n * (n - 1)), 0, 1)
    if n < 100:
        params = syn.SBMParams(k, np.ones(k) / k, p * np.eye(k))
        return syn.nx_to_pyg_graph(syn.sample_sbm_noise_graph_for_k(params, n))

    # On larger graphs the upstream SBM bridge search rescans every pair of
    # vertices for each bridge. Use its linear component repair instead.
    import igraph as ig

    labels = np.sort(np.random.randint(k, size=n))
    u, v = np.triu_indices(n, 1)
    keep = (labels[u] == labels[v]) & (np.random.rand(len(u)) < p)
    graph = ig.Graph(n, list(zip(u[keep], v[keep])))
    return syn.igraph_to_pyg_simple(syn.ensure_exact_connected_node_count(graph, n))


def sample_source(prior, n, *, target_blocks=None):
    """Draw a connected n-node PyG topology using the enclosing stage's RNGs."""
    from fm_graphex.data import synthetic_graphex_noise as syn

    n = int(n)
    if n < 1:
        raise ValueError("A Flowette source must have at least one vertex")
    if n == 1:
        return syn.nx_to_pyg_graph(nx.empty_graph(1))
    mode = prior["mode"]
    if mode == "hub":
        return syn.nx_to_pyg_graph(_hub(n, random.choice(prior["densities"])))
    if mode == "sparse":
        return _sparse(n, prior["mean_degree"])
    if mode == "sbm":
        blocks = prior["blocks"]
        k = target_blocks
        if k is None:
            k = syn.sample_k_from_pk({k: p["weight"] for k, p in blocks.items()})
        p = blocks[k]
        params = syn.SBMParams(k, np.asarray(p["pi"]), np.asarray(p["matrix"]))
        return syn.nx_to_pyg_graph(syn.sample_sbm_noise_graph_for_k(params, n))
    if mode == "ego":
        return syn.sample_graphette_noise_batch(syn.get_ego_graphon(), [n], prior["rings"])[0]
    if mode == "rings":
        from fm_graphex.data.graphex_sampling import generate_graph_from_graphex

        pool = prior["rings"]
        size = min(pool, key=lambda k: (abs(k - n), k))
        # Flowette's molecular graphon is constant. One cell gives the same law.
        graphon = np.array([[prior["density"]]])
        graph = generate_graph_from_graphex(graphon, n, None, ring_sizes=random.choice(pool[size]))
        return syn.igraph_to_pyg_simple(graph)
    raise ValueError(f"Unknown Flowette prior {mode!r}")
