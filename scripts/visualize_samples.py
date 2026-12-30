#!/usr/bin/env python3
"""Save nine matched source, training and generated graphs from a stage 4 run."""

import argparse
import json
from pathlib import Path
import sys
from typing import NamedTuple

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from af4_flow.categorical_data import load_dataset
from af4_flow.config import file_hash


PANELS = (
    ("(a)  Source graphs", "#305F9E"),
    ("(b)  Training graphs", "#AC5321"),
    ("(c)  Generated graphs", "#00766B"),
)
ELEMENTS = {
    "C": "#354759",
    "N": "#3166BF",
    "O": "#C13D40",
    "F": "#21805D",
    "S": "#A46C00",
    "Cl": "#40801D",
    "Br": "#99502C",
}


class Graph(NamedTuple):
    index: int
    nodes: np.ndarray
    edges: np.ndarray


def find_run(base, split=None, run=None):
    """Prefer test draws. Allow an exact folder name for a previous configuration."""
    for part in (split,) if split else ("test", "val"):
        choices = [
            p
            for p in base.glob(f"{part}-*/samples.npz")
            if (run is None or p.parent.name == run) and p.with_name("manifest.json").is_file()
        ]
        if choices:
            latest = max(choices, key=lambda p: (p.stat().st_mtime_ns, p.parent.name))
            if len(choices) > 1:
                print(f"Using the newest {part} sample archive. Select another with --run.")
            return latest.parent
    raise ValueError(
        f"No matching samples and manifest under {base}. Check the run or run stage 4."
    )


def load_panels(folder, targets, dataset, seed, flow, policy):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    archive = folder / "samples.npz"
    if (manifest["flow"], manifest["variant"]) != (flow, policy):
        raise ValueError("Flow or construction policy differs from the generation manifest")
    if (
        file_hash(targets) != manifest["dataset_sha256"]
        or file_hash(archive) != manifest["samples_sha256"]
    ):
        raise ValueError("Prepared dataset or samples differ from the generation manifest")
    split = folder.name.split("-")[0]
    metrics = folder / f"metrics_{split}.json"
    if metrics.is_file():
        scores = json.loads(metrics.read_text(encoding="utf-8"))
        if scores["seed"] != seed or scores["samples_sha256"] != manifest["samples_sha256"]:
            raise ValueError("Model seed or sample archive differs from the saved evaluation")
    data = load_dataset(targets)
    if (data.metadata["name"], data.node_vocab, data.edge_vocab) != (
        dataset,
        manifest["node_vocab"],
        manifest["edge_vocab"],
    ):
        raise ValueError("Incompatible dataset or category vocabulary")

    with np.load(archive, allow_pickle=False) as saved:
        count = len(saved["num_nodes"])
        if count != manifest["generation"]["count"]:
            raise ValueError("Sample count differs from the generation manifest")
        if count < 9:
            raise ValueError(
                f"Found {count} draws. Run stage 4 with generation.count of at least 9."
            )
        # Select before inspecting graph quality. Keep disconnected and unchanged outputs.
        rows = np.sort(np.random.default_rng(seed).choice(count, 9, replace=False))
        sizes = saved["num_nodes"][rows]
        draws = saved["sample_ids"][rows]
        if len(np.unique(draws)) != 9:
            raise ValueError("The selected sample IDs are not unique")
        refs = saved["degree_graph_indices"][rows]
        if not np.isin(refs, data.connected_splits["train"]).all():
            raise ValueError("A degree reference falls outside the connected training split")
        training = [Graph(int(i), data.nodes[i], data.edges[i]) for i in refs]
        if any(len(g.nodes) != n for g, n in zip(training, sizes)):
            raise ValueError("Sample and training graph sizes disagree")

        def read_graphs(prefix):
            nodes = saved[prefix + "nodes"][rows]
            edges = saved[prefix + "edges"][rows]
            return [
                Graph(int(i), x[:n], e[:n, :n]) for i, n, x, e in zip(draws, sizes, nodes, edges)
            ]

        source, generated = read_graphs("source_"), read_graphs("")
        for src, ref in zip(source, training):
            if not np.array_equal(
                np.sort((src.edges != 0).sum(1)), np.sort((ref.edges != 0).sum(1))
            ):
                raise ValueError("Source degree sequence differs from the training reference")
    return (source, training, generated), data


def layout(edges, dataset, seed):
    graph = nx.from_numpy_array(edges != 0)
    n = len(graph)
    if dataset in ("grid", "grid_55"):
        # The sampler permutes nodes. Use lattice coordinates only for a verified grid.
        for h in range(2, int(np.sqrt(n)) + 1):
            w = n // h
            if h * w == n and graph.number_of_edges() == 2 * n - h - w:
                mapping = nx.vf2pp_isomorphism(graph, nx.grid_2d_graph(w, h))
                if mapping is not None:
                    return np.array([mapping[i] for i in range(n)], dtype=float)
    if graph.number_of_edges() == 0:
        pos = nx.circular_layout(graph)
    elif n <= 35 and nx.is_connected(graph):
        pos = nx.kamada_kawai_layout(graph)
    else:
        pos = nx.spring_layout(graph, seed=seed, iterations=85)
    return np.array([pos[i] for i in range(n)])


def draw_graph(ax, graph, data, seed, panel):
    index, nodes, edges = graph
    n = len(nodes)
    u, v = np.nonzero(np.triu(edges, 1))
    m = len(u)
    xy = layout(edges, data.metadata["name"], (seed + index) % 2**32)
    xy -= (xy.max(0) + xy.min(0)) / 2
    xy /= max(np.ptp(xy, axis=0).max(), 1e-8)
    segments = xy[np.column_stack((u, v))]
    accent = PANELS[panel][1]
    node_colors = edge_colors = accent
    linewidth = np.clip(5.8 / np.sqrt(n), 0.32, 1.4)
    opacity = np.clip(1.25 * n / max(m, 1), 0.025, 0.8)
    size = np.clip(1150 / n, 2, 58)
    symbols = []
    if data.metadata["molecular"]:
        symbols = [data.node_vocab[i][0] for i in nodes]
        node_colors = [ELEMENTS.get(s, "#845A99") for s in symbols]
        edge_colors = "#43566A"
        size = min(155, 1380 / n)
        # Keep raw molecular predictions drawable even if they fail sanitization.
        for k, bond in enumerate(data.edge_vocab[1:], 1):
            lines = segments[edges[u, v] == k]
            order = {"double": 2, "triple": 3}.get(bond, 1)
            delta = lines[:, 1] - lines[:, 0]
            normal = np.column_stack((-delta[:, 1], delta[:, 0]))
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
            for offset in np.arange(order) - (order - 1) / 2:
                ax.add_collection(
                    LineCollection(
                        lines + offset * 0.022 * normal[:, None],
                        colors=edge_colors,
                        linewidths=1.1,
                        linestyles="dashed" if bond == "aromatic" else "solid",
                        alpha=opacity,
                    )
                )
    else:
        if len(data.node_vocab) > 1:
            # The categorical SBM has two node roles and two present edge types.
            node_colors = np.array(["#1D658E", "#BD5826"])[nodes]
            edge_colors = np.array(["#427FA3", "#CF7B47"])[edges[u, v] - 1]
        ax.add_collection(
            LineCollection(segments, colors=edge_colors, linewidths=linewidth, alpha=opacity)
        )
    ax.scatter(*xy.T, s=size, c=node_colors, edgecolors="white", linewidths=0.18, zorder=2)
    if symbols and n <= 15:
        for (x, y), symbol in zip(xy, symbols):
            ax.text(
                x, y, symbol, ha="center", va="center", fontsize=6.5, weight="bold", color="white"
            )
    limit = 0.59 if n <= 15 else 0.535
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.set_axis_off()
    kind = "Graph" if panel == 1 else "Draw"
    units = "edge" if m == 1 else "edges"
    ax.text(
        0.5,
        -0.02,
        f"{kind} {index} · {n} nodes · {m} {units}",
        ha="center",
        va="top",
        transform=ax.transAxes,
        fontsize=7,
        color="#394A60",
    )


def make_figure(panels, data, seed, flow, policy, split):
    fig = Figure(figsize=(20, 8.4), facecolor="white")
    FigureCanvasAgg(fig)
    name = data.metadata["name"]
    title = (
        name.replace("_", " ").title()
        if name in ("community", "grid", "grid_55", "ego", "planar")
        else name.replace("_", " ").upper()
    )
    fig.text(0.018, 0.945, title, fontsize=22, weight="bold", va="center", color="#182D45")
    if name.startswith("sbm_"):
        fig.text(
            0.35,
            0.945,
            "Node role 0  /  Edge type 1",
            color="#1D658E",
            fontsize=10,
            ha="center",
            va="center",
        )
        fig.text(
            0.52,
            0.945,
            "Node role 1  /  Edge type 2",
            color="#BD5826",
            fontsize=10,
            ha="center",
            va="center",
        )
    fig.text(
        0.982,
        0.945,
        f"{policy}    /    {flow.title()} flow    /    Seed {seed}    /    {split.title()}",
        fontsize=12,
        ha="right",
        va="center",
        color="#394A60",
    )
    subfigures = fig.subfigures(1, 3, wspace=0)
    for col, (panel, (label, color), graphs) in enumerate(zip(subfigures, PANELS, panels)):
        panel.text(0.055, 0.885, label, color=color, va="top", weight="bold", fontsize=15)
        panel.add_artist(
            Line2D(
                [0.055, 0.945], [0.84, 0.84], color=color, lw=1.1, transform=panel.transSubfigure
            )
        )
        axes = panel.subplots(3, 3)
        panel.subplots_adjust(
            left=0.055, right=0.945, top=0.817, bottom=0.054, hspace=0.23, wspace=0.09
        )
        for ax, graph in zip(axes.flat, graphs):
            draw_graph(ax, graph, data, seed, col)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=str.lower)
    parser.add_argument("--seed", required=True, type=int, help="Training seed")
    parser.add_argument("--flow", required=True, choices=("continuous", "discrete"))
    parser.add_argument("--policy", "--construction-policy", required=True, help="e.g. C4 or B2")
    parser.add_argument(
        "--output",
        "--output-dir",
        "--root",
        type=Path,
        default=Path("outputs/pipeline"),
        help="Pipeline output directory",
    )
    parser.add_argument("--split", choices=("test", "val"), help="Prefer test when both exist")
    parser.add_argument("--run", help="Exact sample folder name, e.g. test-5f41daad7237")
    parser.add_argument(
        "--save",
        type=Path,
        help="PNG, PDF or SVG path. Default is graph_comparison.png beside samples.npz",
    )
    args = parser.parse_args(argv)
    policy = "random" if args.policy.lower() == "random" else args.policy.upper()
    base = args.output / "samples" / args.dataset / policy / f"seed{args.seed}" / args.flow
    targets = args.output / "data" / args.dataset / "targets.npz"
    try:
        folder = find_run(base, args.split, args.run)
        dest = args.save or folder / "graph_comparison.png"
        if dest.suffix.lower() not in {".png", ".pdf", ".svg"}:
            raise ValueError("Choose a .png, .pdf or .svg file for --save")
        panels, data = load_panels(folder, targets, args.dataset, args.seed, args.flow, policy)
        print("Samples", folder / "samples.npz")
        fig = make_figure(panels, data, args.seed, args.flow, policy, folder.name.split("-")[0])
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=200)
        print("Figure", dest)
        return dest
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
