"""Verify which saved graphs are drawn and how each panel is laid out."""

import json

import networkx as nx
import numpy as np
import pytest

from af4_flow import categorical_data
from af4_flow.config import file_hash
from scripts import visualize_samples as viz


def example(root, count=12, held_out=False):
    targets = root / "data/grid/targets.npz"
    targets.parent.mkdir(parents=True)
    graphs = [nx.grid_2d_graph(3, n) for n in (3, 4, 5, 6)]
    records = []
    for k, graph in enumerate(graphs):
        i, j = np.nonzero(np.triu(nx.to_numpy_array(graph), 1))
        records.append(
            (k, np.zeros(len(graph), dtype=int), np.column_stack((i, j, np.ones_like(i))), True)
        )
    splits = dict(train=np.array([0, 1]), val=np.array([2]), test=np.array([3]))
    arrays = categorical_data._pack(
        records, splits, ["node"], ["none", "edge"], dict(name="grid", molecular=False), None
    )
    np.savez(targets, **arrays, content_sha256=categorical_data._integrity(arrays))
    folder = root / "samples/grid/C4/seed101/continuous/test-abc"
    folder.mkdir(parents=True)
    refs = np.arange(count) % 2 if not held_out else np.full(count, 2)
    sizes = np.array([len(graphs[i]) for i in refs])
    nodes = np.zeros((count, sizes.max()), dtype=int)
    sources = np.zeros((count, sizes.max(), sizes.max()), dtype=np.uint8)
    for i, (idx, n) in enumerate(zip(refs, sizes)):
        # The source has a different node order. The generated graph has no edges.
        sources[i, :n, :n] = np.roll(nx.to_numpy_array(graphs[idx]), 1, axis=(0, 1))
    samples = folder / "samples.npz"
    np.savez(
        samples,
        sample_ids=np.arange(count),
        degree_graph_indices=refs,
        num_nodes=sizes,
        source_nodes=nodes,
        source_edges=sources,
        nodes=nodes,
        edges=np.zeros_like(sources),
    )
    manifest = dict(
        flow="continuous",
        variant="C4",
        dataset_sha256=file_hash(targets),
        samples_sha256=file_hash(samples),
        generation=dict(count=count),
        node_vocab=["node"],
        edge_vocab=["none", "edge"],
    )
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder, targets


def test_draw_actual_sources_training_references_and_outputs(tmp_path):
    folder, targets = example(tmp_path)
    panels, data = viz.load_panels(folder, targets, "grid", 101, "continuous", "C4")
    selected = np.sort(np.random.default_rng(101).choice(12, 9, replace=False))
    for row, src, train, generated in zip(selected, *panels):
        assert src.index == generated.index == row
        assert train.index == row % 2
        np.testing.assert_array_equal(train.edges, data.edges[train.index])
        np.testing.assert_array_equal(src.edges, np.roll(train.edges, 1, axis=(0, 1)))
        assert not generated.edges.any() and generated.edges.shape == train.edges.shape
        coords = viz.layout(src.edges, "grid", 42)
        i, j = np.nonzero(src.edges)
        assert np.all(np.abs(coords[i] - coords[j]).sum(axis=1) == 1)

    figure = viz.make_figure(panels, data, 101, "continuous", "C4", "test")
    assert [len(s.axes) for s in figure.subfigs] == [9, 9, 9]
    for panel, graphs in zip(figure.subfigs, panels):
        for ax, graph in zip(panel.axes, graphs):
            lines, dots = ax.collections
            assert len(lines.get_segments()) == np.count_nonzero(graph.edges) // 2
            assert len(dots.get_offsets()) == len(graph.nodes)

    saved = viz.main(
        [
            "--dataset",
            "grid",
            "--seed",
            "101",
            "--flow",
            "continuous",
            "--policy",
            "C4",
            "--output",
            str(tmp_path),
        ]
    )
    assert saved == folder / "graph_comparison.png"
    assert saved.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "count,held_out,error", [(8, False, "at least 9"), (9, True, "training split")]
)
def test_reject_short_runs_and_non_training_references(tmp_path, count, held_out, error):
    folder, targets = example(tmp_path, count=count, held_out=held_out)
    with pytest.raises(ValueError, match=error):
        viz.load_panels(folder, targets, "grid", 101, "continuous", "C4")


def test_pick_split_and_exact_folder(tmp_path):
    folder, _ = example(tmp_path)
    val = folder.parent / "val-def"
    val.mkdir()
    for name in ("samples.npz", "manifest.json"):
        (val / name).touch()
    assert viz.find_run(folder.parent) == folder
    assert viz.find_run(folder.parent, split="val") == val
    assert viz.find_run(folder.parent, run="val-def") == val
    with pytest.raises(ValueError, match="No matching"):
        viz.find_run(folder.parent, run="test-unknown")
