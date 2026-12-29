#!/usr/bin/env python3
"""Make a disposable CPU rehearsal with six cycles, optionally tiny real QM9 rows."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from af4_flow import categorical_data as data
from scripts import study_plan


def archive(directory, name, rows, nodes, edges):
    ids = dict(train=np.arange(3), val=np.array([3]), test=np.array([4, 5]))
    arrays = data._pack(rows, ids, nodes, edges, dict(name=name, molecular=name == "qm9"), None)
    path = directory / (name + ".npz")
    np.savez(path, **arrays, content_sha256=data._integrity(arrays))
    return str(path)


def fixture(directory, *, external=False, qm9=False, dual=False):
    directory.mkdir(parents=True, exist_ok=False)
    filename = "study.yaml" if dual else "study_v1.yaml"
    spec = yaml.safe_load((ROOT / "configs/paper" / filename).read_text())
    if dual:
        spec["primary_samples"] = 8
    rows = []
    for i, n in enumerate((5, 6, 7, 6, 5, 8)):
        edges = [(j, j + 1, 1) for j in range(n - 1)] + [(0, n - 1, 1)]
        rows.append((i, np.zeros(n, dtype=np.int32), np.array(sorted(edges), dtype=np.int32), True))
    archive(directory, "community", rows, ["node"], ["none", "edge"])
    spec.update(
        rehearsal=True,
        benchmarks=str(directory),
        validation_seeds=[37],
        reporting_seeds=[101, 211],
        datasets={"community": [1, 2, 3]},
        validation_batches=1,
    )
    if external:
        for method, cfg in spec["baselines"].items():
            cfg.update(epochs=[1, 2, 3], batch_size=3)
        spec["baselines"]["DiGress"].update(layers=1, steps=4, width=32)
        spec["baselines"]["EDGE"].update(dim=16, heads=[2, 1])
    else:
        spec["baselines"] = {}
    if qm9:
        original = data.load_dataset(ROOT / "data/af4/categorical/qm9.npz")
        rows = []
        for i in np.concatenate(
            [original.connected_splits[k][:n] for k, n in (("train", 3), ("val", 1), ("test", 2))]
        ):
            a = original.edges[i]
            u, v = np.nonzero(np.triu(a))
            triples = np.column_stack([u, v, a[u, v]]).astype(np.int32)
            rows.append((int(i), original.nodes[i], triples, True))
        archive(directory, "qm9", rows, original.node_vocab, original.edge_vocab)
        spec["qm9"].update(epochs=[1, 2, 3], attempts=64)
    else:
        spec.pop("qm9")
    for key, filename in (("unlabelled", "unlabelled.yaml"), ("molecular", "qm9.yaml")):
        updated = dict(
            extends=str(ROOT / "configs/paper" / filename),
            training=dict(batch_size=2),
            model=dict(hidden=8, layers=1),
            source=dict(iterations=1, batch_size=2, proposal_attempts=12),
            categorical=dict(profile_epochs=1),
            generation=dict(steps=2),
        )
        if key == "molecular":
            updated["dataset"] = dict(path=str(directory / "qm9.npz"))
        (directory / filename).write_text(yaml.safe_dump(updated), encoding="utf8")
    config = directory / "fixture.yaml"
    config.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf8")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--qm9", action="store_true")
    args = parser.parse_args()
    config = fixture(args.root / "fixture", external=args.external, qm9=args.qm9, dual=True)
    manifest = study_plan.build(config)
    study_plan.atomic_json(args.root / "manifest.json", manifest, immutable=True)
    print("Rehearsal only. No publishable results.", len(manifest["jobs"]), "fits")
