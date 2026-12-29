"""Validation source diagnostic. Run from the repository root. Writes CSV to stdout."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path("src").resolve()))
from af4_flow.categorical import build_source
from af4_flow.categorical_data import load_dataset
from af4_flow.categorical_pipeline import stage_seed
from af4_flow.config import file_hash
from af4_flow.curvature import af4_profile
from af4_flow.models import ProfilePredictor

DATASETS = ("sbm_50", "qm9")


@torch.no_grad()
def diagnose(name):
    run = Path("outputs/discrete_manuscript") / name
    metrics = json.loads((run / "metrics_val.json").read_text(encoding="utf8"))
    path = run / "train/best.pt"
    fit = json.loads((run / "train/manifest.json").read_text(encoding="utf8"))
    assert file_hash(path) == metrics["checkpoint_sha256"] == fit["checkpoint_sha256"]
    assert metrics["flow"] == fit["flow"] == "discrete" and metrics["variant"] == "B2"
    assert metrics["seed"] == 7 and metrics["reference_split"] == "val"
    assert file_hash(run / "generation/samples.npz") == metrics["samples_sha256"]
    state = torch.load(path, weights_only=True, map_location="cpu")
    cfg = state["config"]
    data_path = Path(cfg["dataset"]["path"])
    assert file_hash(data_path) == state["dataset_sha256"] == metrics["dataset_sha256"]
    data = load_dataset(data_path)
    train = state["degree_bank_graph_indices"].numpy()
    val = data.connected_splits["val"]
    assert set(train) <= set(data.connected_splits["train"]) and not set(train) & set(val)
    predictor = ProfilePredictor(cfg["model"]["hidden"])
    predictor.load_state_dict(state["profile_state"])
    predictor.eval()
    rows = []
    for idx in val:
        d = data.graphs[idx].sum(1, dtype=np.int64)
        prediction = predictor(torch.tensor(d, dtype=torch.float32)).numpy()
        seed = stage_seed(7, int(idx), 31)
        candidates = {}
        for variant in ("A1", "C1", "B2", "C2"):
            spec = dict(cfg, categorical=dict(cfg["categorical"], variant=variant))
            x, e, _, h = build_source(d, prediction, state["priors"], spec, seed, return_hh=True)
            if variant == "A1":
                candidates["HH"] = h
                shared_x = x
            assert np.array_equal(candidates["HH"], h) and np.array_equal(shared_x, x)
            candidates[variant] = e > 0
        # Only this scoring step needs the held-out curvature profile.
        exact = data.profiles[idx].astype(float)
        row = {"predictor": np.mean((prediction - exact)**2)}
        for key, a in candidates.items():
            assert np.array_equal(a.sum(1), d)
            row[key] = np.mean((af4_profile(a) - exact)**2)
        rows.append(row)
    result = dict(dataset=name, val_rows=len(rows))
    for key in rows[0]:
        result[key] = float(np.mean([r[key] for r in rows]))
    for guided, control in (("A1", "C1"), ("B2", "C2")):
        delta = np.array([r[guided] - r[control] for r in rows])
        result[guided + "_minus_" + control] = float(delta.mean())
        for label, values in (("wins", delta < 0), ("ties", delta == 0), ("losses", delta > 0)):
            result[guided + "_" + label] = int(values.sum())
    # Verify the decoded counts against raw sample arrays, independently of summaries.
    with np.load(run / "generation/samples.npz", allow_pickle=False) as saved:
        edges, src = saved["edges"], saved["source_edges"]
        topology = ((edges > 0) == (src > 0)).all(axis=(1, 2))
        copied = ((edges == src).all(axis=(1, 2)) &
                  (saved["nodes"] == saved["source_nodes"]).all(axis=1))
        assert int(topology.sum()) == metrics["topology_source_copies"]
        assert int(copied.sum()) == metrics["exact_source_copies"]
        degrees = saved["degrees"]
        assert np.array_equal((src > 0).sum(1), degrees)
        exact = ((edges > 0).sum(1) == degrees).all(1)
        assert np.all(exact[topology])
        result.update(draws=len(src), exact_source_degree_count=len(src),
                      exact_output_degree_count=int(exact.sum()),
                      topology_copies=int(topology.sum()), typed_copies=int(copied.sum()))
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    writer = None
    for name in DATASETS:
        record = diagnose(name)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=record, lineterminator="\n")
            writer.writeheader()
        writer.writerow(record)
        sys.stdout.flush()
