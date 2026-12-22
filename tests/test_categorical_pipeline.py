"""End-to-end regression tests for the categorical experiment protocol."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from af4_flow import categorical_pipeline as cp
from af4_flow.categorical_data import load_dataset
from af4_flow.categorical_evaluation import _compact_histograms, _features, _kernel_mean, score_groups
from af4_flow.config import load_config
from af4_flow.data import prepare_dataset
from af4_flow.evaluation import gaussian_mmd2
from af4_flow.pipeline import train, diagnose, evaluate, generate
from af4_flow.profiling import profile_costs

ROOT = Path(__file__).resolve().parents[1]


def _config(root):
    cfg = load_config(ROOT / "configs/categorical/smoke_small.yaml")
    cfg["dataset"]["path"] = str(root / "fixture.npz")
    cfg["categorical"].update(profile_epochs=1, predictor_cache=str(root / "predictor.pt"))
    cfg["model"].update(hidden=8)
    cfg["training"].update(epochs=1)
    cfg["generation"].update(steps=3, count=3)
    cfg["source"]["iterations"] = 1
    return cfg


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_real_pairing_target_free_sampling_and_evaluation(tmp_path):
    cfg = _config(tmp_path)
    data = prepare_dataset(cfg)
    manifests, generated = [], []
    for flow in ("continuous", "discrete"):
        cfg["categorical"].update(flow=flow, variant="B2")
        run = tmp_path / flow
        checkpoint = train(cfg, run / "train")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["schema_version"] == 2
        ids = state["degree_bank_graph_indices"].numpy()
        np.testing.assert_array_equal(ids, load_dataset(data).connected_splits["train"])
        manifests.append(_read(checkpoint.parent / "manifest.json"))
        with patch.object(
            cp.data_io, "load_dataset", side_effect=AssertionError("target access")
        ), patch.object(cp.cat, "align_pair", side_effect=AssertionError("alignment at sampling")):
            samples = generate(checkpoint, run / "generation", device_name="cpu")
            replay = generate(checkpoint, run / "replay", device_name="cpu")
        generated.append(_read(samples.parent / "manifest.json"))
        with np.load(samples) as s, np.load(replay) as r:
            for field in s.files:
                np.testing.assert_array_equal(s[field], r[field])
            np.testing.assert_array_equal(s["degrees"], s["hh_adjacency"].sum(2))
            np.testing.assert_array_equal(s["degrees"], s["source_adjacency"].sum(2))
            assert np.array_equal(s["edges"] > 0, s["adjacency"])
        metrics = _read(evaluate(data, samples))
        with np.load(samples) as saved:
            same_x = (saved["nodes"] == saved["source_nodes"]).all(1)
            same_e = (saved["edges"] == saved["source_edges"]).all((1, 2))
            assert metrics["generated"]["exact_source_copy_fraction"] == (same_x & same_e).mean()
            assert metrics["generated"]["topology_source_copy_fraction"] >= same_e.mean()
        assert metrics["val_indices_sha256"] == manifests[-1]["val_subset_sha256"]
        assert metrics["source_only"]["degree_condition_exact_fraction"] == 1
        for key in ("node_type_mmd2", "edge_type_mmd2", "joint_type_mmd2"):
            assert np.isfinite(metrics["generated"][key])
        diag = _read(diagnose(checkpoint, data, run / "diagnostics.json", device_name="cpu"))
        assert diag["profile_mse"] >= 0 and diag["flow_loss"] >= 0
        with pytest.raises(FileExistsError):
            evaluate(data, samples)
        with pytest.raises(ValueError, match="unfinished"):
            train(cfg, run / "train", resume=True)
    assert not manifests[0]["predictor_reused"] and manifests[1]["predictor_reused"]
    for field in ("train_subset_sha256", "pair_sha256", "predictor_sha256", "parameters", "updates"):
        assert manifests[0][field] == manifests[1][field]
    assert generated[0]["source_sha256"] == generated[1]["source_sha256"]
    cfg["training"]["seed"] += 1
    with pytest.raises(ValueError, match="cache"):
        train(cfg, tmp_path / "bad_cache")


def test_resume_replays_after_interruption(tmp_path):
    cfg = _config(tmp_path)
    cfg["training"]["epochs"] = 2
    cfg["categorical"].update(flow="discrete")
    data = load_dataset(prepare_dataset(cfg))
    original = cp._pairs
    remaining = len(data.splits["train"]) + 1

    def interrupt(*args, **kwargs):
        nonlocal remaining
        remaining -= 1
        if remaining == 0:
            raise InterruptedError("second epoch")
        return original(*args, **kwargs)

    with patch.object(cp, "_pairs", interrupt), pytest.raises(InterruptedError):
        train(cfg, tmp_path / "resume")
    different = deepcopy(cfg)
    different["source"]["iterations"] += 1
    with pytest.raises(ValueError, match="unfinished"):
        train(different, tmp_path / "resume", resume=True)
    resumed = train(cfg, tmp_path / "resume", resume=True)
    clean = train(cfg, tmp_path / "clean")
    a, b = [torch.load(p, map_location="cpu", weights_only=True) for p in (clean, resumed)]
    torch.testing.assert_close(a["model_state"], b["model_state"], atol=0.0, rtol=0.0)
    timing = _read(resumed.parent / "manifest.json")
    assert timing["train_seconds"] > timing["invocation_seconds"]
    assert timing["train_seconds"] >= timing["flow_seconds"]
    assert (
        _read(clean.parent / "manifest.json")["pair_sha256"]
        == _read(resumed.parent / "manifest.json")["pair_sha256"]
    )


def test_structural_and_category_scores_are_separate(tmp_path):
    data = load_dataset(prepare_dataset(_config(tmp_path)))
    ids = data.splits["train"][:2]
    originals = [(data.nodes[i], data.edges[i]) for i in ids]
    perms = [(x[::-1], e[::-1, ::-1]) for x, e in originals]
    labels = [(np.zeros_like(x), (e != 0).astype(int)) for x, e in originals]
    empty = [(x, np.zeros_like(e)) for x, e in originals]
    ds = [(e > 0).sum(1) for _, e in originals]
    same, changed, absent = score_groups([perms, labels, empty], ds, data, ids, ids)
    assert same["labeled_novel_fraction"] == 0
    assert changed["novel_fraction"] == 0 and changed["labeled_novel_fraction"] == 1
    for key in ("degree", "clustering", "spectral", "af4"):
        assert same[key + "_mmd2"] < 1e-12 and changed[key + "_mmd2"] < 1e-12
    for key in ("node_type", "edge_type", "joint_type"):
        assert same[key + "_mmd2"] < 1e-12 and changed[key + "_mmd2"] > 0
    assert absent["connected_fraction"] == 0 and absent["edge_type_mmd2"] > 0


def test_boundary_eigenvalues_have_stable_bins():
    x = np.arange(5) % 2
    e = np.zeros((5, 5), dtype=int)
    e[1:, 0] = e[0, 1:] = 1
    histograms = []
    for epsilon in (-2e-15, 2e-15):
        values = np.array([0, 1 + epsilon, 1 + epsilon, 1 + epsilon, 2])
        with patch("af4_flow.categorical_evaluation._spectral_values", return_value=values):
            histograms.append(_features(x, e, 5, 2, 2)["spectral"])
    np.testing.assert_array_equal(*histograms)


def test_compact_joint_bins_and_blocked_kernel_agree_with_dense_mmd():
    rng = np.random.default_rng(72)
    labels = rng.choice([0, 1, 51, 254], size=(280, 8))
    dense = np.array([np.bincount(x, minlength=255) / len(x) for x in labels])
    compact, support = _compact_histograms([dict(joint_type=x) for x in labels], "joint_type")
    np.testing.assert_array_equal(compact, dense[:, support])
    x, y = compact[:260], compact[260:]
    actual = _kernel_mean(x, x) + _kernel_mean(y, y) - 2 * _kernel_mean(x, y)
    assert actual == pytest.approx(gaussian_mmd2(dense[:260], dense[260:]), abs=1e-12)


def test_cost_probe_with_one_size(tmp_path):
    cfg = _config(tmp_path)
    cfg["profiling"] = dict(sizes=[20], variants=["A1"], flows=["continuous"], repeats=1, steps=2)
    result = _read(profile_costs(cfg, tmp_path / "probe"))
    obs = result["measurements"][0]["observations"][0]
    assert obs["nodes"] == 20 and obs["sampling_calls"] == 2
    assert obs["training_example"] > 0 and obs["process_peak_bytes"] > 0
