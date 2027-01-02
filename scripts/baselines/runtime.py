"""Isolated upstream imports, resumable training and lossless graph exchange."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

from af4_flow.config import file_hash
from af4_flow.pipeline import seed_everything
from af4_flow.categorical_pipeline import stage_seed
from scripts.categorical_suite import read_json
from scripts.study_plan import atomic_json


def verify_repo(cfg):
    repo = Path(cfg["repo"]).resolve()
    if not (repo / ".git").exists():
        raise FileNotFoundError(f"Baseline missing: {repo}. See docs/study.md")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if git("rev-parse", "HEAD") != cfg["revision"] or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError(f"Unexpected or modified baseline revision at {repo}")
    return repo


def adapter_for(settings, name, dataset, train, device):
    cfg = deepcopy(settings)
    repo = verify_repo(cfg)
    # One interpreter per worker. Both upstream packages use top-level 'diffusion'.
    for key in ("steps", "batch_size", "epochs"):
        override = "batch" if key == "batch_size" else key
        cfg[key] = cfg.get(f"{override}_by_dataset", {}).get(dataset, cfg[key])
    for module in ("model", "diffusion", "src.diffusion_model_discrete"):
        loaded = sys.modules.get(module)
        if loaded is not None and repo not in Path(loaded.__file__).resolve().parents:
            raise RuntimeError("Run each baseline in a fresh Python process")
    sys.path[:0] = [str(repo), str(repo / "src")]
    if name == "EDGE":
        from .edge import Edge as Model
    elif name == "DiGress":
        from .digress import Digress as Model
    else:
        raise ValueError("Baseline implementation not verified")
    return Model(cfg, train, device), cfg


def _save(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def fit(adapter, cfg, train, path, epochs, seed, identity, resume):
    path.mkdir(parents=True, exist_ok=True)
    progress = path / "progress.pt"
    meta = path / "manifest.json"
    if meta.exists():
        manifest = read_json(meta)
        if manifest["identity"] != identity or any(
            file_hash(path / f"epoch_{e}.pt") != manifest["candidates"][str(e)] for e in epochs
        ):
            raise ValueError("External fit identity or checkpoints changed")
        return manifest
    completed, elapsed, history = 0, 0.0, []
    model, optimizer = adapter.model, adapter.optimizer
    if progress.exists():
        if not resume:
            raise ValueError("Interrupted baseline fit. Use --resume")
        prior = torch.load(progress, map_location="cpu", weights_only=True)
        if prior["identity"] != identity:
            raise ValueError("Incompatible restart")
        model.load_state_dict(prior["model"])
        optimizer.load_state_dict(prior["optimizer"])
        completed, elapsed, history = prior["epoch"], prior["elapsed"], prior["history"]

    def save_progress(epoch, seconds):
        _save(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                identity=identity,
                epoch=epoch,
                elapsed=seconds,
                history=history,
            ),
            progress,
        )

    start = perf_counter() - elapsed
    if not progress.exists() and hasattr(adapter, "prepare_training"):
        # A fitted prior or pretrained encoder can be expensive. Restore them
        # from the model state even if the first flow epoch was interrupted.
        adapter.prepare_training()
        save_progress(0, perf_counter() - start)
    bs = cfg["batch_size"]
    for epoch in range(completed + 1, max(epochs) + 1):
        model.train()
        seed_everything(stage_seed(seed, 80, epoch))
        order = np.random.permutation(len(train))
        total = 0.0
        for offset in range(0, len(order), bs):
            batch = [train[i] for i in order[offset : offset + bs]]
            optimizer.zero_grad(set_to_none=True)
            loss = adapter.loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite baseline loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.get("grad_clip", 10.0), error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.item() * len(batch)
        history.append(total / len(train))
        elapsed = perf_counter() - start
        if epoch in epochs:
            _save(model.state_dict(), path / f"epoch_{epoch}.pt")
        save_progress(epoch, elapsed)
    manifest = dict(
        identity=identity,
        train_seconds=elapsed,
        config=cfg,
        losses=history,
        candidates={str(e): file_hash(path / f"epoch_{e}.pt") for e in epochs},
    )
    atomic_json(meta, manifest, immutable=True)
    return manifest


def save_graphs(path, graphs, sizes):
    if len(graphs) != len(sizes):
        raise ValueError("Wrong output count")
    for a, n in zip(graphs, sizes):
        if (
            a.shape != (n, n)
            or a.diagonal().any()
            or not np.array_equal(a, a.T)
            or not np.all((a == 0) | (a == 1))
        ):
            raise ValueError("Invalid external adjacency or request size")
    np.savez_compressed(
        path,
        sample_ids=np.arange(len(sizes)),
        num_nodes=sizes,
        # Store every row, including isolated and edgeless graphs.
        adjacency=np.concatenate([a.reshape(-1) for a in graphs]).astype(np.uint8),
    )


def read_graphs(path, sizes):
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["num_nodes"], sizes) or not np.array_equal(
            archive["sample_ids"], np.arange(len(sizes))
        ):
            raise ValueError("Reordered draws or wrong size schedule")
        values = archive["adjacency"]
    if len(values) != sum(int(n) ** 2 for n in sizes):
        raise ValueError("Wrong packed adjacency length")
    start, graphs = 0, []
    for n in sizes:
        end = start + int(n) ** 2
        graphs.append(values[start:end].reshape(n, n))
        start = end
    return graphs


def sample(adapter, checkpoint, dest, cfg, degrees, seed):
    sizes = list(map(len, degrees))
    identity = dict(checkpoint=file_hash(checkpoint), seed=seed, sizes=sizes)
    if not dest.exists():
        adapter.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        adapter.model.eval()
        seed_everything(seed)
        start = perf_counter()
        graphs = []
        bs = cfg["batch_size"]
        for i in range(0, len(degrees), bs):
            graphs.extend(adapter.generate(degrees[i : i + bs]))
        elapsed = perf_counter() - start
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            save_graphs(stage / "samples.npz", graphs, sizes)
            atomic_json(
                stage / "manifest.json",
                dict(
                    identity=identity,
                    sampling_seconds=elapsed,
                    samples_sha256=file_hash(stage / "samples.npz"),
                ),
            )
            stage.rename(dest)
    manifest = read_json(dest / "manifest.json")
    path = dest / "samples.npz"
    if manifest["identity"] != identity or file_hash(path) != manifest["samples_sha256"]:
        raise ValueError("Incompatible baseline samples")
    return read_graphs(path, sizes), manifest
