"""Training sources shared by flow variants, one compressed shard per epoch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from filelock import FileLock

from .config import file_hash, write_json


def _commit(path, value):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, value)
    tmp.replace(path)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_bank(cfg, fingerprint, train_hash):
    """Validate the source identity before opening any training output."""
    spec = cfg["categorical"]
    folder = Path(spec["source_cache"])
    path = folder / "manifest.json"
    if not path.is_file():
        raise ValueError(f"Missing training sources at {folder}. Run construct_sources.py first.")
    bank = json.loads(path.read_text(encoding="utf8"))
    checksum = bank.pop("fingerprint")
    if (
        checksum != _digest(bank)
        or bank["identity"] != identity(cfg, fingerprint, train_hash)
        or len(bank["epochs"]) != bank["identity"]["epochs"]
    ):
        raise ValueError("Changed or incompatible training sources")
    if file_hash(spec["predictor_cache"]) != bank["predictor_file_sha256"]:
        raise ValueError("Source predictor has changed")
    bank["fingerprint"] = checksum
    return bank


def identity(cfg, fingerprint, train_hash):
    spec = cfg["categorical"]
    training = cfg["training"]
    return dict(
        schema=1,
        study=spec["study"],
        dataset=fingerprint,
        train=train_hash,
        policy=spec["variant"],
        source=cfg["source"],
        mixing=spec.get("lambda_mix"),
        seed=training["seed"],
        epochs=spec.get("source_epochs", training["epochs"]),
    )


def _save_epoch(path, ids, sizes, epoch, draw, trace_limit):
    # Variable-length upper triangles preserve edge classes and avoid dense padding.
    nodes = np.empty(int(sizes.sum()), dtype=np.int32)
    edges = np.empty(int((sizes * (sizes - 1) // 2).sum()), dtype=np.uint8)
    errors = np.empty(len(ids), dtype=np.float64)
    audits = {}
    a = b = 0
    for j, idx in enumerate(ids):
        x, e, audit, errors[j] = draw(int(idx), epoch)
        n = len(x)
        if n != sizes[j] or e.shape != (n, n) or e.min() < 0 or e.max() > 255:
            raise ValueError("Invalid categorical source")
        m = n * (n - 1) // 2
        nodes[a : a + n] = x
        edges[b : b + m] = e[np.triu_indices(n, 1)]
        if j < trace_limit:
            audits[str(idx)] = audit
        a += n
        b += m
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            ids=ids,
            sizes=sizes,
            nodes=nodes,
            edges=edges,
            errors=errors,
            audits=json.dumps(audits, allow_nan=False),
        )
    tmp.replace(path)


def construct(cfg, data, ids, fingerprint, train_hash, setup):
    """Only the owner of this lock builds sources, even across two GPU workers."""
    spec = cfg["categorical"]
    folder = Path(spec["source_cache"])
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "build.lock")):
        if (folder / "manifest.json").is_file():
            return read_bank(cfg, fingerprint, train_hash)
        start = perf_counter()
        key = identity(cfg, fingerprint, train_hash)
        progress = folder / "progress.json"
        prior = json.loads(progress.read_text(encoding="utf8")) if progress.exists() else None
        if prior and prior["identity"] != key:
            raise ValueError("Incompatible interrupted source generation")
        priors, predictor_sha, draw = setup()
        bank = dict(
            identity=key,
            priors=priors,
            predictor_sha256=predictor_sha,
            predictor_file_sha256=file_hash(spec["predictor_cache"]),
            epochs={},
        )
        seconds = 0.0
        if prior:
            if any(
                prior[k] != bank[k] for k in ("priors", "predictor_sha256", "predictor_file_sha256")
            ):
                raise ValueError("Source predictor or priors changed on restart")
            bank["epochs"] = prior["epochs"]
            seconds = prior["seconds"]
        sizes = np.array([len(data.nodes[i]) for i in ids], dtype=np.int64)
        for epoch in range(1, key["epochs"] + 1):
            name = f"epoch_{epoch}.npz"
            if name in bank["epochs"]:
                if file_hash(folder / name) != bank["epochs"][name]:
                    raise ValueError("Changed source shard")
                continue
            _save_epoch(folder / name, ids, sizes, epoch - 1, draw, spec["trace_limit"])
            bank["epochs"][name] = file_hash(folder / name)
            bank["seconds"] = seconds + perf_counter() - start
            _commit(progress, bank)
            print(f"Sources {key['policy']} epoch {epoch}/{key['epochs']}", flush=True)
        bank["fingerprint"] = _digest(bank)
        _commit(folder / "manifest.json", bank)
        return bank


class EpochSources:
    """Read one verified shard and expose its graphs in shuffled training order."""

    def __init__(self, cfg, bank, ids, epoch):
        # Standalone source construction can prepare a fixed bank before the
        # training duration is known. Publication jobs still use one per epoch.
        epoch = (epoch - 1) % bank["identity"]["epochs"] + 1
        name = f"epoch_{epoch}.npz"
        path = Path(cfg["categorical"]["source_cache"]) / name
        if file_hash(path) != bank["epochs"][name]:
            raise ValueError(f"Changed source shard {name}")
        with np.load(path, allow_pickle=False) as arrays:
            if not np.array_equal(arrays["ids"], ids):
                raise ValueError("Training source graph order changed")
            sizes = arrays["sizes"]
            self.node_offsets = np.r_[0, sizes.cumsum()]
            self.edge_offsets = np.r_[0, (sizes * (sizes - 1) // 2).cumsum()]
            self.nodes = arrays["nodes"]
            self.edges = arrays["edges"]
            self.errors = arrays["errors"]
            self.audits = json.loads(str(arrays["audits"]))
        self.positions = {int(idx): j for j, idx in enumerate(ids)}

    def __getitem__(self, idx):
        j = self.positions[int(idx)]
        a, b = self.node_offsets[j : j + 2]
        c, d = self.edge_offsets[j : j + 2]
        x = self.nodes[a:b].astype(np.int64)
        edges = np.zeros((len(x), len(x)), dtype=np.int64)
        edges[np.triu_indices(len(x), 1)] = self.edges[c:d]
        return x, edges + edges.T, self.audits.get(str(idx)), float(self.errors[j])
