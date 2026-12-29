"""One writer and one independently recoverable fit per study job."""
from __future__ import annotations

import os
import platform
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock

from af4_flow.categorical import profile_kind
from af4_flow.categorical_data import load_dataset
from af4_flow.categorical_pipeline import (
    construct_sources,
    index_hash,
    stage_seed,
    thread_budget,
    validated,
)
from af4_flow.config import file_hash
from af4_flow.paper_metrics import structure_scores, supported_rows
from af4_flow.pipeline import device_for, seed_everything
from scripts.baselines import runtime
from scripts.categorical_suite import read_json, hash_json
from scripts.paper_experiments import score_draws
from scripts.run_poc import _fit, _sample
from scripts.study_plan import (
    METHODS,
    atomic_json,
    checked,
    check_result,
    chosen,
    group,
    requests,
    signed,
)


def versions():
    result = {"python": platform.python_version()}
    for package in (
        "torch",
        "numpy",
        "scipy",
        "networkx",
        "torch-geometric",
        "torch-scatter",
        "pytorch-lightning",
        "rdkit",
        "eden-kernel",
        "fcd-torch",
    ):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            continue
    return result


def configuration(plan, job, root, epochs, device):
    spec = plan["spec"]
    name, method, seed = job["dataset"], job["method"], job["seed"]
    cfg = deepcopy(spec["molecular" if name == "qm9" else "unlabelled"])
    cfg["dataset"].update(name=name, path=plan["data"][name]["path"])
    cfg["training"].update(
        seed=seed,
        epochs=max(epochs),
        device=str(device),
        checkpoint_epochs=epochs if job["phase"] == "validation" else [],
    )
    cfg["generation"].update(seed=seed + 10000)
    cache = root / "predictors" / name / f"{profile_kind(method)}_seed{seed}.pt"
    cfg["categorical"].update(variant=method, predictor_cache=str(cache))
    if job.get("flow"):
        flow = job["flow"]
        source_dir = root / "sources" / job["phase"] / name / method / f"seed{seed}"
        cfg["categorical"].update(
            flow=flow, source_cache=str(source_dir), study=plan["fingerprint"]
        )
        cfg["generation"]["method"] = "euler" if flow == "continuous" else "categorical"
    if name in ("grid", "planar"):
        cfg["source"]["sparse_af4"] = True
    return validated(cfg)


def schedule(data, refs, mode, seed, count):
    """Replay the AF4 bank sampler, never passing reference degrees to a model."""
    train = data.connected_splits["train"]
    target = [len(data.nodes[i]) for i in refs] if mode == "sensitivity" else None
    if target is not None:
        lengths = np.array([len(data.nodes[i]) for i in train])
        pools = {n: np.flatnonzero(lengths == n) for n in set(target)}
    degrees, indices = [], []
    for i in range(count):
        rng = np.random.default_rng(stage_seed(seed, i, 30))
        pos = rng.choice(pools[target[i]]) if target is not None else rng.integers(len(train))
        idx = int(train[pos])
        indices.append(idx)
        degrees.append(rng.permutation(data.graphs[idx].sum(1, dtype=np.int64)))
    return degrees, indices


def check_order(file, indices, sizes):
    with np.load(file, allow_pickle=False) as saved:
        if (
            not np.array_equal(saved["degree_graph_indices"], indices)
            or not np.array_equal(saved["num_nodes"], sizes)
            or not np.array_equal(saved["sample_ids"], np.arange(len(sizes)))
        ):
            raise ValueError("AF4 draws do not match the training-bank schedule")


def score_batch(path, checkpoint, fit, data, job, info, epoch, request, cfg, adapter, replay):
    mode, repeat, seed, count = request
    split = "val" if mode == "val" else "test"
    ids = data.connected_splits
    refs = supported_rows(data, ids, split) if mode == "sensitivity" else ids[split]
    row = dict(
        mode=mode,
        repeat=repeat,
        draw_seed=seed,
        count=count,
        epoch=epoch,
        reference_split=split,
        reference_hash=index_hash(refs),
        reference_count=len(refs),
        retained=len(refs) / len(ids[split]),
    )
    if row["reference_hash"] != info["hashes"][mode]:
        raise ValueError("Reference mismatch")
    if not count:
        return dict(row, generated=None, reason="No test size present in training")
    degrees, indices = schedule(data, refs, mode, seed, count)
    sizes = list(map(len, degrees))
    row["schedule"] = index_hash(sizes)
    dest = path / f"epoch_{epoch}_{mode}_{repeat}"
    samples = dest / "samples.npz"
    row["samples"] = samples.relative_to(path).as_posix()
    if replay and not samples.exists():
        raise ValueError("Cannot replay missing draws")
    if job["method"] in METHODS:
        if replay:
            manifest = read_json(dest / "manifest.json")
            graphs = runtime.read_graphs(samples, sizes)
        else:
            graphs, manifest = runtime.sample(adapter, checkpoint, dest, cfg, degrees, seed)
        if manifest["identity"] != dict(checkpoint=file_hash(checkpoint), seed=seed, sizes=sizes):
            raise ValueError("Wrong baseline sampling identity")
        row.update(
            generated=structure_scores([graphs], data, refs)[0],
            samples_sha256=manifest["samples_sha256"],
            sampling_seconds=manifest["sampling_seconds"],
        )
    else:
        overrides = dict(seed=seed, count=count)
        if mode == "sensitivity":
            overrides["sizes"] = sizes
        candidate = dict(fit, checkpoint_sha256=file_hash(checkpoint))
        samples, gen = _sample(cfg, dest, checkpoint, candidate, overrides=overrides)
        if job.get("flow"):
            if (
                fit["flow"] != job["flow"]
                or gen["flow"] != job["flow"]
                or fit["variant"] != job["method"]
                or gen["variant"] != job["method"]
                or gen["network_evaluations_per_sample"] != cfg["generation"]["steps"]
            ):
                raise ValueError("Unexpected source, flow, or network evaluation budget")
            row.update(source_sha256=gen["source_sha256"], training_pairs_sha256=fit["pair_sha256"])
        check_order(samples, indices, sizes)
        scored = score_draws(cfg, data, samples, gen, candidate, split, joint_qm9=True)
        if (
            scored["reference_indices_sha256"] != row["reference_hash"]
            or scored["size_conditioned"] != (mode == "sensitivity")
            or scored["dataset_sha256"] != info["sha256"]
        ):
            raise ValueError("Scored a different archive or reference population")
        for key in (
            "source_only",
            "generated",
            "degree_hh_sha256",
            "samples_sha256",
            "sampling_seconds",
            "network_calls",
        ):
            row[key] = scored[key]
    if file_hash(samples) != row["samples_sha256"]:
        raise ValueError("Sample file was modified")
    return row


def run(root, plan, job, *, device="auto", resume=False, replay=False, stage="all"):
    if stage not in ("all", "sources", "train", "evaluate") or (
        replay and stage not in ("all", "evaluate")
    ):
        raise ValueError("Invalid study stage")
    if job not in plan["jobs"]:
        raise ValueError("Unrecognized study job")
    val = job["phase"] == "validation"
    selection = None if val else chosen(root, plan)
    selection_hash = selection and selection["fingerprint"]
    epochs = job["epochs"] if val else [selection["epochs"][group(job)]]
    path = root / job["id"]
    path.mkdir(exist_ok=True, parents=True)
    with FileLock(str(path / "worker.lock"), timeout=0):
        if replay or (path / "result.json").exists():
            old = check_result(root, plan, job, selection, files=True)
            if not replay:
                return old
        identity = dict(job=job, study=plan["fingerprint"], selection=selection_hash)
        train_dir = path / "train"
        trained = path / "trained.json"
        evaluate_only = stage == "evaluate" or replay
        if evaluate_only and not replay:
            if not trained.is_file():
                raise ValueError(
                    f"Missing training receipt for {job['id']}. Run train_model.py first."
                )
            verified = checked(trained, plan)
            if any(verified[k] != v for k, v in identity.items()) or (
                verified["fit_sha256"] != file_hash(train_dir / "manifest.json")
            ):
                raise ValueError("Changed training artifacts or job")
        elif not replay:
            atomic_json(path / "job.json", identity, immutable=True)
        name, method = job["dataset"], job["method"]
        info = plan["data"][name]
        if file_hash(info["path"]) != info["sha256"]:
            raise ValueError("Dataset changed since study initialization")
        data = load_dataset(info["path"])
        for split, ids in data.connected_splits.items():
            if index_hash(ids) != info["hashes"][split]:
                raise ValueError("Split changed")
        actual_device = device_for("cpu" if replay else device)
        if actual_device.type == "cuda":
            # Set the device used by implicit CUDA calls in the upstream samplers too.
            if actual_device.index is not None:
                torch.cuda.set_device(actual_device)
            actual_device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.reset_peak_memory_stats(actual_device)
        spec = plan["spec"]
        with thread_budget(spec["molecular" if name == "qm9" else "unlabelled"]):
            start = perf_counter()
            adapter = None
            if method in METHODS:
                if stage == "sources":
                    raise ValueError("External models use their own source process")
                cfg = spec["baselines"][method]
                if not replay:
                    seed_everything(job["seed"])
                    train = [data.graphs[i] for i in data.connected_splits["train"]]
                    adapter, cfg = runtime.adapter_for(cfg, method, name, train, actual_device)
                if evaluate_only:
                    fit = read_json(train_dir / "manifest.json")
                    if fit["identity"] != hash_json(identity):
                        raise ValueError("Wrong external model")
                else:
                    fit = runtime.fit(
                        adapter,
                        cfg,
                        train,
                        train_dir,
                        epochs,
                        job["seed"],
                        hash_json(identity),
                        resume,
                    )
                checkpoints = {e: train_dir / f"epoch_{e}.pt" for e in epochs}
            else:
                cfg = configuration(plan, job, root, epochs, actual_device)
                if stage == "sources" or (stage == "all" and job.get("flow") and not replay):
                    sources = construct_sources(cfg, data, info["sha256"], actual_device)
                    if stage == "sources":
                        return sources
                if evaluate_only:
                    fit = read_json(train_dir / "manifest.json")
                    if (
                        fit["status"] != "complete"
                        or fit["dataset_sha256"] != info["sha256"]
                        or fit["config_sha256"] != file_hash(train_dir / "config.yaml")
                    ):
                        raise ValueError("Missing or incompatible training state")
                else:
                    _, fit, _ = _fit(cfg, train_dir, resume)
                checkpoints = {
                    e: train_dir / (f"epoch_{e}.pt" if val else "best.pt") for e in epochs
                }
            rows, hashes = [], {}
            if not evaluate_only:
                receipt = signed(
                    trained, dict(identity, fit_sha256=file_hash(train_dir / "manifest.json"))
                )
            peak_bytes = fit.get("peak_cuda_bytes") or 0
            for epoch, checkpoint in checkpoints.items():
                sha = file_hash(checkpoint)
                expected = (
                    fit["checkpoint_sha256"]
                    if checkpoint.name == "best.pt"
                    else fit["candidates"][str(epoch)]
                )
                if sha != expected:
                    raise ValueError("Checkpoint mismatch")
                hashes[checkpoint.relative_to(path).as_posix()] = sha
                if stage == "train":
                    continue
                for request in requests(job, spec, info):
                    row = score_batch(
                        path, checkpoint, fit, data, job, info, epoch, request, cfg, adapter, replay
                    )
                    rows.append(row)
                    if actual_device.type == "cuda":
                        # AF4 resets its CUDA counters at the start of every batch.
                        peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(actual_device))
                        if row["count"] and method not in METHODS:
                            gen = read_json((path / row["samples"]).parent / "manifest.json")
                            peak_bytes = max(peak_bytes, gen["peak_cuda_bytes"] or 0)
            if stage == "train":
                return receipt
            if replay:
                if rows != old["rows"]:
                    raise ValueError(f"Replay scores differ for {job['id']}")
                return old
            record = dict(
                identity,
                checkpoints=hashes,
                rows=rows,
                device=str(actual_device),
                train_seconds=fit["train_seconds"],
                source_seconds=fit.get("source_seconds"),
                training_device=fit.get("device", str(actual_device)),
                elapsed=perf_counter() - start + (fit["train_seconds"] if evaluate_only else 0),
                peak_device_bytes=peak_bytes if actual_device.type == "cuda" else None,
                hardware=(
                    torch.cuda.get_device_name(actual_device)
                    if actual_device.type == "cuda"
                    else platform.processor() or platform.machine()
                ),
                visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                versions=versions(),
            )
            return signed(path / "result.json", record)
