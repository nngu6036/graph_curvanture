"""Bounded cost probe for the categorical pipeline, never a quality benchmark."""
from __future__ import annotations

from copy import deepcopy
import platform
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
import torch

from . import categorical_data as data_io
from .categorical import fit_priors
from .categorical_evaluation import score_groups
from .categorical_pipeline import (
    _pairs,
    _train_predictor,
    make_network,
    stage_seed,
    thread_budget,
    validated,
)
from .config import file_hash, write_json
from .flows import flow_losses, sample
from .pipeline import device_for, seed_everything, synchronize


def _peak_rss():
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return int(info.peak_wset)
    import resource

    unit = 1 if platform.system() == "Darwin" else 1024
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit)


def _probe(cfg, data, train, idx, ref, predictor, priors, network, device):
    def now():
        synchronize(device)
        return perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    flow = cfg["categorical"]["flow"]
    seed = stage_seed(cfg["training"]["seed"], int(idx), 80)
    start = now()
    cpu_start = process_time()
    a, b, d, audit, pairs = _pairs(data, idx, cfg, predictor, priors, seed, device)
    paired = now()
    network.train()
    network.zero_grad(set_to_none=True)
    node, edge = flow_losses(network, a, b, d, 0.4, flow)
    forward = now()
    loss = edge if cfg["dataset"]["kind"] == "unlabelled" else (node + edge) / 2
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0, error_if_nonfinite=True)
    backward = now()
    network.eval()
    generated, calls = sample(
        network, a, d, cfg["profiling"]["steps"], flow, "categorical" if flow == "discrete" else "euler"
    )
    sampled = now()
    score_groups([[generated], [pairs[:2]]], [d.long().cpu().numpy()], data, train, ref)
    scored = now()
    values = dict(
        nodes=len(d),
        cpu_core_equivalents=(process_time() - cpu_start) / (scored - start),
        pair_construction=paired - start,
        forward=forward - paired,
        backward=backward - forward,
        training_example=backward - start,
        sampler=sampled - backward,
        sampling_calls=calls,
        evaluation=scored - sampled,
        process_peak_bytes=_peak_rss(),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    )
    if device.type == "cuda" and hasattr(torch.cuda, "utilization"):
        # The driver reports the last device-wide sample, not a process average.
        try:
            values["gpu_utilization_pct"] = int(torch.cuda.utilization(device))
        except (ImportError, RuntimeError, AttributeError):
            pass  # The optional NVML interface is unavailable on some compute nodes.
    for part in ("source", "alignment"):
        values.update({part + "_" + k[:-8]: v for k, v in audit[part].items() if k.endswith("_seconds")})
    return values


def profile_costs(config, run_dir):
    cfg = validated(config)
    device = device_for(cfg["training"]["device"])
    seed_everything(cfg["training"]["seed"])
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=False)
    settings = cfg["profiling"]
    repeats = int(settings["repeats"])
    if repeats < 1 or not (settings["sizes"] or settings.get("archive")):
        raise ValueError("Specify positive repeats and at least one graph size")
    cfg["categorical"].pop("predictor_cache", None)
    cfg["categorical"]["profile_epochs"] = 1
    result = dict(
        device=str(device),
        torch=str(torch.__version__),
        settings=settings,
        processor=platform.processor(),
        host_memory_bytes=psutil.virtual_memory().total,
        notes="Seconds per single graph. Random flow weights, one profile epoch, no optimizer step. "
        "CPU use is process CPU time divided by elapsed time. GPU utilization, when available, "
        "is a device-wide driver sample. Peak host memory is cumulative for this process.",
        measurements=[],
    )
    path = out / "profile.json"
    with thread_budget(cfg):
        fixtures = []
        for size in settings["sizes"]:
            local = deepcopy(cfg)
            local["dataset"].update(
                num_nodes=size,
                name=f"probe_{size}",
                count=max(16, 2 * repeats),
                path=str(out / f"fixture_{size}.npz"),
            )
            fixtures.append((str(size), data_io.prepare_dataset(local)))
        if settings.get("archive"):
            fixtures.append((cfg["dataset"]["name"], Path(settings["archive"])))
        peptides = settings.get("peptides")
        if peptides and Path(peptides).is_file():
            fixtures.append(("peptides", Path(peptides)))
        elif peptides:
            result["peptides_skipped"] = f"Missing {peptides}"
        for label, fixture in fixtures:
            data = data_io.load_dataset(fixture)
            ids = data.connected_splits["train"]
            if label == "peptides" or settings.get("archive"):
                ids = np.asarray(sorted(ids, key=lambda i: len(data.nodes[i])))
                # Probe the typical and upper tail sizes on the training split.
                idxs = ids[(np.linspace(0.5, 0.99, repeats) * (len(ids) - 1)).astype(int)]
                train = ids[np.linspace(0, len(ids) - 1, 16).astype(int)]
            else:
                train, idxs = ids, ids[:repeats]
            ref = data.connected_splits["val"][:2]
            nt, et = len(data.node_vocab), len(data.edge_vocab)
            priors = fit_priors([data.nodes[i] for i in train], [data.edges[i] for i in train], nt, et)
            predictor, *_ = _train_predictor(cfg, data, train, file_hash(fixture), device)
            for variant in settings["variants"]:
                for flow in settings["flows"]:
                    cfg["categorical"].update(variant=variant, flow=flow)
                    network = make_network(cfg, nt, et, device)
                    rows = [
                        _probe(cfg, data, train, idx, ref, predictor, priors, network, device)
                        for idx in idxs
                    ]
                    stats = {
                        k: dict(
                            median=float(np.median([r[k] for r in rows])),
                            p95=float(np.percentile([r[k] for r in rows], 95)),
                        )
                        for k in rows[0] if all(k in r for r in rows)
                    }
                    result["measurements"].append(
                        dict(dataset=label, variant=variant, flow=flow, observations=rows, stats=stats)
                    )
                    write_json(path, result)
                    print(label, variant, flow, "seconds/example", stats["training_example"], flush=True)
    return path
