"""Coordinated V1 training, target-free sampling and held-out diagnostics."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import csv
import json
import platform
import random
import time

import networkx as nx
import numpy as np
import torch
import yaml

from .alignment import align_graphs
from .config import file_hash, write_json
from .data import GraphDataset, load_dataset
from .evaluation import evaluate_populations
from .models import ProfilePredictor, VelocityNetwork, integrate, linear_bridge
from .sources import build_source


def device_for(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tensor(a: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(a, dtype=torch.float32, device=device)


def make_models(config: dict, device: torch.device):
    spec = config["model"]
    return (ProfilePredictor(int(spec["hidden"])).to(device),
            VelocityNetwork(int(spec["hidden"]), int(spec["layers"])).to(device))


def construct_pair(a1: np.ndarray, target_profile: np.ndarray, prediction: np.ndarray,
                   config: dict, rng: np.random.Generator, rho: float):
    teacher = bool(rng.random() < rho)
    condition = target_profile if teacher else prediction
    d = a1.sum(1).astype(np.int64)
    result = build_source(d, condition, config["source"], rng)
    matched = align_graphs(result.adjacency, a1, config["alignment"], rng)
    if config["source"]["kind"] != "bernoulli":
        if not np.array_equal(result.adjacency.sum(1), matched.adjacency.sum(1)):
            raise AssertionError("Aligned endpoints do not have the same labelled degrees")
    audit = {"teacher_condition": teacher, "degrees": d.tolist(),
             "exact_profile": target_profile.tolist(), "predicted_profile": prediction.tolist(),
             "permutation": matched.permutation.tolist(), "source": result.diagnostics,
             "alignment": matched.diagnostics}
    return result.adjacency, matched.adjacency, d, audit


@torch.no_grad()
def validate(predictor, velocity, data: GraphDataset, config: dict, device: torch.device,
             split: str = "val"):
    """Fixed held-out construction with predicted source conditions."""
    predictor.eval()
    velocity.eval()
    rng = np.random.default_rng(int(config["training"]["seed"]) + 100000)
    flow_losses, profile_losses, audits = [], [], []
    num_times = int(config["training"].get("validation_times", 3))
    if num_times < 1:
        raise ValueError("validation_times must be positive")
    for idx in data.splits[split]:
        idx = int(idx)
        a, c = data.graphs[idx], data.profiles[idx]
        predicted = predictor(tensor(a.sum(1), device))
        profile_losses.append(float((predicted - tensor(c, device)).square().mean().item()))
        a0, a1, d, audit = construct_pair(a, c, predicted.cpu().numpy(), config, rng, 0.)
        a0, a1, d = tensor(a0, device), tensor(a1, device), tensor(d, device)
        for j in range(num_times):
            t = (j + .5) / num_times
            at, u = linear_bridge(a0, a1, t)
            flow_losses.append(float((velocity(at, t, d) - u).square().sum().item()))
        degrees = a.sum(1)
        a2 = a.astype(np.int64) @ a.astype(np.int64)
        audits.append({"graph_index": idx, "num_nodes": len(a), "num_edges": len(c),
                       "degree_cv": float(degrees.std()/degrees.mean()),
                       "triangles": int(np.trace(a2 @ a)//6),
                       "four_cycles": int((np.trace(a2 @ a2) - 2*np.square(degrees).sum() + degrees.sum())//8),
                       **audit})
    return {"val_flow_loss": float(np.mean(flow_losses)),
            "val_profile_mse": float(np.mean(profile_losses))}, audits


def train(config: dict, run_dir: str | Path, *, resume: bool = False) -> Path:
    if "categorical" in config:
        from .categorical_pipeline import train_categorical
        return train_categorical(config, run_dir, resume=resume)
    if resume:
        raise ValueError("Only categorical checkpoints support --resume")
    cfg = deepcopy(config)
    training = cfg["training"]
    seed = int(training["seed"])
    seed_everything(seed)
    if int(training["epochs"]) < 1:
        raise ValueError("epochs must be positive")
    if not all(0 <= float(training[k]) <= 1 for k in ("teacher_start", "teacher_end")):
        raise ValueError("Teacher probabilities must be in [0,1]")
    if float(training["lambda_curvature"]) <= 0:
        raise ValueError("lambda_curvature must be positive")
    data_path = Path(cfg["dataset"]["path"])
    data = load_dataset(data_path)
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=False)
    (run/"config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    device = device_for(training["device"])
    predictor, velocity = make_models(cfg, device)
    parameters = list(predictor.parameters()) + list(velocity.parameters())
    optimizer = torch.optim.Adam(parameters, lr=float(training["learning_rate"]))
    fingerprint = file_hash(data_path)
    manifest = {"status": "running", "dataset": str(data_path.resolve()),
                "dataset_sha256": fingerprint, "config_sha256": file_hash(run/"config.yaml"),
                "seed": seed, "device": str(device), "python": platform.python_version(),
                "torch": str(torch.__version__), "numpy": np.__version__, "networkx": nx.__version__,
                "splits": {k: v.tolist() for k, v in data.splits.items()}, "dataset_metadata": data.metadata,
                "flow_objective": "graph-mean full Frobenius squared error (including both symmetric entries)",
                "source_refresh": "every graph presentation; hard search and matching detached",
                "checkpoint_selection": "lowest predicted-condition validation flow loss; test unused"}
    write_json(run/"manifest.json", manifest)
    rng = np.random.default_rng(seed)
    best, start = float("inf"), time.perf_counter()
    history = []
    batch_size = max(1, int(training.get("batch_size", 8)))
    with (run/"training_pairs.jsonl").open("w", encoding="utf-8") as pair_file:
        for epoch in range(int(training["epochs"])):
            predictor.train()
            velocity.train()
            progress = epoch/max(int(training["epochs"])-1, 1)
            rho = float(training["teacher_start"]) + progress*(float(training["teacher_end"])-float(training["teacher_start"]))
            order = rng.permutation(data.splits["train"])
            flow_losses, profile_losses, teacher_count = [], [], 0
            for offset in range(0, len(order), batch_size):
                batch = order[offset:offset+batch_size]
                optimizer.zero_grad(set_to_none=True)
                for idx in batch:
                    idx = int(idx)
                    a, c = data.graphs[idx], data.profiles[idx]
                    predicted = predictor(tensor(a.sum(1), device))
                    profile_loss = (predicted-tensor(c, device)).square().mean()
                    a0, a1, d, audit = construct_pair(a, c, predicted.detach().cpu().numpy(), cfg, rng, rho)
                    at_time = float(rng.random())
                    at, u = linear_bridge(tensor(a0, device), tensor(a1, device), at_time)
                    flow_loss = (velocity(at, at_time, tensor(d, device))-u).square().sum()
                    loss = (flow_loss+float(training["lambda_curvature"])*profile_loss)/len(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite training objective")
                    loss.backward()
                    flow_losses.append(float(flow_loss.detach().item()))
                    profile_losses.append(float(profile_loss.detach().item()))
                    teacher_count += int(audit["teacher_condition"])
                    pair_file.write(json.dumps({"epoch": epoch+1, "graph_index": idx,
                                                "time": at_time, **audit}, allow_nan=False)+"\n")
                torch.nn.utils.clip_grad_norm_(parameters, 10.)
                optimizer.step()
            val, audits = validate(predictor, velocity, data, cfg, device)
            for audit in audits:
                pair_file.write(json.dumps({"epoch": epoch+1, "split": "val", **audit}, allow_nan=False)+"\n")
            row = {"epoch": epoch+1, "train_flow_loss": float(np.mean(flow_losses)),
                   "train_profile_mse": float(np.mean(profile_losses)), "teacher_probability": rho,
                   "teacher_fraction": teacher_count/len(order), **val,
                   "elapsed_seconds": time.perf_counter()-start}
            history.append(row)
            print(f"epoch {epoch+1}/{training['epochs']} flow={row['train_flow_loss']:.5f} "
                  f"val={row['val_flow_loss']:.5f} profile={row['val_profile_mse']:.5f}", flush=True)
            if val["val_flow_loss"] < best:
                best = val["val_flow_loss"]
                torch.save({"schema_version": 1, "config": cfg, "dataset_sha256": fingerprint,
                            "profile_state": predictor.state_dict(), "velocity_state": velocity.state_dict(),
                            "degree_bank": [torch.as_tensor(data.graphs[int(i)].sum(1).astype(np.int64)) for i in data.splits["train"]],
                            "degree_bank_graph_indices": data.splits["train"].tolist(),
                            "epoch": epoch+1, "validation": val}, run/"best.pt")
    with (run/"history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    synchronize(device)
    manifest.update(status="complete", train_seconds=time.perf_counter()-start,
                    checkpoint_sha256=file_hash(run/"best.pt"), best_validation_flow_loss=best)
    write_json(run/"manifest.json", manifest)
    return run/"best.pt"


def generate(checkpoint: str | Path, output_dir: str | Path, *, overrides: dict | None = None,
             device_name: str = "auto") -> Path:
    """Use only checkpoint weights and training degrees, with no target dataset."""
    device = device_for(device_name)
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("schema_version") == 2:
        from .categorical_pipeline import generate_categorical
        return generate_categorical(state, checkpoint, output_dir, overrides, device)
    cfg = state["config"]
    gen = {**cfg["generation"], **(overrides or {})}
    count, seed = int(gen["count"]), int(gen["seed"])
    if count < 1:
        raise ValueError("generation count must be positive")
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    predictor, velocity = make_models(cfg, device)
    predictor.load_state_dict(state["profile_state"])
    velocity.load_state_dict(state["velocity_state"])
    predictor.eval()
    velocity.eval()
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    graphs, sources, conditions, profiles, audits = [], [], [], [], []
    synchronize(device)
    start = time.perf_counter()
    for sample in range(count):
        sample_start = time.perf_counter()
        bank_index = int(rng.integers(len(state["degree_bank"])))
        d = state["degree_bank"][bank_index].numpy().copy()
        relabel = rng.permutation(len(d))
        d = d[relabel]
        with torch.no_grad():
            predicted = predictor(tensor(d, device)).cpu().numpy()
        synchronize(device)
        profile_end = time.perf_counter()
        source = build_source(d, predicted, cfg["source"], rng)
        ode_start = time.perf_counter()
        final = integrate(velocity, tensor(source.adjacency, device), tensor(d, device),
                          int(gen["steps"]), gen["method"]).cpu().numpy()
        synchronize(device)
        ode_end = time.perf_counter()
        if not np.isfinite(final).all():
            raise FloatingPointError("Nonfinite ODE sample")
        graph = ((.5*(final+final.T)) >= float(gen["threshold"])).astype(np.uint8)
        np.fill_diagonal(graph, 0)
        graphs.append(graph)
        sources.append(source.adjacency)
        conditions.append(d)
        profiles.append(predicted)
        audits.append({"sample": sample, "training_degree_graph_index": state["degree_bank_graph_indices"][bank_index],
                       "degree_relabel": relabel.tolist(), "degrees": d.tolist(),
                       "predicted_profile": predicted.tolist(), "source": source.diagnostics,
                       "degree_sampling_and_prediction_seconds": profile_end-sample_start,
                       "source_seconds": ode_start-profile_end, "ode_seconds": ode_end-ode_start,
                       "decoding_seconds": time.perf_counter()-ode_end,
                       "total_seconds": time.perf_counter()-sample_start})
    total_seconds = time.perf_counter()-start
    max_n, max_m = max(map(len, graphs)), max(map(len, profiles))
    arrays = np.zeros((count, max_n, max_n), dtype=np.uint8)
    source_arrays = np.zeros_like(arrays)
    ds = np.zeros((count, max_n), dtype=np.int64)
    cs = np.zeros((count, max_m), dtype=np.float64)
    for i, (a, a0, d, c) in enumerate(zip(graphs, sources, conditions, profiles)):
        arrays[i, :len(a), :len(a)] = a
        source_arrays[i, :len(a), :len(a)] = a0
        ds[i, :len(d)], cs[i, :len(c)] = d, c
    path = dest/"samples.npz"
    np.savez_compressed(path, adjacency=arrays, source_adjacency=source_arrays,
                        degrees=ds, predicted_profiles=cs, num_nodes=[len(a) for a in graphs],
                        num_condition_edges=[len(c) for c in profiles])
    with (dest/"samples.jsonl").open("w", encoding="utf-8") as handle:
        for audit in audits:
            handle.write(json.dumps(audit, allow_nan=False)+"\n")
    write_json(dest/"manifest.json", {"checkpoint": str(checkpoint.resolve()),
               "checkpoint_sha256": file_hash(checkpoint), "dataset_sha256": state["dataset_sha256"],
               "samples_sha256": file_hash(path), "generation": gen, "device": str(device),
               "source_config": cfg["source"], "end_to_end_sampling_seconds": total_seconds,
               "mean_seconds_per_sample": total_seconds/count,
               "network_evaluations_per_sample": int(gen["steps"])*(2 if gen["method"] == "heun" else 1),
               "generation_inputs": "checkpoint; sampled training degree vectors; predicted profiles; no GW or target graph",
               "timing_scope": "degree sampling through decoding, excludes model loading and artifact writing"})
    return path


def evaluate(dataset_path: str | Path, samples_path: str | Path, split: str = "val") -> Path:
    if split not in {"val", "test"}:
        raise ValueError("Evaluation reference must be val or test")
    samples_path = Path(samples_path)
    manifest = json.loads((samples_path.parent/"manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset_sha256"] != file_hash(dataset_path):
        raise ValueError("Evaluation dataset differs from checkpoint's prepared dataset")
    if manifest["samples_sha256"] != file_hash(samples_path):
        raise ValueError("Samples differ from their generation manifest")
    if manifest.get("schema_version") == 2:
        from .categorical_evaluation import evaluate_categorical
        return evaluate_categorical(dataset_path, samples_path, manifest, split)
    data = load_dataset(dataset_path)
    with np.load(samples_path, allow_pickle=False) as samples:
        graphs = [a[:int(n), :int(n)] for a, n in zip(samples["adjacency"], samples["num_nodes"])]
        sources = [a[:int(n), :int(n)] for a, n in zip(samples["source_adjacency"], samples["num_nodes"])]
        degrees = [d[:int(n)] for d, n in zip(samples["degrees"], samples["num_nodes"])]
    reference = [data.graphs[int(i)] for i in data.splits[split]]
    training = [data.graphs[int(i)] for i in data.splits["train"]]
    metrics = {"reference_split": split, "dataset_sha256": manifest["dataset_sha256"],
               "generated": evaluate_populations(graphs, reference, training, degrees),
               "source_only": evaluate_populations(sources, reference, training, degrees),
               "timing": {k: manifest[k] for k in ("end_to_end_sampling_seconds", "mean_seconds_per_sample", "network_evaluations_per_sample")}}
    dest = samples_path.parent/f"metrics_{split}.json"
    if dest.exists():
        raise FileExistsError(f"Evaluation already exists: {dest}")
    write_json(dest, metrics)
    return dest


def diagnose(checkpoint: str | Path, dataset_path: str | Path, output: str | Path,
             split: str = "val", device_name: str = "auto") -> Path:
    """Held-out predictor, source, alignment and flow diagnostics."""
    if split not in {"val", "test"}:
        raise ValueError("Diagnostics split must be val or test")
    dest = Path(output)
    if dest.suffix.lower() != ".json":
        raise ValueError("Diagnostics output must end in .json; per-graph audits use .jsonl")
    if dest.exists() or dest.with_suffix(".jsonl").exists():
        raise FileExistsError(f"Refusing to replace diagnostics: {dest}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["dataset_sha256"] != file_hash(dataset_path):
        raise ValueError("Diagnostics dataset differs from checkpoint's prepared dataset")
    device = device_for(device_name)
    if state.get("schema_version") == 2:
        from .categorical_pipeline import diagnose_categorical
        return diagnose_categorical(state, checkpoint, dataset_path, dest, split, device)
    predictor, velocity = make_models(state["config"], device)
    predictor.load_state_dict(state["profile_state"])
    velocity.load_state_dict(state["velocity_state"])
    data = load_dataset(dataset_path)
    synchronize(device)
    start = time.perf_counter()
    metrics, audits = validate(predictor, velocity, data, state["config"], device, split)
    synchronize(device)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest, {"reference_split": split, "checkpoint_sha256": file_hash(checkpoint),
                     "dataset_sha256": state["dataset_sha256"],
                     "flow_frobenius_loss": metrics["val_flow_loss"],
                     "profile_mse": metrics["val_profile_mse"],
                     "diagnostics_seconds": time.perf_counter()-start,
                     "conditioning": "predicted profile, hard source and GW; held-out targets used only for evaluation"})
    with dest.with_suffix(".jsonl").open("w", encoding="utf-8") as handle:
        for audit in audits:
            handle.write(json.dumps(audit, allow_nan=False)+"\n")
    return dest

