"""Train and sample categorical graphs, with a separate, frozen profile model."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import Subset
import yaml

from . import categorical as cat
from . import categorical_data as data_io
from .config import file_hash, write_json
from .flows import GraphFlow, encode, flow_losses, sample
from .models import ProfilePredictor
from .pipeline import device_for, seed_everything, synchronize, tensor


@contextmanager
def thread_budget(cfg):
    # Most of the BLAS calls are small. Avoid one thread pool per tiny product.
    old = torch.get_num_threads()
    threads = int(cfg["categorical"].get("cpu_threads", 1))
    if threads < 1:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads, user_api="blas"):
            yield
    finally:
        torch.set_num_threads(old)


def stage_seed(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def update_digest(digest, *arrays):
    for value in arrays:
        arr = np.ascontiguousarray(value)
        digest.update(str((arr.dtype.str, arr.shape)).encode("ascii"))
        digest.update(arr.tobytes())


def index_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def subset(data, cfg):
    result = {}
    for k, ids in data.connected_splits.items():
        ids = np.asarray(ids, dtype=np.int64)
        limit = cfg["categorical"].get(k + "_limit") if k != "test" else None
        if limit is not None:
            if not 0 < int(limit) <= len(ids):
                raise ValueError(f"{k}_limit must be between 1 and {len(ids)}")
            # Subsets stay fixed when only the model seed changes.
            rng = np.random.default_rng(int(cfg["dataset"]["split_seed"]))
            ids = np.sort(rng.choice(ids, size=int(limit), replace=False))
        if not len(ids):
            raise ValueError(f"No connected graphs for {k}")
        result[k] = ids
    return result


def _method(flow, method):
    if method == "auto":
        method = "categorical" if flow == "discrete" else "euler"
    choices = {"continuous": ("heun", "euler"), "discrete": ("categorical",)}
    if method not in choices.get(flow, ()):
        raise ValueError(f"Unknown flow or incompatible sampler: {flow}, {method}")
    return method


def validated(config):
    cfg = deepcopy(config)
    spec = cfg["categorical"]
    if spec["variant"] not in ("A1", "A2", "B1", "B2", "C1", "C2"):
        raise ValueError("Unknown categorical variant")
    if cfg["dataset"]["kind"] not in ("categorical_sbm", "categorical_molecules"):
        raise ValueError("Expected categorical data configuration")
    gen = cfg["generation"]
    gen["method"] = _method(spec["flow"], gen["method"])
    training = cfg["training"]
    if (
        min(
            training["epochs"],
            training["batch_size"],
            spec["profile_epochs"],
            training["validation_times"],
            gen["count"],
            gen["steps"],
        )
        < 1
    ):
        raise ValueError("Positive epochs, batch size, validation times, count and steps required")
    return cfg


def make_network(cfg, n_types, e_types, device):
    model = cfg["model"]
    return GraphFlow(
        n_types, e_types, model["hidden"], model["layers"], cfg["categorical"]["pair_chunk"]
    ).to(device)


def _train_predictor(cfg, data, train_ids, fingerprint, device):
    training, spec = cfg["training"], cfg["categorical"]
    seed = training["seed"]
    key = dict(
        dataset=fingerprint,
        train=index_hash(train_ids),
        hidden=cfg["model"]["hidden"],
        batch=training["batch_size"],
        lr=training["learning_rate"],
        epochs=spec["profile_epochs"],
        seed=seed,
        version=1,
    )
    seed_everything(seed)
    model = ProfilePredictor(key["hidden"]).to(device)
    cache = Path(spec["predictor_cache"]) if spec.get("predictor_cache") else None
    if cache and cache.exists():
        frozen = torch.load(cache, map_location="cpu", weights_only=True)
        if frozen["key"] != key:
            raise ValueError("Predictor cache belongs to a different split, seed or fit")
        model.load_state_dict(frozen["weights"])
        losses = frozen["losses"]
        reused = True
    else:
        reused, losses = False, []
        optimizer = torch.optim.Adam(model.parameters(), lr=key["lr"])
        rng = np.random.default_rng(stage_seed(seed, 10))
        for _ in range(key["epochs"]):
            order = rng.permutation(train_ids)
            total = 0.0
            for start in range(0, len(order), key["batch"]):
                batch = order[start : start + key["batch"]]
                optimizer.zero_grad(set_to_none=True)
                for i in batch:
                    d = tensor(data.graphs[i].sum(1), device)
                    y = torch.tensor(data.profiles[i], dtype=torch.float32, device=device)
                    loss = (model(d) - y).square().mean()
                    (loss / len(batch)).backward()
                    total += loss.detach().item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()
            losses.append(total / len(order))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.open("xb") as f:
                torch.save({"key": key, "weights": model.state_dict(), "losses": losses}, f)
    model.requires_grad_(False).eval()
    digest = hashlib.sha256()
    update_digest(digest, *(v.detach().cpu().numpy() for v in model.state_dict().values()))
    return model, digest.hexdigest(), losses, reused


def _pairs(data, idx, cfg, predictor, priors, seed, device):
    x, e = data.nodes[idx], data.edges[idx]
    d = (e != 0).sum(1)
    degrees = tensor(d, device)
    with torch.no_grad():
        pred = predictor(degrees).cpu().numpy()
    x0, e0, source = cat.build_source(d, pred, priors, cfg, stage_seed(seed, 1))
    x1, e1, alignment = cat.align_pair(x0, e0, x, e, cfg, stage_seed(seed, 2))
    for typed in (e0, e1):
        if not np.array_equal((typed != 0).sum(1), d):
            raise AssertionError("Degree-incompatible categorical pair")
    vocab = len(data.node_vocab), len(data.edge_vocab)
    src, dst = encode(x0, e0, *vocab, device), encode(x1, e1, *vocab, device)
    audit = {
        "graph_index": int(idx),
        "pair_seed": seed,
        "source": source,
        "alignment": alignment,
        "profile_mse": float(np.mean((pred - data.profiles[idx]) ** 2)),
    }
    return src, dst, degrees, audit, (x0, e0, x1, e1)


def _fit_flow(cfg, data, ids, predictor, priors, network, device, run, identity):
    training, spec = cfg["training"], cfg["categorical"]
    batch_size = training["batch_size"]
    seed = training["seed"]
    rng = np.random.default_rng(stage_seed(seed, 11))
    optimizer = torch.optim.Adam(network.parameters(), lr=training["learning_rate"])
    chain, updates, completed = b"", 0, 0
    snapshot = run / "progress.pt"
    elapsed = 0.0
    if snapshot.exists():
        saved = torch.load(snapshot, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Resume checkpoint does not match configuration, data or predictor")
        network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        completed, updates = saved["epoch"], saved["updates"]
        chain, elapsed = bytes.fromhex(saved["chain"]), saved["seconds"]
        # An interruption may leave a partial epoch in the two append-only logs.
        for name, length in saved["log_sizes"].items():
            if (
                name not in ("training_pairs.jsonl", "history.csv")
                or (run / name).stat().st_size < length
            ):
                raise ValueError("Incomplete resume logs")
            with (run / name).open("r+b") as log:
                log.truncate(length)
    # Graphwise microbatches require no padding. Sort within shuffled windows.
    sizes = np.array([len(data.nodes[i]) for i in ids])
    flow = spec["flow"]
    mode = "a" if completed else "w"
    with (run / "training_pairs.jsonl").open(mode, encoding="utf8") as traces, (
        run / "history.csv"
    ).open(mode, newline="", encoding="utf8") as history:
        writer = csv.writer(history)
        if not completed:
            writer.writerow(
                [
                    "epoch",
                    "node_loss",
                    "pair_loss",
                    "train_flow_loss",
                    "profile_mse",
                    "present_pair_loss",
                    "train_seconds",
                ]
            )
        start = perf_counter() - elapsed
        for epoch in range(completed, training["epochs"]):
            digest = hashlib.sha256(chain)
            order = rng.permutation(len(ids))
            for window in range(0, len(ids), 8 * batch_size):
                view = order[window : window + 8 * batch_size]
                view[:] = view[np.argsort(sizes[view], kind="stable")]
            totals = np.zeros(4)
            for offset in range(0, len(ids), batch_size):
                batch = ids[order[offset : offset + batch_size]]
                optimizer.zero_grad(set_to_none=True)
                for pos, idx in enumerate(batch):
                    s = stage_seed(seed, 12, epoch, int(idx))
                    a, b, d, audit, values = _pairs(data, idx, cfg, predictor, priors, s, device)
                    t = float(rng.random())
                    update_digest(digest, [epoch, idx], [t], *values)
                    gen = torch.Generator(device=device).manual_seed(stage_seed(s, 3))
                    node, pair, present = flow_losses(
                        network, a, b, d, t, flow, gen, include_present=True
                    )
                    loss = (node + pair) / 2
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite categorical loss")
                    (loss / len(batch)).backward()
                    totals += [node.item(), pair.item(), audit["profile_mse"], present.item()]
                    if offset + pos < spec["trace_limit"]:
                        traces.write(
                            json.dumps(dict(epoch=epoch + 1, time=t, **audit), allow_nan=False) + "\n"
                        )
                torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
            x, e, af, present = totals / len(ids)
            writer.writerow([epoch + 1, x, e, (x + e) / 2, af, present, perf_counter() - start])
            history.flush()
            traces.flush()
            chain = digest.digest()
            sizes_on_disk = {
                name: (run / name).stat().st_size for name in ("history.csv", "training_pairs.jsonl")
            }
            torch.save(
                dict(
                    identity=identity,
                    epoch=epoch + 1,
                    updates=updates,
                    chain=chain.hex(),
                    seconds=perf_counter() - start,
                    log_sizes=sizes_on_disk,
                    network=network.state_dict(),
                    optimizer=optimizer.state_dict(),
                    rng=rng.bit_generator.state,
                ),
                run / "progress.tmp",
            )
            (run / "progress.tmp").replace(snapshot)
            print(f"{flow} epoch {epoch+1}/{training['epochs']} node={x:.6g} pair={e:.6g}", flush=True)
    return chain.hex(), updates, perf_counter() - start, elapsed


def train_categorical(config, run_dir, *, resume=False):
    cfg = validated(config)
    with thread_budget(cfg):
        return _train(cfg, Path(run_dir), resume)


def _train(cfg, run, resume):
    training, spec = cfg["training"], cfg["categorical"]
    path = Path(cfg["dataset"]["path"])
    device = device_for(training["device"])
    data = data_io.load_dataset(path)
    if data.metadata["name"] != cfg["dataset"]["name"]:
        raise ValueError("Prepared data and requested dataset name differ")
    if cfg["dataset"]["kind"] == "categorical_sbm":

        def generator_settings(settings):
            return {k: v for k, v in settings.items() if k not in ("path", "input")}

        if generator_settings(data.metadata["generator"]) != generator_settings(cfg["dataset"]):
            raise ValueError("Synthetic generator settings changed. Prepare a new dataset.")
    splits = subset(data, cfg)
    train_ids = splits["train"]
    fingerprint = file_hash(path)
    previous = {}
    if resume:
        previous = json.loads((run / "manifest.json").read_text(encoding="utf8"))
        if (
            previous.get("status") != "running"
            or previous["dataset_sha256"] != fingerprint
            or previous["config_sha256"] != file_hash(run / "config.yaml")
            or yaml.safe_load((run / "config.yaml").read_text(encoding="utf8")) != cfg
        ):
            raise ValueError("Resume requires an unfinished run with exactly the same data and config")
    else:
        run.mkdir(parents=True, exist_ok=False)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    manifest = dict(
        schema_version=2,
        status="running",
        dataset=str(path.resolve()),
        dataset_sha256=fingerprint,
        config_sha256=file_hash(run / "config.yaml"),
        seed=training["seed"],
        flow=spec["flow"],
        variant=spec["variant"],
        device=str(device),
        python=platform.python_version(),
        torch=str(torch.__version__),
        splits={k: len(v) for k, v in splits.items()},
        disconnected_excluded={
            k: len(v) - len(data.connected_splits[k]) for k, v in data.splits.items()
        },
        train_subset_sha256=index_hash(train_ids),
        val_subset_sha256=index_hash(splits["val"]),
        checkpoint_selection="fixed final update",
        teacher_condition=False,
        flow_objective="mean per graph of equally weighted node and unordered pair means",
        trace_limit_per_epoch=spec["trace_limit"],
    )
    if not resume:
        write_json(run / "manifest.json", manifest)
    start = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    predictor, pred_hash, losses, reused = _train_predictor(cfg, data, train_ids, fingerprint, device)
    synchronize(device)
    load_seconds = perf_counter() - start
    manifest.update(
        predictor_sha256=pred_hash,
        profile_mse_by_epoch=losses,
        predictor_seconds=previous.get("predictor_seconds", 0.0) + load_seconds,
        predictor_invocation_seconds=load_seconds,
        predictor_reused=reused,
    )
    nt, et = len(data.node_vocab), len(data.edge_vocab)
    priors = cat.fit_priors(
        Subset(data.nodes, train_ids),
        Subset(data.edges, train_ids),
        nt,
        et,
        profiles=Subset(data.profiles, train_ids),
    )
    seed_everything(stage_seed(training["seed"], 20))
    network = make_network(cfg, nt, et, device)
    identity = (fingerprint, manifest["config_sha256"], pred_hash)
    prior_setup = previous.get("setup_seconds", 0.0)
    manifest["setup_seconds"] = prior_setup + perf_counter() - start
    write_json(run / "manifest.json", manifest)
    pair_hash, updates, flow_seconds, prior_flow = _fit_flow(
        cfg, data, train_ids, predictor, priors, network, device, run, identity
    )
    # Store all training degrees in a packed vector, avoiding one tensor storage per molecule.
    bank = [(data.edges[i] != 0).sum(1) for i in train_ids]
    offsets = np.cumsum([0] + list(map(len, bank)))
    state = dict(
        schema_version=2,
        config=cfg,
        dataset_sha256=fingerprint,
        node_vocab=data.node_vocab,
        edge_vocab=data.edge_vocab,
        priors=priors,
        profile_state=predictor.state_dict(),
        model_state=network.state_dict(),
        degree_bank=torch.from_numpy(np.concatenate(bank)),
        degree_offsets=torch.from_numpy(offsets),
        degree_bank_graph_indices=torch.tensor(train_ids),
    )
    checkpoint = run / "best.pt"
    torch.save(state, checkpoint)
    synchronize(device)
    invocation = perf_counter() - start
    manifest.update(
        status="complete",
        checkpoint_sha256=file_hash(checkpoint),
        parameters=sum(p.numel() for p in network.parameters()),
        examples=len(train_ids) * training["epochs"],
        updates=updates,
        pair_sha256=pair_hash,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        train_seconds=prior_setup + prior_flow + invocation,
        invocation_seconds=invocation,
        flow_seconds=flow_seconds,
        resumed=resume,
    )
    write_json(run / "manifest.json", manifest)
    return checkpoint


def _restore(state, device):
    cfg = validated(state["config"])
    predictor = ProfilePredictor(cfg["model"]["hidden"]).to(device)
    network = make_network(cfg, len(state["node_vocab"]), len(state["edge_vocab"]), device)
    predictor.load_state_dict(state["profile_state"])
    network.load_state_dict(state["model_state"])
    return cfg, predictor.eval(), network.eval()


@torch.no_grad()
def generate_categorical(state, checkpoint, output_dir, overrides, device):
    with thread_budget(state["config"]):
        return _generate(state, checkpoint, Path(output_dir), overrides, device)


def _generate(state, checkpoint, dest, overrides, device):
    cfg, predictor, model = _restore(state, device)
    spec = cfg["categorical"]
    gen = {**cfg["generation"], **(overrides or {})}
    flow = spec["flow"]
    gen["method"] = _method(flow, gen["method"])
    count, steps, seed = int(gen["count"]), int(gen["steps"]), int(gen["seed"])
    if min(count, steps) < 1:
        raise ValueError("Positive generation count and steps required")
    dest.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    ids = state["degree_bank_graph_indices"].numpy()
    offsets = state["degree_offsets"].numpy()
    bank = state["degree_bank"].numpy()
    max_n = int(np.max(np.diff(offsets)))
    max_m = int(np.add.reduceat(bank, offsets[:-1]).max() // 2)
    arrays = dict(
        num_nodes=np.empty(count, dtype=np.int32),
        hh_adjacency=np.zeros((count, max_n, max_n), dtype=np.uint8),
        degrees=np.zeros((count, max_n), dtype=np.int32),
        predicted_profiles=np.zeros((count, max_m), dtype=np.float32),
        num_condition_edges=np.empty(count, dtype=np.int32),
        sample_ids=np.arange(count),
        degree_graph_indices=np.empty(count, dtype=np.int64),
    )
    for prefix in ("", "source_"):
        arrays[prefix + "nodes"] = np.zeros((count, max_n), dtype=np.int32)
        arrays[prefix + "edges"] = np.zeros((count, max_n, max_n), dtype=np.int16)
    elapsed = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with (dest / "samples.jsonl").open("w", encoding="utf8") as audits:
        for i in range(count):
            synchronize(device)
            start = perf_counter()
            rng = np.random.default_rng(stage_seed(seed, i, 30))
            idx = int(rng.integers(len(ids)))
            d = rng.permutation(bank[offsets[idx] : offsets[idx + 1]])
            n = len(d)
            degree = tensor(d, device)
            pred = predictor(degree).cpu().numpy()
            x0, e0, info, hh = cat.build_source(
                d, pred, state["priors"], cfg, stage_seed(seed, i, 31), return_hh=True
            )
            initial = encode(x0, e0, model.n_types, model.e_types, device)
            generator = torch.Generator(device=device).manual_seed(stage_seed(seed, i, 32))
            (x, e), calls = sample(model, initial, degree, steps, flow, gen["method"], generator)
            synchronize(device)
            seconds = perf_counter() - start
            elapsed += seconds
            update_digest(digest, [i, ids[idx]], d, x0, e0)
            arrays["hh_adjacency"][i, :n, :n] = hh
            for prefix, nodes, edges in (("", x, e), ("source_", x0, e0)):
                arrays[prefix + "nodes"][i, :n] = nodes
                arrays[prefix + "edges"][i, :n, :n] = edges
            arrays["degree_graph_indices"][i] = ids[idx]
            arrays["num_nodes"][i] = n
            arrays["degrees"][i, :n] = d
            arrays["predicted_profiles"][i, : len(pred)] = pred
            arrays["num_condition_edges"][i] = len(pred)
            audits.write(
                json.dumps(
                    {
                        "sample": i,
                        "training_degree_graph_index": int(ids[idx]),
                        "source": info,
                        "total_seconds": seconds,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
    path = dest / "samples.npz"
    np.savez_compressed(
        path,
        **arrays,
        adjacency=(arrays["edges"] != 0).astype(np.uint8),
        source_adjacency=(arrays["source_edges"] != 0).astype(np.uint8),
    )
    write_json(
        dest / "manifest.json",
        dict(
            schema_version=2,
            checkpoint=str(checkpoint.resolve()),
            checkpoint_sha256=file_hash(checkpoint),
            dataset_sha256=state["dataset_sha256"],
            samples_sha256=file_hash(path),
            generation=gen,
            node_vocab=state["node_vocab"],
            edge_vocab=state["edge_vocab"],
            source_sha256=digest.hexdigest(),
            subset_config={"categorical": spec, "dataset": {"split_seed": cfg["dataset"]["split_seed"]}},
            flow=flow,
            variant=spec["variant"],
            device=str(device),
            source_config=cfg["source"],
            hardware=torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or platform.machine(),
            end_to_end_sampling_seconds=elapsed,
            mean_seconds_per_sample=elapsed / count,
            timing_scope="degree sampling through decoding, excluding model loading and artifact writing",
            generation_inputs="checkpoint only, no graph alignment",
            network_evaluations_per_sample=calls,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        ),
    )
    return path


@torch.no_grad()
def diagnose_categorical(state, checkpoint, dataset_path, dest, split, device):
    cfg, predictor, network = _restore(state, device)
    data = data_io.load_dataset(dataset_path)
    count = cfg["training"]["validation_times"]
    ids = subset(data, cfg)[split]
    start = perf_counter()
    dest.parent.mkdir(parents=True, exist_ok=True)
    means = np.zeros(3)
    with thread_budget(cfg), dest.with_suffix(".jsonl").open("x", encoding="utf8") as rows:
        for idx in ids:
            seed = stage_seed(cfg["training"]["seed"], 40, int(idx))
            a, b, d, audit, _ = _pairs(data, idx, cfg, predictor, state["priors"], seed, device)
            gen = torch.Generator(device=device).manual_seed(stage_seed(seed, 4))
            losses = [
                flow_losses(network, a, b, d, (j + 0.5) / count, cfg["categorical"]["flow"], gen)
                for j in range(count)
            ]
            node, edge = torch.stack([torch.stack(pair) for pair in losses]).mean(0).tolist()
            means += [node, edge, audit["profile_mse"]]
            rows.write(json.dumps(dict(audit, node_loss=node, pair_loss=edge), allow_nan=False) + "\n")
    node, pair, mse = means / len(ids)
    write_json(
        dest,
        dict(
            reference_split=split,
            dataset_sha256=state["dataset_sha256"],
            checkpoint_sha256=file_hash(checkpoint),
            count=len(ids),
            profile_mse=mse,
            node_loss=node,
            pair_loss=pair,
            flow_loss=(node + pair) / 2,
            diagnostics_seconds=perf_counter() - start,
        ),
    )
    return dest
