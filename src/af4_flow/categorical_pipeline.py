"""Train and sample attributed and binary graphs with a frozen profile model."""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy, deepcopy
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from filelock import FileLock
from torch.utils.data import Subset
import yaml

from . import categorical as cat
from . import categorical_data as data_io
from . import source_store
from .config import file_hash, write_json
from .curvature import curvature_profile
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


def sampling_settings(cfg, settings):
    """Identify the inference algorithm without changing saved training configs."""
    flow = cfg["categorical"]["flow"]
    gen = dict(settings, method=_method(flow, settings["method"]))
    if flow == "continuous" and cfg["dataset"]["kind"] == "unlabelled":
        gen["edge_projection"] = "binary_simplex_v1"
    return gen


def validated(config):
    cfg = deepcopy(config)
    spec = cfg["categorical"]
    if cfg["dataset"]["kind"] == "unlabelled":
        if spec["variant"] not in cat.BINARY_POLICIES:
            raise ValueError("Unlabelled graphs require a binary source policy")
        # Archive sizes and eligibility come from benchmark preparation.
        # Drop unused toy generator settings inherited from the base YAML.
        for key in ("count", "min_nodes", "max_nodes", "seed"):
            cfg["dataset"].pop(key, None)
        # Isolate curvature guidance in the source, excluding it from alignment.
        cfg["alignment"].update(beta=0.0, gamma=0.0)
    elif cfg["dataset"]["kind"] not in ("categorical_sbm", "categorical_molecules"):
        raise ValueError("Expected categorical data configuration")
    elif spec["variant"] not in cat.ATTRIBUTED_POLICIES:
        raise ValueError("Unknown categorical variant")
    gen = cfg["generation"]
    gen["method"] = _method(spec["flow"], gen["method"])
    training = cfg["training"]
    epochs = training.get("checkpoint_epochs", [])
    if epochs and (epochs != sorted(set(epochs)) or any(
        type(e) is not int or not 1 <= e <= training["epochs"] for e in epochs
    )):
        raise ValueError("Checkpoint epochs must be distinct, ordered and within the fit")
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
        n_types, e_types, model["hidden"], model["layers"], cfg["categorical"]["pair_chunk"],
        pair_only=cfg["dataset"]["kind"] == "unlabelled",
    ).to(device)


def _profile_view(data, ids, kind):
    """Use the same targets for predictor training, pooled scale and loss logs."""
    if kind == "C4":
        return data
    view = copy(data)
    view.profiles = {i: curvature_profile(data.graphs[i], kind) for i in ids}
    return view


def _objective(cfg, node, pair):
    # Eq. (7) averages all unordered pairs. Only Eq. (9) has a node loss.
    return pair if cfg["dataset"]["kind"] == "unlabelled" else (node + pair) / 2


def _train_predictor(cfg, data, train_ids, fingerprint, device):
    path = cfg["categorical"].get("predictor_cache")
    if not path:
        return _load_or_fit_predictor(cfg, data, train_ids, fingerprint, device)
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    with FileLock(str(path) + ".lock"):
        return _load_or_fit_predictor(cfg, data, train_ids, fingerprint, device)


def _load_or_fit_predictor(cfg, data, train_ids, fingerprint, device):
    training, spec = cfg["training"], cfg["categorical"]
    seed = training["seed"]
    key = dict(
        dataset=fingerprint,
        train=index_hash(train_ids),
        hidden=spec.get("profile_hidden", cfg["model"]["hidden"]),
        batch=spec.get("profile_batch_size", training["batch_size"]),
        lr=spec.get("profile_learning_rate", training["learning_rate"]),
        epochs=spec["profile_epochs"],
        seed=seed,
        version=1,
    )
    kind = cat.profile_kind(spec["variant"])
    if kind != "C4":  # Historical AF4 checkpoints have no profile field.
        key["profile"] = kind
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
            tmp = cache.with_suffix(".tmp")
            with tmp.open("wb") as f:
                torch.save({"key": key, "weights": model.state_dict(), "losses": losses}, f)
            tmp.replace(cache)
    model.requires_grad_(False).eval()
    digest = hashlib.sha256()
    update_digest(digest, *(v.detach().cpu().numpy() for v in model.state_dict().values()))
    return model, digest.hexdigest(), losses, reused


def _priors(data, ids, kind):
    return cat.fit_priors(
        Subset(data.nodes, ids), Subset(data.edges, ids),
        len(data.node_vocab), len(data.edge_vocab),
        profiles=Subset(data.profiles, ids), kind=kind,
    )


def construct_sources(cfg, data, fingerprint, device):
    """Save training-only sources. Inference always estimates profiles from degrees."""
    ids = subset(data, cfg)["train"]
    spec = cfg["categorical"]
    kind = cat.profile_kind(spec["variant"])
    guidance = cfg["source"].get("training_guidance", "predicted")
    if guidance not in ("target", "predicted"):
        raise ValueError("Training guidance must be target or predicted")

    def setup():
        view = _profile_view(data, ids, kind)
        predictor, pred_hash, _, _ = _train_predictor(cfg, view, ids, fingerprint, device)
        priors = _priors(view, ids, kind)
        # Degrees and frozen predictions are invariant across training epochs.
        profiles = {}

        @torch.no_grad()
        def draw(idx, epoch):
            if idx not in profiles:
                degrees = view.graphs[idx].sum(1, dtype=np.int64)
                pred = predictor(tensor(degrees, device)).cpu().numpy()
                target = view.profiles[idx]
                mse = float(np.mean((pred - target) ** 2))
                profiles[idx] = (degrees, target if guidance == "target" else pred, mse)
            degrees, guide, mse = profiles[idx]
            seed = stage_seed(cfg["training"]["seed"], 12, epoch, idx)
            x, e, audit = cat.build_source(degrees, guide, priors, cfg, stage_seed(seed, 1))
            audit["profile_origin"] = guidance
            return x, e, audit, mse

        return priors, pred_hash, draw

    return source_store.construct(cfg, data, ids, fingerprint, index_hash(ids), setup)


def _pairs(data, idx, cfg, predictor, priors, seed, device, prepared=None):
    x, e = data.nodes[idx], data.edges[idx]
    d = (e != 0).sum(1)
    degrees = tensor(d, device)
    if prepared is None:
        with torch.no_grad():
            pred = predictor(degrees).cpu().numpy()
        x0, e0, source = cat.build_source(d, pred, priors, cfg, stage_seed(seed, 1))
        mse = float(np.mean((pred - data.profiles[idx]) ** 2))
    else:
        x0, e0, source, mse = prepared[idx]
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
        "profile_mse": mse,
    }
    return src, dst, degrees, audit, (x0, e0, x1, e1)


def _fit_flow(cfg, data, ids, predictor, priors, network, device, run, identity, state, bank=None):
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
            prepared = source_store.EpochSources(cfg, bank, ids, epoch + 1) if bank else None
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
                    a, b, d, audit, values = _pairs(data, idx, cfg, predictor, priors, s, device, prepared)
                    t = float(rng.random())
                    update_digest(digest, [epoch, idx], [t], *values)
                    gen = torch.Generator(device=device).manual_seed(stage_seed(s, 3))
                    node, pair, present = flow_losses(
                        network, a, b, d, t, flow, gen, include_present=True
                    )
                    loss = _objective(cfg, node, pair)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite categorical loss")
                    (loss / len(batch)).backward()
                    totals += [node.item(), pair.item(), audit["profile_mse"], present.item()]
                    if (audit["source"] is not None if bank else offset + pos < spec["trace_limit"]):
                        traces.write(
                            json.dumps(dict(epoch=epoch + 1, time=t, **audit), allow_nan=False) + "\n"
                        )
                torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
            x, e, af, present = totals / len(ids)
            writer.writerow([epoch + 1, x, e, _objective(cfg, x, e), af, present, perf_counter() - start])
            history.flush()
            traces.flush()
            chain = digest.digest()
            sizes_on_disk = {
                name: (run / name).stat().st_size for name in ("history.csv", "training_pairs.jsonl")
            }
            # Publish the snapshot before advancing the epoch in the recovery log.
            if epoch + 1 in training.get("checkpoint_epochs", ()):
                tmp = run / "candidate.tmp"
                torch.save(dict(state, model_state=network.state_dict(), epoch=epoch+1), tmp)
                tmp.replace(run / f"epoch_{epoch+1}.pt")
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
    if (cfg["dataset"]["kind"] == "unlabelled"
            and data.metadata.get("split_seed", 1234) != cfg["dataset"]["split_seed"]):
        raise ValueError("Prepared benchmark and requested split seed differ")
    if cfg["dataset"]["kind"] == "categorical_sbm":

        def generator_settings(settings):
            return {k: v for k, v in settings.items() if k not in ("path", "input")}

        if generator_settings(data.metadata["generator"]) != generator_settings(cfg["dataset"]):
            raise ValueError("Synthetic generator settings changed. Prepare a new dataset.")
    splits = subset(data, cfg)
    train_ids = splits["train"]
    kind = cat.profile_kind(spec["variant"])
    fingerprint = file_hash(path)
    sources = None
    if spec.get("source_cache"):
        sources = source_store.read_bank(cfg, fingerprint, index_hash(train_ids))
    else:
        data = _profile_view(data, train_ids, kind)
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
        checkpoint_selection=("validation candidates" if training.get("checkpoint_epochs")
                              else "fixed final update"),
        teacher_condition=False,
        profile_kind=kind,
        flow_objective=(("mean per graph of binary cross-entropy over all unordered pairs"
                         if spec["flow"] == "discrete" else
                         "mean per graph of squared velocity error over all unordered pairs")
                        if cfg["dataset"]["kind"] == "unlabelled" else
                        "mean per graph of equally weighted node and unordered pair means"),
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
    priors = sources["priors"] if sources else _priors(data, train_ids, kind)
    seed_everything(stage_seed(training["seed"], 20))
    network = make_network(cfg, nt, et, device)
    identity = (fingerprint, manifest["config_sha256"], pred_hash)
    if sources:
        if pred_hash != sources["predictor_sha256"] or not reused:
            raise ValueError("Predictor differs from the staged training sources")
        manifest.update(sources_sha256=sources["fingerprint"], source_seconds=sources["seconds"])
        identity += (sources["fingerprint"],)
    prior_setup = previous.get("setup_seconds", 0.0)
    manifest["setup_seconds"] = prior_setup + perf_counter() - start
    write_json(run / "manifest.json", manifest)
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
        degree_bank=torch.from_numpy(np.concatenate(bank)),
        degree_offsets=torch.from_numpy(offsets),
        degree_bank_graph_indices=torch.tensor(train_ids),
    )
    pair_hash, updates, flow_seconds, prior_flow = _fit_flow(
        cfg, data, train_ids, predictor, priors, network, device, run, identity, state, sources
    )
    state["model_state"] = network.state_dict()
    checkpoint = run / "best.pt"
    torch.save(state, checkpoint)
    synchronize(device)
    invocation = perf_counter() - start
    manifest.update(
        status="complete",
        candidates={str(e): file_hash(run / f"epoch_{e}.pt")
                    for e in training.get("checkpoint_epochs", [])},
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
    for component in ("profile_state", "model_state"):
        for name, value in state[component].items():
            if not torch.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite checkpoint tensor {component}.{name}")
    predictor = ProfilePredictor(cfg["categorical"].get("profile_hidden", cfg["model"]["hidden"])).to(device)
    network = make_network(cfg, len(state["node_vocab"]), len(state["edge_vocab"]), device)
    predictor.load_state_dict(state["profile_state"])
    network.load_state_dict(state["model_state"])
    return cfg, predictor.eval(), network.eval()


@torch.no_grad()
def generate_categorical(state, checkpoint, output_dir, overrides, device):
    with thread_budget(state["config"]):
        return _generate(state, checkpoint, Path(output_dir), overrides, device)


def _degree_draws(state, gen):
    """Draw with replacement, optionally within each supplied reference size."""
    offsets = state["degree_offsets"].numpy()
    bank = state["degree_bank"].numpy()
    lengths = np.diff(offsets)
    sizes = gen.get("sizes")
    if sizes is not None:
        sizes = np.asarray(sizes)
        if sizes.ndim != 1 or not sizes.size or sizes.dtype.kind not in "iu":
            raise ValueError("Supply a nonempty vector of integer reference sizes")
        pools = {n: np.flatnonzero(lengths == n) for n in np.unique(sizes)}
        if any(not len(pool) for pool in pools.values()):
            raise ValueError("Reference sizes must be present in the training bank")
        gen.update(sizes=sizes.tolist(), count=len(sizes))
    draws = []
    for i in range(int(gen["count"])):
        start = perf_counter()
        rng = np.random.default_rng(stage_seed(int(gen["seed"]), i, 30))
        if sizes is None:
            idx = int(rng.integers(len(lengths)))
        else:
            idx = int(rng.choice(pools[sizes[i]]))
        d = rng.permutation(bank[offsets[idx] : offsets[idx + 1]])
        draws.append((idx, d, perf_counter() - start))
    return draws


def _generate(state, checkpoint, dest, overrides, device):
    cfg, predictor, model = _restore(state, device)
    spec = cfg["categorical"]
    gen = sampling_settings(cfg, {**cfg["generation"], **(overrides or {})})
    flow = spec["flow"]
    draws = _degree_draws(state, gen)
    count, steps, seed = len(draws), int(gen["steps"]), int(gen["seed"])
    if min(count, steps) < 1:
        raise ValueError("Positive generation count and steps required")
    dest.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    ids = state["degree_bank_graph_indices"].numpy()
    # Allocate only to the maxima actually drawn, particularly for COLLAB.
    max_n = max(len(d) for _, d, _ in draws)
    max_m = int(max(d.sum() for _, d, _ in draws) // 2)
    binary = cfg["dataset"]["kind"] == "unlabelled"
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
        arrays[prefix + "edges"] = np.zeros((count, max_n, max_n), dtype=np.uint8 if binary else np.int16)
    elapsed = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with (dest / "samples.jsonl").open("w", encoding="utf8") as audits:
        for i, (idx, d, draw_seconds) in enumerate(draws):
            synchronize(device)
            start = perf_counter()
            n = len(d)
            degree = tensor(d, device)
            context = (
                f"{cfg['dataset']['name']} {spec['variant']} {flow}/{gen['method']} "
                f"seed={cfg['training']['seed']} generation_seed={seed} sample={i} "
                f"training_degree_graph_index={int(ids[idx])} n={n}"
            )
            pred = predictor(degree).cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError(f"Nonfinite curvature prediction for {context}")
            x0, e0, info, hh = cat.build_source(
                d, pred, state["priors"], cfg, stage_seed(seed, i, 31), return_hh=True
            )
            initial = encode(x0, e0, model.n_types, model.e_types, device)
            generator = torch.Generator(device=device).manual_seed(stage_seed(seed, i, 32))
            try:
                (x, e), calls = sample(model, initial, degree, steps, flow, gen["method"], generator)
            except FloatingPointError as error:
                raise FloatingPointError(f"{error} for {context}") from error
            synchronize(device)
            seconds = perf_counter() - start + draw_seconds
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
    for prefix in ("", "source_"):
        edges = arrays[prefix + "edges"]
        arrays[prefix + "adjacency"] = edges if binary else (edges != 0).astype(np.uint8)
    np.savez_compressed(path, **arrays)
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
            profile_origin="predicted",
            device=str(device),
            source_config=cfg["source"],
            hardware=torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or platform.machine(),
            end_to_end_sampling_seconds=elapsed,
            mean_seconds_per_sample=elapsed / count,
            timing_scope="degree sampling through decoding, excluding model loading and artifact writing",
            generation_inputs=("checkpoint and reference sizes only, no graph alignment"
                               if "sizes" in gen else "checkpoint only, no graph alignment"),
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
    data = _profile_view(data, ids, cat.profile_kind(cfg["categorical"]["variant"]))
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
            flow_loss=_objective(cfg, node, pair),
            diagnostics_seconds=perf_counter() - start,
        ),
    )
    return dest
