"""Shared single-model stages for external generators of typed graphs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from filelock import FileLock
import numpy as np
import torch
import torch.nn.functional as F

from af4_flow.categorical_data import load_dataset
from af4_flow.categorical_pipeline import index_hash, thread_budget
from af4_flow.config import file_hash
from af4_flow.pipeline import device_for, seed_everything
from scripts import graph_pipeline as pipeline
from scripts.baselines import runtime
from scripts.categorical_suite import hash_json, read_json
from scripts.paper_experiments import score_populations
from scripts.study_plan import atomic_json
from scripts.study_worker import schedule


def _source_dir(repo):
    return repo / "src" if (repo / "src").is_dir() else repo


def checkout(env, entry):
    value = os.environ.get(env)
    if not value or not (Path(value).expanduser() / entry).is_file():
        raise ValueError(f"Set {env} to the checkout directory containing {entry}")
    repo = Path(value).expanduser().resolve()
    # Extracted archives work too. A moved checkout with the same sources is valid.
    source = _source_dir(repo)
    digest = hash_json(
        {
            p.relative_to(repo).as_posix(): file_hash(p)
            for p in source.rglob("*.py")
            if not any(part.startswith(".") for part in p.relative_to(source).parts)
        }
    )
    return repo, digest


@contextmanager
def upstream_imports(repo, packages):
    """Keep upstream absolute imports such as 'src' and 'models' local to a stage."""
    for name in packages:
        module = sys.modules.get(name)
        if (
            module is not None
            and repo not in Path(getattr(module, "__file__", "") or "").resolve().parents
        ):
            raise RuntimeError(f"Conflicting import {name!r}. Run this wrapper in a fresh process.")
    original = sys.path.copy()
    loaded = set(sys.modules)
    source = _source_dir(repo)
    sys.path[:0] = [str(source)] if source == repo else [str(source), str(repo)]
    try:
        # A namespace directory such as DeFoG's flow_matching has no __init__.py.
        # Pin it to the checkout even if a regular package is installed elsewhere.
        for name in packages:
            folder = source / name
            if name not in loaded and folder.is_dir() and not (folder / "__init__.py").exists():
                spec = PathFinder.find_spec(name, [str(source)])
                sys.modules[name] = module_from_spec(spec)
        yield
    finally:
        sys.path[:] = original
        for name in set(sys.modules) - loaded:
            if name.partition(".")[0] in packages:
                sys.modules.pop(name, None)


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_transformer(model):
    for key in ("hidden", "heads", "layers"):
        positive_int(model[key], f"model.{key}")
    if model["hidden"] < 2 or model["hidden"] % model["heads"]:
        raise ValueError("model.hidden must be at least 2 and divisible by model.heads")


def pyg_graphs(data, indices):
    """One-hot node labels and both directions of each typed edge. Class 0 is absent."""
    from torch_geometric.data import Data

    graphs = []
    for i in indices:
        x = torch.as_tensor(data.nodes[i], dtype=torch.long)
        e = torch.as_tensor(data.edges[i], dtype=torch.long)
        u, v = e.nonzero(as_tuple=True)
        graphs.append(
            Data(
                x=F.one_hot(x, len(data.node_vocab)).float(),
                edge_index=torch.stack((u, v)),
                edge_attr=F.one_hot(e[u, v], len(data.edge_vocab)).float(),
                y=torch.empty(1, 0),
            )
        )
    return graphs


def pyg_batch(data, indices):
    from torch_geometric.data import Batch

    return Batch.from_data_list(pyg_graphs(data, indices))


def _draw(adapter, data, sizes, batch_size):
    """Preserve all draws, including disconnected graphs, and check labels before casting."""
    count, width = len(sizes), max(sizes)
    nodes = np.zeros((count, width), dtype=np.int32)
    edges = np.zeros((count, width, width), dtype=np.uint8)
    for start in range(0, count, batch_size):
        requested = sizes[start : start + batch_size]
        batch = adapter.generate(requested)
        if len(batch) != len(requested):
            raise ValueError("Wrong number of generated graphs")
        for i, (x, e) in enumerate(batch, start):
            n = sizes[i]
            if (
                x.shape != (n,)
                or e.shape != (n, n)
                or e.diagonal().any()
                or not np.array_equal(e, e.T)
                or x.dtype.kind not in "iu"
                or e.dtype.kind not in "iu"
                or x.min() < 0
                or x.max() >= len(data.node_vocab)
                or e.min() < 0
                or e.max() >= len(data.edge_vocab)
            ):
                raise ValueError(f"Invalid graph size, adjacency or label at draw {i}")
            nodes[i, :n], edges[i, :n, :n] = x, e
    return nodes, edges


class GraphWrapper:
    """An adapter supplies model, optimizer, loss(train_indices) and generate(sizes)."""

    name: str
    flow: str
    env: str
    entry: str
    packages: tuple[str, ...]

    def adapter(self, data, settings, device):
        raise NotImplementedError

    def __init__(
        self,
        dataset,
        seed=None,
        *,
        config=None,
        output="outputs/pipeline",
        device="auto",
        split=None,
    ):
        if dataset not in pipeline.BINARY + pipeline.ATTRIBUTED:
            raise ValueError(f"Unknown dataset {dataset!r}")
        self.settings = pipeline.pipeline_options(
            self.name.lower(), config, dataset, strict_sections=True
        )
        self.dataset = dataset
        self.seed = self.settings["seed"] if seed is None else seed
        self.split = self.settings["split"] if split is None else split
        self.device = device
        self.output = Path(output).resolve()
        self.validate()
        relative = Path(dataset) / self.name / f"seed{self.seed}" / self.flow
        self.data_dir = self.output / "data" / dataset
        self.model_dir = self.output / "models" / relative
        run = self.split + "-" + hash_json(self.settings["generation"])[:12]
        self.sample_dir = self.output / "samples" / relative / run

    def validate(self):
        if self.split not in ("val", "test"):
            raise ValueError("Choose split val or test")
        gen = self.settings["generation"]
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Model seed must be an unsigned 32-bit integer")
        draw_seed = self.seed + 10000 if gen["seed"] is None else gen["seed"]
        if type(draw_seed) is not int or not 0 <= draw_seed < 2**32:
            raise ValueError("Set generation.seed to an unsigned 32-bit integer")
        for section, keys in (
            ("training", ("epochs", "batch_size")),
            ("generation", ("count", "steps")),
        ):
            for key in keys:
                positive_int(self.settings[section][key], f"{section}.{key}")
        if gen["batch_size"] is not None:
            positive_int(gen["batch_size"], "generation.batch_size")

    def _dataset(self):
        archive = pipeline.prepared_dataset(self.dataset, self.output)["archive"]
        data = load_dataset(self.data_dir / "targets.npz")
        key = dict(
            dataset=self.dataset,
            seed=self.seed,
            variant=self.name,
            flow=self.flow,
            dataset_sha256=archive["sha256"],
            train_subset_sha256=archive["hashes"]["train"],
        )
        return data, key

    def train(self, *, download=False):
        repo, digest = checkout(self.env, self.entry)
        if not (self.data_dir / "prepared.json").is_file():
            opts = pipeline.pipeline_options("dataset", None, self.dataset)
            pipeline.prepare_dataset(self.dataset, self.output, opts, download)
        data, key = self._dataset()
        training = self.settings["training"]
        identity = dict(
            key, upstream_sha256=digest, model=self.settings["model"], training=training
        )
        dest = self.model_dir
        dest.mkdir(parents=True, exist_ok=True)
        epoch = training["epochs"]
        with FileLock(str(dest) + ".lock", timeout=0), thread_budget({"categorical": {}}):
            if (dest / "trained.json").exists():
                fit, checkpoint, _ = self._trained(key)
                if fit["identity"] != identity:
                    raise ValueError("Training settings or checkout changed. Use a fresh --output.")
                return checkpoint
            with upstream_imports(repo, self.packages):
                seed_everything(self.seed)
                adapter = self.adapter(data, self.settings, device_for(self.device))
                fit = runtime.fit(
                    adapter,
                    training,
                    data.connected_splits["train"],
                    dest,
                    [epoch],
                    self.seed,
                    identity,
                    resume=True,
                )
            pipeline._save(
                dest / "trained.json",
                key=key,
                fit_sha256=file_hash(dest / "manifest.json"),
                checkpoint_sha256=fit["candidates"][str(epoch)],
            )
        return dest / f"epoch_{epoch}.pt"

    def _trained(self, key):
        dest = self.model_dir
        record = pipeline._read(dest / "trained.json")
        path = dest / "manifest.json"
        if record["key"] != key or record["fit_sha256"] != file_hash(path):
            raise ValueError("Different training data, seed or model manifest")
        fit = read_json(path)
        checkpoint = dest / f"epoch_{fit['config']['epochs']}.pt"
        if file_hash(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError(f"Modified checkpoint at {checkpoint}")
        return fit, checkpoint, dict(key, checkpoint_sha256=record["checkpoint_sha256"])

    def _generation(self, fit):
        gen = dict(self.settings["generation"], method=self.name.lower())
        if gen["seed"] is None:
            gen["seed"] = self.seed + 10000
        if gen["batch_size"] is None:
            gen["batch_size"] = fit["config"]["batch_size"]
        return gen

    def _samples(self, key, gen):
        manifest = pipeline._read(self.sample_dir / "manifest.json")
        path = self.sample_dir / "samples.npz"
        if (
            any(manifest[k] != v for k, v in key.items())
            or manifest["generation"] != gen
            or manifest["samples_sha256"] != file_hash(path)
        ):
            raise ValueError("Different model, sampling settings or modified samples")
        return path, manifest

    @torch.no_grad()
    def generate(self):
        repo, digest = checkout(self.env, self.entry)
        data, key = self._dataset()
        fit, checkpoint, key = self._trained(key)
        saved = fit["identity"]
        if saved["upstream_sha256"] != digest:
            raise ValueError(f"{self.env} sources differ from training")
        gen = self._generation(fit)
        dest = self.sample_dir
        dest.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(dest) + ".lock", timeout=0), thread_budget({"categorical": {}}):
            if dest.exists():
                return self._samples(key, gen)[0]
            settings = dict(model=saved["model"], training=saved["training"], generation=gen)
            with upstream_imports(repo, self.packages):
                seed_everything(self.seed)
                adapter = self.adapter(data, settings, device_for(self.device))
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                adapter.model.load_state_dict(state)
                adapter.model.eval()
                seed_everything(gen["seed"])
                start = perf_counter()
                degrees, ids = schedule(data, [], self.split, gen["seed"], gen["count"])
                sizes = list(map(len, degrees))
                nodes, edges = _draw(adapter, data, sizes, gen["batch_size"])
                elapsed = perf_counter() - start
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp) / "stage"
                stage.mkdir()
                path = stage / "samples.npz"
                np.savez_compressed(
                    path,
                    sample_ids=np.arange(len(ids)),
                    size_graph_indices=ids,
                    num_nodes=sizes,
                    nodes=nodes,
                    edges=edges,
                    adjacency=edges != 0,
                )
                pipeline._save(
                    stage / "manifest.json",
                    **key,
                    generation=gen,
                    samples_sha256=file_hash(path),
                    node_vocab=data.node_vocab,
                    edge_vocab=data.edge_vocab,
                    sampling_seconds=elapsed,
                )
                stage.rename(dest)
        return dest / "samples.npz"

    def evaluate(self):
        """Replay saved typed draws without importing the upstream project."""
        data, key = self._dataset()
        fit, _, key = self._trained(key)
        gen = self._generation(fit)
        path, manifest = self._samples(key, gen)
        ids = data.connected_splits
        refs = ids[self.split]
        with np.load(path, allow_pickle=False) as saved:
            nodes, edges = saved["nodes"], saved["edges"]
            draws = [(x[:n], e[:n, :n]) for x, e, n in zip(nodes, edges, saved["num_nodes"])]
        with thread_budget({"categorical": {}}):
            scores = score_populations([draws], data, ids, refs, self.split)[0]
        metrics = self.sample_dir / f"metrics_{self.split}.json"
        atomic_json(
            metrics,
            dict(
                **key,
                generated=scores,
                reference_split=self.split,
                reference_indices_sha256=index_hash(refs),
                connected_splits={k: len(v) for k, v in ids.items()},
                network_calls=gen["steps"],
                samples_sha256=manifest["samples_sha256"],
                training_seconds=fit["train_seconds"],
                sampling_seconds=manifest["sampling_seconds"],
            ),
        )
        return metrics


def main(wrapper, argv=None):
    parser = argparse.ArgumentParser(description=wrapper.__doc__)
    parser.add_argument("stage", choices=("train", "generate", "evaluate"))
    parser.add_argument(
        "--dataset", required=True, choices=sorted(pipeline.BINARY + pipeline.ATTRIBUTED)
    )
    parser.add_argument("--seed", type=int, help="Training seed, default 101")
    parser.add_argument(
        "--config", type=Path, help=f"Overrides for configs/pipeline/{wrapper.name.lower()}.yaml"
    )
    parser.add_argument(
        "--output", "--output-dir", "--root", type=Path, default=Path("outputs/pipeline")
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--split", choices=("val", "test"))
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing raw inputs during training"
    )
    args = parser.parse_args(argv)
    try:
        model = wrapper(
            args.dataset,
            args.seed,
            config=args.config,
            output=args.output,
            device=args.device,
            split=args.split,
        )
        if args.stage == "train":
            print("Checkpoint", model.train(download=args.download))
        elif args.stage == "generate":
            print("Samples", model.generate())
        else:
            print("Metrics", model.evaluate())
    except (ValueError, FileNotFoundError, ImportError) as error:
        parser.error(str(error))
