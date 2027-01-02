"""Independently runnable dataset, construction, training and generation stages."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import sys
import tempfile

from filelock import FileLock
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from af4_flow import categorical_data, categorical_pipeline as cp, source_store
from af4_flow.benchmarks import UNLABELLED, SUPPLEMENTARY
from af4_flow.categorical import BINARY_POLICIES
from af4_flow.config import file_hash, load_config, merge
from af4_flow.pipeline import device_for
from scripts.categorical_suite import hash_json, read_json
from scripts.paper_experiments import score_draws
from scripts.run_poc import _fit, _sample
from scripts.study_plan import FLOW_LABELS, archive_record, atomic_json

CONFIGS = ROOT / "configs" / "pipeline"
STAGES = {
    "prepare": "dataset",
    "sources": "construction",
    "train": "train",
    "evaluate": "generation",
}
BINARY = UNLABELLED + SUPPLEMENTARY
ATTRIBUTED = tuple(p.stem for p in (ROOT / "configs/categorical/datasets").glob("*.yaml"))


def _save(path, **body):
    atomic_json(path, dict(body, fingerprint=hash_json(body)), immutable=True)


def _read(path):
    if not path.is_file():
        raise ValueError(
            f"Missing artifact {path}. Run the preceding stage with the same settings."
        )
    value = read_json(path)
    checksum = value.pop("fingerprint")
    if checksum != hash_json(value):
        raise ValueError(f"Modified pipeline metadata at {path}")
    return value


def pipeline_options(config, path, name, *, strict_sections=False):
    """Apply dataset-specific defaults before the caller's partial overrides."""
    default = CONFIGS / (config + ".yaml")
    settings = load_config(default)
    overrides = load_config(path) if path else {}

    # A caller's explicit generic override takes precedence over the shipped
    # attributed defaults. An attributed override in that same file wins last.
    def specialize(mapping):
        specific = mapping.pop("attributed", {})
        if not isinstance(specific, dict):
            raise ValueError("Expected a mapping in attributed")
        return merge(mapping, specific) if name in ATTRIBUTED else mapping

    settings, overrides = specialize(settings), specialize(overrides)
    if config != "dataset":
        unknown = set(overrides) - set(settings)
        if unknown:
            raise ValueError(f"Unexpected {config} settings: {sorted(unknown)}")
    if strict_sections:
        for section, options in overrides.items():
            if isinstance(settings[section], dict):
                if not isinstance(options, dict):
                    raise ValueError(f"Expected a mapping in {section}")
                unknown = set(options) - set(settings[section])
                if unknown:
                    raise ValueError(f"Unexpected {section} settings: {sorted(unknown)}")
    return merge(settings, overrides)


def prepare_dataset(name, output, opts, download=False):
    folder = output / "data" / name
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "targets.npz"
    if name in BINARY:
        definition = dict(kind="unlabelled", name=name, split_seed=1234)
        default_archive = Path("data/af4/benchmarks") / (name + ".npz")
    else:
        definition = load_config(ROOT / "configs/categorical/datasets" / (name + ".yaml"))[
            "dataset"
        ]
        default_archive = Path(definition["path"])
    cfg = merge(definition, opts.get("dataset", {}))
    if (cfg["name"], cfg["kind"]) != (name, definition["kind"]):
        raise ValueError("Dataset config does not match --dataset")
    if name in BINARY and (
        cfg["split_seed"] != 1234 or set(cfg) - {"kind", "name", "split_seed", "input", "path"}
    ):
        raise ValueError("Unlabelled benchmarks use their fixed recipe and split seed 1234")
    cfg["path"] = str(dest)
    explicit = opts.get("archive")
    archive = Path(explicit) if explicit else default_archive
    reuse = explicit or (
        opts.get("reuse_archive") and not opts.get("dataset") and archive.is_file()
    )
    with FileLock(str(folder / "prepare.lock")):
        record = folder / "prepared.json"
        if record.exists():
            saved = _read(record)
            if (
                saved["dataset"] != cfg
                or saved["options"] != opts
                or file_hash(dest) != saved["archive"]["sha256"]
            ):
                raise ValueError("Prepared data or config changed. Choose a fresh --output.")
        else:
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                tmp = Path(temp) / dest.name
                if reuse:
                    shutil.copyfile(archive, tmp)
                else:
                    categorical_data.prepare_dataset(
                        dict(dataset=dict(cfg, path=str(tmp))),
                        download=download and cfg["kind"] != "categorical_sbm",
                    )
                data = categorical_data.load_dataset(tmp)
                if (
                    data.metadata["name"] != name
                    or data.metadata.get("split_seed") != cfg["split_seed"]
                    or data.metadata["molecular"] != (cfg["kind"] == "categorical_molecules")
                ):
                    raise ValueError("Archive and requested dataset definition differ")
                info = archive_record(tmp, name)
                info["path"] = dest.as_posix()
                if dest.exists() and file_hash(dest) != info["sha256"]:
                    raise ValueError(f"Existing dataset differs at {dest}")
                tmp.replace(dest)
                _save(record, options=opts, dataset=cfg, archive=info)
    print("Prepared", dest, _read(record)["archive"]["counts"])


def prepared_dataset(name, output):
    """Verify the shared archive independently of any source policy."""
    folder = output / "data" / name
    prepared = _read(folder / "prepared.json")
    if (
        prepared["dataset"]["name"] != name
        or file_hash(folder / "targets.npz") != prepared["archive"]["sha256"]
    ):
        raise ValueError("Dataset name or prepared archive has changed")
    return prepared


def _context(args, settings):
    name = args.dataset
    seed = args.seed if args.seed is not None else settings.get("seed", 101)
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative seed")
    policy = settings["policy" if name in BINARY else "attributed_policy"]
    choices = BINARY_POLICIES if name in BINARY else ("B2", "C2")
    if policy not in choices:
        raise ValueError(f"Choose one construction policy from {choices}")
    data_dir = args.output / "data" / name
    prepared = prepared_dataset(name, args.output)
    info = prepared["archive"]
    source_dir = data_dir / "sources" / policy / f"seed{seed}"
    model_dir = args.output / "models" / name / policy / f"seed{seed}"
    key = dict(
        dataset=name,
        seed=seed,
        policy=policy,
        archive=info["sha256"],
        train=info["hashes"]["train"],
    )
    return prepared, key, source_dir, model_dir


def _source_config(prepared, key, folder, models, opts, device):
    binary = key["dataset"] in BINARY
    cfg = load_config(
        ROOT / ("configs/paper/unlabelled.yaml" if binary else "configs/paper/qm9.yaml")
    )
    cfg["dataset"] = prepared["dataset"]
    cfg["training"].update(seed=key["seed"], device=device)
    cfg["source"].update(opts["source"], training_guidance="target")
    p = opts["profile"]
    if (
        any(
            type(v) is not int or v < 1
            for v in (p["epochs"], p["hidden"], p["batch_size"], opts["sources_per_graph"])
        )
        or p["learning_rate"] <= 0
    ):
        raise ValueError("The MLP settings and sources_per_graph must be positive")
    cfg["categorical"].update(
        variant=key["policy"],
        lambda_mix=opts["lambda_mix"],
        trace_limit=opts["trace_limit"],
        profile_epochs=p["epochs"],
        profile_hidden=p["hidden"],
        profile_batch_size=p["batch_size"],
        profile_learning_rate=p["learning_rate"],
        source_epochs=opts["sources_per_graph"],
        source_cache=str(folder),
        predictor_cache=str(models / "curvature_mlp.pt"),
        study=hash_json(dict(key=key, construction=opts)),
    )
    return cp.validated(cfg)


def _load_sources(args, prepared, key, folder, models):
    source = _read(folder / "construction.json")
    if source["key"] != key:
        raise ValueError("Wrong source graph or estimator identity")
    cfg = _source_config(prepared, key, folder, models, source["settings"], args.device)
    bank = source_store.read_bank(cfg, key["archive"], key["train"])
    if source["bank"] != bank["fingerprint"]:
        raise ValueError("Source bank changed after construction")
    return cfg, bank


def _construct(args, opts, prepared, key, folder, models):
    opts = dict(opts, seed=key["seed"])
    cfg = _source_config(prepared, key, folder, models, opts, args.device)
    data = categorical_data.load_dataset(cfg["dataset"]["path"])
    with cp.thread_budget(cfg):
        bank = cp.construct_sources(cfg, data, key["archive"], device_for(args.device))
    _save(folder / "construction.json", key=key, settings=opts, bank=bank["fingerprint"])
    print("Source graphs", folder)
    print("Curvature estimator", cfg["categorical"]["predictor_cache"])


def _verify_weights(cfg, bank, key, folder, fit):
    """Pin the exact degree-to-curvature MLP that accompanied this flow fit."""
    checkpoint = folder / "best.pt"
    if (
        fit["status"] != "complete"
        or fit["checkpoint_sha256"] != file_hash(checkpoint)
        or fit["config_sha256"] != file_hash(folder / "config.yaml")
        or fit["sources_sha256"] != bank["fingerprint"]
        or fit["predictor_sha256"] != bank["predictor_sha256"]
        or fit["dataset_sha256"] != key["archive"]
        or fit["train_subset_sha256"] != key["train"]
        or (fit["seed"], fit["variant"], fit["flow"]) != (key["seed"], key["policy"], key["flow"])
    ):
        raise ValueError("Flow checkpoint, source bank or curvature predictor mismatch")
    predictor = Path(cfg["categorical"]["predictor_cache"])
    if file_hash(predictor) != bank["predictor_file_sha256"]:
        raise ValueError("Modified curvature estimator")
    weights = torch.load(predictor, map_location="cpu", weights_only=True)["weights"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    embedded = state["profile_state"]
    if (
        state["config"] != cfg
        or state["dataset_sha256"] != key["archive"]
        or weights.keys() != embedded.keys()
        or not all(torch.equal(weights[k], embedded[k]) for k in weights)
    ):
        raise ValueError(
            "The checkpoint contains a different curvature estimator or training config"
        )
    return checkpoint


def _train(args, settings, cfg, key, bank, folder):
    if settings["alignment"].get("kind", "degree_gw_refine") != "degree_gw_refine":
        raise ValueError("Expected degree_gw_refine alignment")
    cfg = merge(cfg, {k: settings[k] for k in ("training", "model", "alignment")})
    cfg["training"].update(seed=key["seed"], device=args.device, checkpoint_epochs=[])
    cfg["categorical"]["flow"] = key["flow"]
    cfg["generation"].update(method="auto", seed=key["seed"] + 10000)
    cfg = cp.validated(cfg)
    with FileLock(str(folder) + ".lock", timeout=0):
        _, fit, _ = _fit(cfg, folder, resume=True)
        checkpoint = _verify_weights(cfg, bank, key, folder, fit)
        _save(
            folder / "trained.json",
            key=key,
            fit_sha256=file_hash(folder / "manifest.json"),
            predictor_file_sha256=bank["predictor_file_sha256"],
            checkpoint_sha256=fit["checkpoint_sha256"],
        )
    print("Trained flow", checkpoint)


def sampling_run(split, generation):
    """Directory name for a split and its resolved sampling overrides."""
    return f"{split}-{hash_json(generation)[:12]}"


def _evaluate(args, opts, cfg, key, bank, folder):
    trained = _read(folder / "trained.json")
    if (
        trained["key"] != key
        or trained["fit_sha256"] != file_hash(folder / "manifest.json")
        or trained["checkpoint_sha256"] != file_hash(folder / "best.pt")
        or trained["predictor_file_sha256"] != bank["predictor_file_sha256"]
    ):
        raise ValueError("Different trained model or estimator")
    fit = read_json(folder / "manifest.json")
    saved = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf8"))
    if saved["categorical"]["predictor_cache"] != cfg["categorical"]["predictor_cache"]:
        raise ValueError("Training and generation predictor paths differ")
    checkpoint = _verify_weights(saved, bank, key, folder, fit)
    split = opts["split"]
    if split not in ("val", "test"):
        raise ValueError("Choose split val or test")
    config = deepcopy(saved)
    config["training"]["device"] = args.device
    gen = dict(opts["generation"])
    if set(gen) - {"count", "steps", "method", "seed"}:
        raise ValueError("Generation accepts count, steps, method and optional sampling seed")
    gen = cp.sampling_settings(config, gen)
    config["generation"].update(gen)
    if any(type(gen[k]) is not int or gen[k] < 1 for k in ("count", "steps")):
        raise ValueError("Samples and steps must be positive integers")
    if "seed" in gen and (type(gen["seed"]) is not int or gen["seed"] < 0):
        raise ValueError("Sampling seed must be a nonnegative integer")
    directory = (
        args.output
        / "samples"
        / key["dataset"]
        / key["policy"]
        / f"seed{key['seed']}"
        / key["flow"]
        / sampling_run(split, gen)
    )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock", timeout=0):
        samples, manifest = _sample(config, directory, checkpoint, fit, overrides=gen)
        if manifest["flow"] != key["flow"] or manifest["variant"] != key["policy"]:
            raise ValueError("Generation used a different model")
        data = categorical_data.load_dataset(saved["dataset"]["path"])
        scores = score_draws(config, data, samples, manifest, fit, split)
        scores.update(
            predictor_sha256=fit["predictor_sha256"],
            predictor_file_sha256=trained["predictor_file_sha256"],
            source_bank_sha256=bank["fingerprint"],
        )
        metrics = directory / f"metrics_{split}.json"
        atomic_json(metrics, scores)
    print("Samples", samples)
    print("Metrics", metrics)


def execute(stage, args, *, settings=None):
    """Run a CLI stage or reuse settings resolved by an experiment driver."""
    opts = dict(settings) if settings is not None else pipeline_options(
        STAGES[stage], args.config, args.dataset
    )
    if stage == "prepare":
        return prepare_dataset(args.dataset, args.output, opts, args.download)
    prepared, key, sources, models = _context(args, opts)
    if stage == "sources":
        return _construct(args, opts, prepared, key, sources, models)
    if args.flow is not None:
        opts["flow"] = args.flow
    if opts["flow"] not in FLOW_LABELS:
        raise ValueError("Choose continuous or discrete flow")
    cfg, bank = _load_sources(args, prepared, key, sources, models)
    key["flow"] = opts["flow"]
    directory = models / key["flow"]
    if stage == "train":
        return _train(args, opts, cfg, key, bank, directory)
    return _evaluate(args, opts, cfg, key, bank, directory)


def main(stage, description, argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if (
        "--study" in argv
        or "--phase" in argv
        or "--index" in argv
        or (
            "--root" in argv
            and "--dataset" not in argv
            and not any(x.startswith("--dataset=") for x in argv)
        )
    ):
        from scripts.study_stages import main as run_study

        return run_study(stage, description, [a for a in argv if a != "--study"])
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", required=True, choices=sorted(BINARY + ATTRIBUTED))
    parser.add_argument(
        "--config",
        "--" + STAGES[stage] + "-config",
        type=Path,
        help=f"Default configs/pipeline/{STAGES[stage]}.yaml",
    )
    parser.add_argument(
        "--output", "--output-dir", "--root", type=Path, default=Path("outputs/pipeline")
    )
    if stage == "prepare":
        parser.add_argument("--download", action="store_true", help="Fetch missing raw inputs")
    else:
        parser.add_argument("--seed", type=int, help="Model seed, default 101")
        parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    if stage in ("train", "evaluate"):
        parser.add_argument(
            "--flow", choices=list(FLOW_LABELS), help="Override the flow selected in the YAML config"
        )
    parser.add_argument(
        "--study", action="store_true", help="Use the full publication matrix. See --study --help"
    )
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    try:
        execute(stage, args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
