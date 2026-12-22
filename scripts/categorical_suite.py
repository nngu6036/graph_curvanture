"""Shared, read-only checks for categorical suite artifacts and paired budgets."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
FLOWS = ("continuous", "discrete")
VARIANTS = ("A1", "A2", "B1", "B2", "C1", "C2")
STRUCTURE = ("degree_condition_mae", "degree_mmd2", "clustering_mmd2", "spectral_mmd2")
CATEGORIES = ("node_type_mmd2", "edge_type_mmd2", "joint_type_mmd2")
CONTRASTS = (
    ("af4_A", "A1", "C1"),
    ("af4_B", "B2", "C2"),
    ("categories_GW", "B1", "A1"),
    ("categories_FGW", "B2", "A2"),
    ("alignment_A", "A2", "A1"),
    ("alignment_B", "B2", "B1"),
)


def policy(variant: str) -> tuple[str, str]:
    source = {
        "A1": "af4",
        "A2": "af4",
        "B1": "af4+category_mixing",
        "B2": "af4+category_mixing",
        "C1": "random_legal_switches",
        "C2": "category_mixing",
    }[variant]
    return source, "FGW" if variant in {"A2", "B2", "C2"} else "GW"


def repository_path(value) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPOSITORY / path).resolve()


def digest(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_json(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_json(path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def load_suite(path) -> dict:
    suite = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(suite, dict) or suite.get("kind") != "categorical_suite":
        raise ValueError("Expected kind: categorical_suite")
    for key in ("datasets", "variants", "seeds"):
        values = suite.get(key)
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"Suite {key} must be a nonempty list without duplicates")
    if any(v not in VARIANTS for v in suite["variants"]):
        raise ValueError("Unknown categorical source variant")
    if any(type(s) is not int or s < 0 for s in suite["seeds"]):
        raise ValueError("Suite seeds must be nonnegative integers")
    if suite.get("purpose") not in {"pilot", "main"}:
        raise ValueError("Categorical suite purpose must be pilot or main")
    return suite


def frozen_settings(config: dict) -> dict:
    """Settings retained when carrying the pilot's choice into the main study.

    Full-fit epoch/sample counts and subset limits intentionally differ from the
    pilot. Dataset-specific schemas and vocabularies also differ.
    """
    result = {key: deepcopy(config[key]) for key in ("model", "source", "alignment")}
    result["training"] = {
        key: config["training"][key]
        for key in ("learning_rate", "batch_size")
        if key in config["training"]
    }
    result["generation"] = {"steps": config["generation"]["steps"]}
    result["categorical"] = {key: config["categorical"][key] for key in ("profile_epochs", "lambda_mix")}
    return result


def checked_run(metrics_path: Path, split: str = "val") -> dict:
    """Read a completed run, checking the artifact chain without loading models."""
    metrics_path = Path(metrics_path)
    metrics = read_json(metrics_path)
    if metrics.get("reference_split") != split:
        raise ValueError(
            f"Expected {split} references, got {metrics.get('reference_split')}: {metrics_path}"
        )
    generation_path = metrics_path.parent / "manifest.json"
    generation = read_json(generation_path)
    checkpoint = repository_path(generation["checkpoint"])
    training_path = checkpoint.parent / "manifest.json"
    training = read_json(training_path)
    if training.get("status") != "complete":
        raise ValueError(f"Incomplete training: {training_path}")
    config_path = checkpoint.parent / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("categorical"), dict):
        raise ValueError(f"Not a categorical run: {config_path}")
    categorical = config["categorical"]
    flow, variant = categorical.get("flow"), categorical.get("variant")
    if flow not in FLOWS or variant not in VARIANTS:
        raise ValueError(f"Unknown categorical flow/variant: {config_path}")
    if training.get("flow") != flow or training.get("variant") != variant:
        raise ValueError(f"Config/manifest flow or variant mismatch: {training_path}")
    dataset_hash = metrics["dataset_sha256"]
    if any(record.get("dataset_sha256") != dataset_hash for record in (training, generation)):
        raise ValueError(f"Dataset fingerprints disagree: {metrics_path}")
    checkpoint_hash = digest(checkpoint)
    if (
        generation.get("checkpoint_sha256") != checkpoint_hash
        or training.get("checkpoint_sha256", checkpoint_hash) != checkpoint_hash
    ):
        raise ValueError(f"Checkpoint fingerprint disagrees: {checkpoint}")
    samples_path = metrics_path.parent / "samples.npz"
    if generation.get("samples_sha256") != digest(samples_path):
        raise ValueError(f"Sample fingerprint disagrees: {samples_path}")
    if training.get("config_sha256", digest(config_path)) != digest(config_path):
        raise ValueError(f"Config fingerprint disagrees: {config_path}")
    seed = int(training["seed"])
    if seed != int(config["training"]["seed"]):
        raise ValueError(f"Training seed mismatch: {training_path}")
    return {
        "dataset": config["dataset"]["name"],
        "variant": variant,
        "flow": flow,
        "seed": seed,
        "config": config,
        "training": training,
        "generation": generation,
        "metrics": metrics,
        "metrics_path": metrics_path,
        "training_path": training_path,
        "generation_path": generation_path,
        "checkpoint": checkpoint,
        "samples_path": samples_path,
        "run_dir": checkpoint.parent.parent,
    }


def discover(root: Path, split: str = "val") -> list[dict]:
    result = []
    for path in sorted(Path(root).rglob(f"metrics_{split}.json")):
        # The categorical selector must not accidentally ingest legacy runs.
        manifest = read_json(path.parent / "manifest.json")
        config_path = repository_path(manifest["checkpoint"]).parent / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if isinstance(config, dict) and isinstance(config.get("categorical"), dict):
            result.append(checked_run(path, split))
    return result


def identity(run: dict) -> tuple:
    return run["dataset"], run["variant"], run["seed"], run["flow"]


def require_equal(label: str, a, b) -> None:
    if a != b:
        raise ValueError(f"Matched flow comparison has different {label}: {a!r} != {b!r}")


def required(record: dict, key: str, where: str):
    if key not in record or record[key] is None:
        raise ValueError(
            f"Missing pairing/budget field {key!r} in {where}; rerun with categorical provenance"
        )
    return record[key]


def verify_pair(continuous: dict, discrete: dict) -> None:
    require_equal("pair identity", identity(continuous)[:3], identity(discrete)[:3])
    for key in (
        "dataset_sha256",
        "pair_sha256",
        "predictor_sha256",
        "train_subset_sha256",
        "val_subset_sha256",
        "updates",
        "examples",
        "parameters",
        "splits",
        "seed",
    ):
        require_equal(
            key,
            required(continuous["training"], key, "training manifest"),
            required(discrete["training"], key, "training manifest"),
        )
    for key in ("source_sha256", "network_evaluations_per_sample", "hardware"):
        require_equal(
            key,
            required(continuous["generation"], key, "generation manifest"),
            required(discrete["generation"], key, "generation manifest"),
        )
    require_equal(
        "validation reference IDs",
        required(continuous["metrics"], "val_indices_sha256", "metrics"),
        required(discrete["metrics"], "val_indices_sha256", "metrics"),
    )
    for run in (continuous, discrete):
        require_equal(
            "validation subset/reference IDs",
            run["metrics"]["val_indices_sha256"],
            run["training"]["val_subset_sha256"],
        )
        for key in ("updates", "examples", "parameters"):
            value = run["training"][key]
            if type(value) is not int or value < 1:
                raise ValueError(f"Invalid positive training budget {key}: {value}")
        if not run["generation"]["hardware"]:
            raise ValueError("Generation hardware identity is empty")
        generation = run["generation"]["generation"]
        expected = "euler" if run["flow"] == "continuous" else "categorical"
        if generation["method"] != expected:
            raise ValueError(f"Pilot requires one-call {expected} sampler, got {generation['method']}")
        if int(run["generation"]["network_evaluations_per_sample"]) != int(generation["steps"]):
            raise ValueError("Recorded pilot call count differs from one-call step budget")
        for key in ("mean_seconds_per_sample",):
            value = required(run["generation"], key, "generation manifest")
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid timing {key}")
        if int(run["metrics"]["generated"]["generated_count"]) != int(generation["count"]):
            raise ValueError("Generated sample count differs from generation budget")
    for key in ("count", "steps", "seed"):
        require_equal(
            f"generation.{key}",
            continuous["generation"]["generation"][key],
            discrete["generation"]["generation"][key],
        )
    for key in ("model", "source", "alignment", "training"):
        a, b = deepcopy(continuous["config"][key]), deepcopy(discrete["config"][key])
        require_equal(f"config.{key}", a, b)
    a, b = deepcopy(continuous["config"]["categorical"]), deepcopy(discrete["config"]["categorical"])
    for value in (a, b):
        value.pop("flow", None)
    require_equal("categorical source and profile settings", a, b)


def finite_metric(run: dict, name: str, population: str = "generated") -> float:
    value = run["metrics"].get(population, {}).get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Missing or nonfinite {population}.{name}: {run['metrics_path']}")
    return float(value)


def winner_score(a: float, b: float, tolerance: float) -> float:
    """Lower is better; score a against b as win=1, tie=.5, loss=0."""
    return 0.5 if abs(a - b) <= tolerance else float(a < b)
