"""Reproduce the discrete B2 validation runs from the repository root."""
import argparse
from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
from run_poc import load_config, run_one, validated


def run(name, resume):
    cfg = load_config(ROOT / "configs" / "poc" / f"{name}.yaml")
    cfg["categorical"]["flow"] = "discrete"
    cfg["generation"]["method"] = "categorical"
    cfg["training"]["device"] = "cpu"
    cfg = validated(cfg)
    out = ROOT / "outputs" / "discrete_manuscript" / name
    report = run_one(cfg, out, resume=resume)
    assert report["flow"] == "discrete" and report["reference_split"] == "val"
    print(out / "metrics_val.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sbm_50", "qm9"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ([args.dataset] if args.dataset else ["sbm_50", "qm9"]):
        run(name, args.resume)
