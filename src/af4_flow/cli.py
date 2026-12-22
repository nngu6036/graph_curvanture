"""Portable staged commands; run from the repository root."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config
from .data import prepare_dataset
from .pipeline import diagnose, evaluate, generate, train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AF4 source graph flow matching research starter")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="compute exact AF4 and freeze splits")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--input", help="override the input path, e.g. a local GDSS CSV with its index JSON beside it")
    prepare.add_argument("--download", action="store_true",
                         help="fetch missing, checksum-verified GDSS files for QM9 or ZINC250k")
    prepare.add_argument("--overwrite", action="store_true")
    training = commands.add_parser("train", help="train profile predictor and conditional flow")
    training.add_argument("--config", required=True)
    training.add_argument("--run-dir", required=True)
    training.add_argument("--resume", action="store_true", help="resume interrupted categorical training")
    sampling = commands.add_parser("generate", help="sample without loading any target graph")
    sampling.add_argument("--checkpoint", required=True)
    sampling.add_argument("--output-dir", required=True)
    sampling.add_argument("--count", type=int)
    sampling.add_argument("--seed", type=int)
    sampling.add_argument("--steps", type=int)
    sampling.add_argument("--method", choices=["euler", "heun", "categorical"])
    sampling.add_argument("--device", default="auto")
    scoring = commands.add_parser("evaluate", help="score generated and source-only graphs")
    scoring.add_argument("--dataset", required=True)
    scoring.add_argument("--samples", required=True)
    scoring.add_argument("--split", choices=["val", "test"], default="val")
    diagnostics = commands.add_parser("diagnose", help="held-out profile, source, alignment and flow losses")
    diagnostics.add_argument("--checkpoint", required=True)
    diagnostics.add_argument("--dataset", required=True)
    diagnostics.add_argument("--output", required=True)
    diagnostics.add_argument("--split", choices=["val", "test"], default="val")
    diagnostics.add_argument("--device", default="auto")
    smoke = commands.add_parser("smoke", help="small CPU pipeline check; no benchmark claims")
    smoke.add_argument("--config", default="configs/smoke.yaml")
    smoke.add_argument("--run-dir", default=None)
    profile = commands.add_parser("profile", help="measure categorical costs without launching a suite")
    profile.add_argument("--config", default="configs/categorical/profile.yaml")
    profile.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_dataset(load_config(args.config), input_path=args.input,
                                 overwrite=args.overwrite, download=args.download)
    elif args.command == "profile":
        from .profiling import profile_costs
        result = profile_costs(load_config(args.config), args.run_dir)
    elif args.command == "train":
        result = train(load_config(args.config), args.run_dir, resume=args.resume)
    elif args.command == "generate":
        overrides = {k: getattr(args, k) for k in ("count", "seed", "steps", "method") if getattr(args, k) is not None}
        result = generate(args.checkpoint, args.output_dir, overrides=overrides, device_name=args.device)
    elif args.command == "evaluate":
        result = evaluate(args.dataset, args.samples, args.split)
    elif args.command == "diagnose":
        result = diagnose(args.checkpoint, args.dataset, args.output, args.split, args.device)
    else:
        cfg = load_config(args.config)
        name = "smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        parent = "outputs/categorical" if "categorical" in cfg else "outputs/af4"
        root = Path(args.run_dir or Path(parent)/name)
        root.mkdir(parents=True, exist_ok=False)
        cfg["dataset"]["path"] = str(root/"data.npz")
        data = prepare_dataset(cfg)
        checkpoint = train(cfg, root/"train")
        samples = generate(checkpoint, root/"generation", device_name="cpu")
        result = evaluate(data, samples, "val")
    print(Path(result).resolve())
