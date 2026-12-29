"""Four entry points for the same immutable study and scheduler workers."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from scripts import study, study_plan as plan
from scripts.study_worker import run


def _execute(root, manifest, phase, stage, args):
    jobs = plan.phase_jobs(manifest, phase)
    selected = [
        (i, job)
        for i, job in enumerate(jobs)
        if (args.index is None or i == args.index)
        and (not args.dataset or args.dataset == job["dataset"])
        and (not args.method or args.method == job["method"])
        and (not args.flow or args.flow == job.get("flow"))
        and (args.seed is None or args.seed == job["seed"])
    ]
    if not selected:
        raise ValueError("No matching job in this phase. Check the dataset, seed, method and flow.")
    staged = set()
    for i, job in selected:
        external = job["method"] in plan.METHODS
        if stage == "sources":
            if external:
                print("External model has its own source process", job["id"])
                continue
            key = job["dataset"], job["method"], job["seed"]
            if key in staged:
                continue
            staged.add(key)
        print(f"[{i}] {stage} {job['id']}", flush=True)
        if external:
            # EDGE and DiGress use conflicting top-level Python packages.
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("study.py")),
                "--root",
                str(root),
                "worker",
                "--phase",
                phase,
                "--index",
                str(i),
                "--stage",
                stage,
                "--device",
                args.device,
                "--resume",
            ]
            if args.replay:
                cmd.append("--replay")
            subprocess.run(cmd, check=True)
        else:
            run(
                root,
                manifest,
                job,
                stage=stage,
                device=args.device,
                resume=True,
                replay=args.replay,
            )
    if stage == "evaluate" and not args.no_reduce:
        missing = sum(not (root / j["id"] / "result.json").is_file() for j in jobs)
        if missing:
            print(f"{missing} more {phase} results needed before reduction.")
        elif phase == "validation":
            print("Frozen validation epochs", plan.select(root, manifest)["epochs"])
        else:
            from scripts.study_report import export

            print("Verified tables", export(root, manifest))


def main(stage, description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dataset", help="Single dataset, e.g. grid or qm9. Default is the full study."
    )
    parser.add_argument(
        "--root",
        type=Path,
        help=f"Study directory. Default {plan.DEFAULT_ROOT.as_posix()}[-DATASET].",
    )
    if stage == "prepare":
        parser.add_argument("--config", type=Path, default=Path("configs/paper/study.yaml"))
        parser.add_argument("--download", action="store_true", help="Download missing raw inputs")
    else:
        parser.add_argument("--phase", default="validation", choices=plan.PHASES)
        parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
        parser.add_argument("--method", help="Optional policy or baseline, e.g. C4 or EDGE")
        parser.add_argument("--flow", choices=list(plan.FLOW_LABELS))
        parser.add_argument("--seed", type=int)
        parser.add_argument("--index", type=int, help="Single zero-based phase job index")
        parser.set_defaults(replay=False, no_reduce=False)
        if stage == "evaluate":
            parser.add_argument(
                "--replay", action="store_true", help="Rescore existing samples only"
            )
            parser.add_argument(
                "--no-reduce", action="store_true", help="Leave selection/tables to a coordinator"
            )
    args = parser.parse_args(argv)
    root = args.root or (
        plan.DEFAULT_ROOT.with_name(plan.DEFAULT_ROOT.name + "-" + args.dataset)
        if args.dataset
        else plan.DEFAULT_ROOT
    )
    if stage == "prepare":
        command = ["--root", str(root), "init", "--config", str(args.config), "--prepare"]
        if args.download:
            command.append("--download")
        if args.dataset:
            command.extend(["--dataset", args.dataset])
        study.main(command)
        print("Study directory", root)
        return
    if not (root / "manifest.json").is_file():
        parser.error(
            f"Missing {root}/manifest.json. Run prepare_dataset.py with the same dataset and root."
        )
    manifest = plan.load_plan(root)
    if manifest["spec"]["schema"] != 2:
        parser.error("These stages require a two-flow study. Use study.py for legacy manifests.")
    _execute(root, manifest, args.phase, stage, args)
