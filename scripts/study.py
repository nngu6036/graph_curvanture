#!/usr/bin/env python3
"""Publication study CLI. All paths in the manifest are relative to the repository."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import study_plan as plan
from scripts.study_worker import configuration, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plan.DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "init"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=Path("configs/paper/study.yaml"))
        p.add_argument("--dataset", help="Limit the manifest to a single dataset")
        if name == "init":
            p.add_argument(
                "--prepare", action="store_true", help="prepare missing default archives"
            )
            p.add_argument("--download", action="store_true")
    worker = sub.add_parser("worker")
    worker.add_argument("--phase", choices=plan.PHASES, required=True)
    worker.add_argument("--index", type=int, required=True)
    worker.add_argument("--device", default="auto")
    worker.add_argument("--stage", choices=["all", "sources", "train", "evaluate"], default="all")
    worker.add_argument("--resume", action="store_true")
    worker.add_argument(
        "--replay", action="store_true", help="verify scores without fitting or sampling"
    )
    sub.add_parser("select")
    status = sub.add_parser("status")
    status.add_argument("--missing", action="store_true")
    report = sub.add_parser("report")
    report.add_argument("--partial", action="store_true", help="flag incomplete comparisons")
    probe = sub.add_parser("profile")
    probe.add_argument("--dataset", required=True)
    probe.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    root = args.root
    if args.command in ("plan", "init"):
        spec = plan.experiment(args.config, args.dataset)
        jobs = plan.jobs_for(spec)
        if args.command == "init":
            if args.prepare:
                from af4_flow.benchmarks import prepare_benchmark
                from af4_flow.categorical_data import prepare_dataset

                for name in spec["datasets"]:
                    if not (Path(spec["benchmarks"]) / f"{name}.npz").is_file():
                        prepare_benchmark(name, spec["benchmarks"], download=args.download)
                if spec.get("qm9") and not Path(spec["molecular"]["dataset"]["path"]).is_file():
                    prepare_dataset(spec["molecular"], download=args.download)
            manifest = plan.build(args.config, args.dataset)
            plan.atomic_json(root / "manifest.json", manifest, immutable=True)
            print("Frozen study", manifest["fingerprint"])
        for phase in plan.PHASES:
            print(phase, sum(j["phase"] == phase for j in jobs))
        print("total", len(jobs))
        return
    manifest = plan.load_plan(root)
    if args.command == "status":
        for phase in plan.PHASES:
            jobs = plan.phase_jobs(manifest, phase)
            missing = [
                (i, j["id"])
                for i, j in enumerate(jobs)
                if not (root / j["id"] / "result.json").exists()
            ]
            print(phase, len(jobs) - len(missing), "of", len(jobs), "receipts present")
            if args.missing:
                for i, key in missing:
                    print(i, key)
    elif args.command == "worker":
        jobs = plan.phase_jobs(manifest, args.phase)
        if not 0 <= args.index < len(jobs):
            parser.error("Invalid phase index")
        job = jobs[args.index]
        result = run(
            root,
            manifest,
            job,
            device=args.device,
            resume=args.resume,
            replay=args.replay,
            stage=args.stage,
        )
        print(job["id"], result["fingerprint"])
    elif args.command == "select":
        print(json.dumps(plan.select(root, manifest)["epochs"], indent=2))
    elif args.command == "report":
        from scripts.study_report import export

        print(export(root, manifest, partial=args.partial))
    elif args.command == "profile":
        from af4_flow.profiling import profile_costs

        jobs = [
            j
            for j in plan.phase_jobs(manifest, "validation")
            if j["dataset"] == args.dataset and j["method"] == "C4"
        ]
        if not jobs:
            parser.error("Select an unlabelled study dataset")
        cfg = configuration(manifest, jobs[0], root, [1], args.device)
        cfg["profiling"] = dict(
            sizes=[],
            repeats=3,
            variants=["C4"],
            flows=(["discrete", "continuous"] if manifest["spec"]["schema"] == 2 else ["discrete"]),
            archive=cfg["dataset"]["path"],
            steps=cfg["generation"]["steps"],
        )
        print(profile_costs(cfg, root / "profiles" / args.dataset))


if __name__ == "__main__":
    main()
