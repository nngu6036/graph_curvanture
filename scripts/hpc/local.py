#!/usr/bin/env python3
"""Portable per-phase launcher. Each worker gets its own Python interpreter."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["validation", "reporting"])
    parser.add_argument("--devices", default="cpu", help="e.g. cuda:0,cuda:1 or cpu,cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    devices = args.devices.split(",")
    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf8"))
    jobs = [j for j in manifest["jobs"] if j["phase"] == args.phase]

    def slot(i):
        for index in range(i, len(jobs), len(devices)):
            job = jobs[index]
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("worker.py")),
                str(args.root),
                "--phase",
                args.phase,
                "--index",
                str(index),
                "--device",
                devices[i],
            ]
            if args.resume:
                cmd.append("--resume")
            if args.replay:
                cmd.append("--replay")
            log = args.root / "logs" / f"{args.phase}_{index}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf8") as output:
                result = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Failed {job['id']}. See {log}")
            print("Verified", job["id"], flush=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(slot, range(len(devices))))


if __name__ == "__main__":
    main()
