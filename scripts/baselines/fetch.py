#!/usr/bin/env python3
"""Fetch the two pinned research implementations, without installing or executing them."""
from pathlib import Path
import subprocess

import yaml

URLS = {
    "EDGE": "https://github.com/tufts-ml/graph-generation-EDGE.git",
    "DiGress": "https://github.com/cvignac/DiGress.git",
}


def main():
    settings = yaml.safe_load(Path("configs/paper/study.yaml").read_text(encoding="utf8"))
    for method, url in URLS.items():
        cfg = settings["baselines"][method]
        repo = Path(cfg["repo"])
        revision = cfg["revision"]
        if not repo.exists():
            repo.mkdir(parents=True)
            subprocess.run(["git", "init", str(repo)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "fetch", "--depth=1", url, revision], check=True
            )
            subprocess.run(["git", "-C", str(repo), "checkout", "--detach", revision], check=True)
        observed = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if observed != revision:
            raise ValueError(f"Existing checkout at {repo} differs, leaving it intact")
        print(method, observed)


if __name__ == "__main__":
    main()
