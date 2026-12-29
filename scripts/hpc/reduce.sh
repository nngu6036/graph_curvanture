#!/usr/bin/env bash
set -euo pipefail
case "$2" in
    select|report) python scripts/study.py --root "$1" "$2" ;;
    *) exit 2 ;;
esac
