#!/usr/bin/env bash
# Defaults to preview. Pass --submit explicitly to send jobs to Slurm.
set -euo pipefail
root=${1:-outputs/study-target}
mode=${2:---preview}
limit=${MAX_PARALLEL:-4}
[[ "$mode" == --submit || "$mode" == --preview ]] || exit 2
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || exit 2
counts=$(python - "$root" <<'PY'
import json,sys
from pathlib import Path
jobs = json.loads((Path(sys.argv[1]) / "manifest.json").read_text())["jobs"]
print(*(sum(j["phase"] == p for j in jobs) for p in ("validation", "reporting")))
PY
)
read -r nv nr <<< "$counts"
(( nv > 0 && nr > 0 ))
common=(--parsable --chdir="$PWD" --output="$root/logs/%x-%A-%a.log")
if [[ -n "${ACCOUNT:-}" ]]; then common+=(--account="$ACCOUNT"); fi
gpu=(--gres="${GPU_RESOURCE:-gpu:1}" --cpus-per-task="${CPUS:-4}"
     --mem="${JOB_MEM:-32G}" --time="${JOB_TIME:-24:00:00}")
cpu=(--cpus-per-task="${CPUS:-4}" --mem="${REDUCE_MEM:-32G}" --time="${REDUCE_TIME:-08:00:00}")
if [[ -n "${GPU_PARTITION:-}" ]]; then gpu+=(--partition="$GPU_PARTITION"); fi
if [[ -n "${CPU_PARTITION:-}" ]]; then cpu+=(--partition="$CPU_PARTITION"); fi
if [[ "$mode" == --submit ]]; then mkdir -p "$root/logs"; fi
submit() {
    local id
    if [[ "$mode" == --submit ]]; then
        id=$(sbatch "${common[@]}" "$@") || return 1
        echo "Submitted $id" >&2
        echo "${id%%;*}"
    else
        printf '%q ' sbatch "${common[@]}" "$@" >&2
        echo >&2
        echo "<${1#-J}-id>"
    fi
}
v=$(submit -Jaf4-validation "${gpu[@]}" --array="0-$((nv-1))%$limit" scripts/hpc/array.sh "$root" validation)
s=$(submit -Jaf4-select "${cpu[@]}" --dependency="afterok:$v" scripts/hpc/reduce.sh "$root" select)
r=$(submit -Jaf4-reporting "${gpu[@]}" --array="0-$((nr-1))%$limit" --dependency="afterok:$s" scripts/hpc/array.sh "$root" reporting)
submit -Jaf4-report "${cpu[@]}" --dependency="afterok:$r" scripts/hpc/reduce.sh "$root" report >/dev/null
