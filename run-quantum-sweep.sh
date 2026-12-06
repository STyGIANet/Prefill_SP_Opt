#!/bin/bash
# SPSRPT quantum sweep over PG19 and Chutes. The first quantum runs every scheduler with recalibration;
# later quanta reuse its workloads (hence its datasets), profiles and Tetris results
# and rerun only SPSRPT.
# Stored under python/sglang/srt/dynamic_sp/work/quantum-sweep-<time>/:
#   q<quantum>/   full experiment directory per quantum (results.json, summary.csv, ttft.csv, logs)
#   sweep.log     everything this script prints
#   summary.csv   all quanta in one table with a spsrpt_quantum column, rebuilt after every run
cd "$(dirname -- "${BASH_SOURCE[0]}")"

quanta=(1 2 3 4 5)
sweep="python/sglang/srt/dynamic_sp/work/quantum-sweep-$(date +%Y%m%d-%H%M%S)"
base="$sweep/q${quanta[0]}"
mkdir -p "$sweep"
exec > >(tee -a "$sweep/sweep.log") 2>&1

# Shared machine: stop before a run if anyone else holds a GPU.
gpus_free() {
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] \
        || { echo "GPUs are in use; stopping the sweep" >&2; nvidia-smi --query-compute-apps=pid,used_memory --format=csv >&2; exit 1; }
}

# Base quantum keeps every scheduler; later quanta add only their SPSRPT rows
# (their Tetris rows are copies of the base run).
combine() {
    python3 - "$sweep" "${quanta[0]}" <<'EOF'
import csv, sys
from pathlib import Path
sweep, first = Path(sys.argv[1]), sys.argv[2]
rows, fields = [], None
for d in sorted(sweep.glob("q*"), key=lambda p: float(p.name[1:])):
    path = d / "summary.csv"
    if not path.is_file():
        continue
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = fields or ["spsrpt_quantum", *reader.fieldnames]
        for row in reader:
            if d.name[1:] == first or row["scheduler"] == "spsrpt":
                rows.append({"spsrpt_quantum": d.name[1:], **row})
if fields:
    with (sweep / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[sweep] combined {len(rows)} rows -> {sweep / 'summary.csv'}")
EOF
}

gpus_free
echo "[sweep] quantum=${quanta[0]} all schedulers start=$(date '+%F %T')"
# --eligible-max-tokens 490000 # This is a bit annoying. Can we get rid of this? Kv cache reservation and vram capacity is the issue.
./run_prefill_experiments.sh --suite full --datasets pg19 chutes --schedulers laps tetris spsrpt --offered-load 25000 --spsrpt-quantum "${quanta[0]}" --short-threshold 8192 --eligible-max-tokens 490000 --recalibrate --output-dir "$base" "$@" || exit 1
combine

for q in "${quanta[@]:1}"; do
    gpus_free
    echo "[sweep] quantum=$q SPSRPT only start=$(date '+%F %T')"
    ./run_prefill_experiments.sh --reuse-tetris-from "$base" --schedulers tetris spsrpt --spsrpt-quantum "$q" --output-dir "$sweep/q$q" "$@" \
        || echo "[sweep] quantum=$q failed; continuing" >&2
    combine
done
echo "[sweep] done $(date '+%F %T'): $sweep"
