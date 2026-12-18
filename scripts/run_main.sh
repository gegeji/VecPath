#!/usr/bin/env bash
# Main comparison of the paper on one prepared dataset (README, Section 5.2): VecPath and the
# literature baselines; on road networks also the CH extension (VecPath-Sched + CH + ALT,
# VF + CH + ALT).
#
#   scripts/run_main.sh <dataset_dir> <complex|road> <out_dir>
#
# Run scripts/prepare_dataset.sh first. CPU (default 0) is the core the single-threaded queries
# are pinned to (Linux). Prints recall and QPS per cell and the fastest point with
# Recall@10 >= 0.95 per method and lambda.
set -euo pipefail

DIR=${1:?usage: run_main.sh <dataset_dir> <complex|road> <out_dir>}
TYPE=${2:?usage: run_main.sh <dataset_dir> <complex|road> <out_dir>}
OUT=${3:?usage: run_main.sh <dataset_dir> <complex|road> <out_dir>}
B=${B:-./build}
CPU=${CPU:-0}
W=$DIR/prepared
EPS=0,0.02,0.05,0.10,0.15,0.25,0.40,0.50,0.60,0.80,1.0
mkdir -p "$OUT"
export OMP_NUM_THREADS=1

DIM=$(python3 -c 'import struct,sys; print(struct.unpack("<2I", open(sys.argv[1],"rb").read(8))[1])' "$DIR/vectors.fbin")
COMMON=(--graph_dir "$W/graph" --index_path "$W/index.hnsw" --scale "$DIR/scale.txt" --dim "$DIM" --cpu "$CPU")
run() {  # run <name> <program> [options...]: writes <name>.csv and <name>.counts.csv
    local name=$1 prog=$2
    shift 2
    $B/$prog "${COMMON[@]}" "$@" --out_raw "$OUT/$name.csv" --out_counts "$OUT/$name.counts.csv"
    RUNS+=("$OUT/$name.csv")
}
RUNS=()

if [[ $TYPE == complex ]]; then
    run vecpath        vecpath_search  --ef 96
    run vecpath-hub    vecpath_search  --ef 96 --hub_table "$W/hub64.u16"
    run netfirst       netfirst_search
    run netfirst-eps   netfirst_search --eps "$EPS"
    run ssrq           ssrq_search     --ef 96
elif [[ $TYPE == road ]]; then
    COMMON+=(--dedup_dir "$W/dedup")
    LM=(--landmarks "$W/lm64.f32")
    run vecpath-alt    vecpath_search  --ef 192 "${LM[@]}"
    run netfirst-eps   netfirst_search --eps "$EPS"
    run ssrq-alt       ssrq_search     --ef 192 "${LM[@]}" --alphas 0.1,0.3,0.5,0.7
    run ssrq-alt-hi    ssrq_search     --ef 192 "${LM[@]}" --alphas 0.8,0.9 --max_pops 5000000
    if [[ -e $W/ch.rkch ]]; then
        run vf-ch      vf_ch_search       --ef 192 --rkch "$W/ch.rkch"
        # CH extension: both methods paired in one process, same landmark filter, no candidate cap
        run ch-pair    vecpath_ch_search  --ef 192 --rkch "$W/ch.rkch" "${LM[@]}" --max_cands 0 \
                                          --method vf-ch-alt,vecpath-ch-alt
    fi
else
    echo "unknown type $TYPE (complex or road)" >&2
    exit 2
fi

python3 scripts/evaluate.py --truth "$W/truth.csv" "${RUNS[@]}" | tee "$OUT/summary.txt"
