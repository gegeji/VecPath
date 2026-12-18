#!/usr/bin/env bash
# Prepares one downloaded dataset for the search programs (README, Section 4.3).
#
#   scripts/prepare_dataset.sh <dataset_dir> <complex|road>
#
# <dataset_dir> holds the released files: edges.tsv.gz, objects.tsv.gz, vectors.fbin,
# queries.tsv, scale.txt. Everything generated goes to <dataset_dir>/prepared/:
#   graph/          binary graph directory (prepare_graph)
#   index.hnsw      HNSW index, M = 32, ef_construction = 200 (hnsw_build); on road networks over
#                   the distinct vectors, with the map in dedup/
#   hub64.u16       hub table, B = 64 (complex: weighted complex networks and unweighted networks)
#   lm64.f32        64 ALT landmarks (road)
#   ch.rkch         RoutingKit contraction hierarchy (road; needs a build with RoutingKit)
#   truth.csv       exact top-k for k in {1, 5, 10, 20, 50, 100}
# Steps whose output exists are skipped. THREADS (default 64) sets the build threads.
set -euo pipefail

DIR=${1:?usage: prepare_dataset.sh <dataset_dir> <complex|road>}
TYPE=${2:?usage: prepare_dataset.sh <dataset_dir> <complex|road>}
case $TYPE in
complex|road) ;;
*)
    echo "unknown type $TYPE (complex or road)" >&2
    exit 2 ;;
esac
B=${B:-./build}
THREADS=${THREADS:-64}
W=$DIR/prepared
mkdir -p "$W/graph"

objects=$DIR/objects.tsv.gz; [[ -e $objects ]] || objects=$DIR/objects.tsv
edges=$DIR/edges.tsv.gz; [[ -e $edges ]] || edges=$DIR/edges.tsv
DIM=$(python3 -c 'import struct,sys; print(struct.unpack("<2I", open(sys.argv[1],"rb").read(8))[1])' "$DIR/vectors.fbin")

[[ -e $W/graph/graph.off ]] || $B/prepare_graph --edges "$edges" --objects "$objects" \
    --queries "$DIR/queries.tsv" --out "$W/graph"

DEDUP=()
if [[ $TYPE == road ]]; then
    mkdir -p "$W/dedup"
    DEDUP=(--dedup_dir "$W/dedup")
fi
[[ -e $W/index.hnsw ]] || $B/hnsw_build --vectors "$DIR/vectors.fbin" --out "$W/index.hnsw" \
    ${DEDUP[@]+"${DEDUP[@]}"} --M 32 --ef_construction 200 --threads "$THREADS"

case $TYPE in
complex)
    [[ -e $W/hub64.u16 ]] || $B/hub_build --graph_dir "$W/graph" --out "$W/hub64.u16" --num_hubs 64 \
        --threads "$THREADS" --info "$W/hub64.info" ;;
road)
    [[ -e $W/lm64.f32 ]] || $B/lm_build --graph_dir "$W/graph" --out "$W/lm64.f32" --num_landmarks 64
    if [[ -x $B/rk_ch_build ]]; then
        [[ -e $W/ch.rkch ]] || $B/rk_ch_build --graph_dir "$W/graph" --out "$W/ch.rkch"
    else
        echo "rk_ch_build not built (no RoutingKit): skipping ch.rkch" >&2
    fi ;;
esac

[[ -e $W/truth.csv ]] || $B/truth_k --graph_dir "$W/graph" --index_path "$W/index.hnsw" \
    --scale "$DIR/scale.txt" --dim "$DIM" ${DEDUP[@]+"${DEDUP[@]}"} --ks 1,5,10,20,50,100 \
    --threads "$THREADS" --out "$W/truth.csv"
echo "prepared $DIR ($TYPE, dim $DIM) in $W"
