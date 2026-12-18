# VecPath: Efficient Hybrid Network–Vector Top-k Search

Code for the paper *When Vector Search Meets Shortest-Path: Efficient Hybrid Queries on Networks*.
Given a network `G = (V, E, w)` with vectors on objects, a source vertex `s`, a query vector `q`,
and weight `λ ∈ (0, 1)`, VecPath returns the `k` objects minimizing
`λ · δ(q, x_o) / δ0 + (1 − λ) · d_G(s, v_o) / d0` (`δ`: squared L2, `d_G`: shortest-path distance).

## 1. Repository Overview

### 1.1 VecPath

- `include/vecpath/vecpath_search.h`, driver `vecpath_search` — **VecPath** (default label `vecpath`),
  **VecPath + Hub** (`--hub_table`, label `vecpath-hub`), and **VecPath + ALT** (`--landmarks`,
  label `vecpath-alt64`). Supports ablation flags `--no_pause`, `--no_costbal`, `--no_delay`
  (labels append `-nopause`, `-nocostbal`, `-nodelay`) and per-query breakdown `--stats_out`.

### 1.2 Baselines and Internal Controls

- **Network-First / Network-First(ε)** (`include/vecpath/baselines/netfirst.h`): `netfirst_search`
  (`--eps 0` / `--eps <grid>`, labels `netfirst` / `netfirst-eps`).
- **SSRQ / SSRQ + ALT** (`include/vecpath/baselines/ssrq.h`): `ssrq_search` (with `--landmarks` on
  road networks, labels `ssrq` / `ssrq-alt64`).
- **Vector-First + CH** (`include/vecpath/baselines/vector_first_ch.h`): `vf_ch_search --rkch`
  (label `vf-rkch`; add `--landmarks` for `vf-rkch-alt`).
- **VecPath-Sched + CH + ALT & VF + CH + ALT** (`include/vecpath/ablations/vecpath_ch.h`):
  `vecpath_ch_search --method vf-ch-alt,vecpath-ch-alt --rkch` (labels `vf-rkch-alt`,
  `vecpath-rkch-alt`).
- **w/o Shared** (`include/vecpath/ablations/per_cand.h`): `per_cand_search` (per-candidate A* with
  VecPath scheduling, label `per-cand`).

### 1.3 Layout

```
.
├── CMakeLists.txt
├── README.md
├── include/
│   ├── vecpath/
│   │   ├── vecpath_search.h     # VecPath main algorithm
│   │   ├── work_profile.h       # start-up cost calibration and profile replay
│   │   ├── candidate_iterator.h # resumable HNSW layer-0 iterator and exact stream
│   │   ├── hub_table.h          # compact B-hub upper-bound table
│   │   ├── landmarks.h          # ALT landmark table
│   │   ├── ch.h  routingkit_ch.h# built-in CH and optional RoutingKit CH wrapper
│   │   ├── baselines/           # netfirst.h  ssrq.h  vector_first_ch.h
│   │   ├── ablations/           # vecpath_ch.h  per_cand.h
│   │   └── graph.h  topk.h  bench.h  utils.h  common.h  hnswlib_include.h
│   └── hnswlib/                 # vendored hnswlib v0.10.0-rc.2 (VENDORED.md)
├── src/                         # one .cpp per binary
├── tests/                       # unit_tests, search_tests, baseline_tests (CTest)
├── prep/                        # scripts to rebuild datasets from original sources
└── scripts/
    ├── prepare_dataset.sh       # build CSR graph, HNSW, bound tables, ground truth
    ├── run_main.sh              # main comparison (Exp-1, Exp-3, Appendix)
    └── evaluate.py              # compute Recall@k, QPS, and fastest qualifying point
```

## 2. Prerequisites and Datasets

### 2.1 Dependencies

- C++17 compiler (GCC ≥ 11 or Clang ≥ 14), CMake ≥ 3.14
- OpenMP (macOS: Homebrew `libomp`, auto-detected), Boost (`program_options`), zlib
- Python 3 (standard library only for `scripts/`; `numpy`, `scipy`, `pandas`, `pyarrow`, and
  `torch`/`transformers` only if rebuilding raw datasets with `prep/`)
- Optional: [RoutingKit](https://github.com/RoutingKit/RoutingKit) (road-network CH experiments)

### 2.2 Datasets

All eight processed datasets are available on Hugging Face at
[gegeji2/network-vector-hybrid-search](https://huggingface.co/datasets/gegeji2/network-vector-hybrid-search):

| Dataset | Type | Edge weight | \|V\| | \|E\| | Objects | Dim |
|---|---|---|---:|---:|---:|---:|
| Amazon-M2 | complex | −ln transition prob. | 1,407,022 | 7,507,102 | 1,400,593 | 1024 |
| Wiki-Click | complex | −ln click prob. | 3,323,836 | 17,876,394 | 1,910,117 | 1024 |
| Yambda | complex | −ln transition prob. | 3,548,983 | 263,462,389 | 2,827,840 | 128 |
| CAL+FSQ | road | length (m) | 1,890,815 | 2,315,222 | 2,391,264 | 1024 |
| East+FSQ | road | length (m) | 3,598,623 | 4,354,029 | 4,990,603 | 1024 |
| Pokec | complex | 1 | 1,632,803 | 22,301,964 | 1,632,803 | 1024 |
| ogbn-products | complex | 1 | 2,449,029 | 61,859,012 | 2,449,029 | 1024 |
| Wikidata5M | complex | 1 | 3,983,897 | 11,229,674 | 3,983,897 | 1024 |

Each dataset directory contains `edges.tsv.gz` (`u\tv\tw`), `objects.tsv.gz`, `vectors.fbin`
(`u32 n, u32 dim, float32[n*dim]`), `queries.tsv` (120 queries), and `scale.txt` (`δ0 d0`).
For Pokec, `vectors.fbin` is omitted for privacy; rebuild it from the SNAP files with
`prep/pokec.py` and `prep/embed_bge_m3.py`. Each script in `prep/` documents its original sources
and exact reconstruction steps in its header.

## 3. Build and Tests

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVECPATH_FETCH_ROUTINGKIT=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Pass `-DROUTINGKIT_DIR=<checkout>` (or place a checkout at `third_party/RoutingKit`) instead of
`-DVECPATH_FETCH_ROUTINGKIT=ON` to reuse a local RoutingKit checkout; omit both to build without
RoutingKit (`rk_ch_build` and `--rkch` disabled).

Built binaries under `build/`:
- Preparation: `prepare_graph`, `hnsw_build`, `hub_build`, `lm_build`, `rk_ch_build`, `truth_k`
- Search: `vecpath_search`, `netfirst_search`, `ssrq_search`, `vf_ch_search`, `vecpath_ch_search`,
  `per_cand_search`
- Tests: `unit_tests`, `search_tests`, `baseline_tests` (CTest, no data files needed), plus
  `iterator_vs_searchknn`

## 4. Running Experiments

Run any binary with `--help` for its full option list. On the command line, `λ` is `--alphas`
(default `0.1,0.3,0.5,0.7,0.8,0.9`) and `ε` is `--eps` (default 11-point grid in `[0, 1]`).

### 4.1 Prepare a Dataset

```bash
THREADS=64 scripts/prepare_dataset.sh data/amazon-m2 complex
THREADS=64 scripts/prepare_dataset.sh data/cal-fsq   road
```

Writes binary CSR `graph/`, HNSW `index.hnsw` (`M = 32`, `ef_construction = 200`; deduplicated with
`dedup/` on road networks), `hub64.u16` (`complex`) or `lm64.f32` + `ch.rkch` (`road`), and exact
`truth.csv` into `<dataset>/prepared/`. Existing outputs are skipped.

### 4.2 Main Comparison (Exp-1, Exp-3, Appendix)

```bash
CPU=0 scripts/run_main.sh data/amazon-m2 complex results/amazon-m2
CPU=0 scripts/run_main.sh data/cal-fsq   road    results/cal-fsq
```

Or invoke individual drivers directly (set `W=$D/prepared`, `COMMON="--graph_dir $W/graph --index_path $W/index.hnsw --scale $D/scale.txt --dim $DIM --cpu 0"`, and add `--dedup_dir $W/dedup` on road networks):

```bash
# Complex / unweighted networks (ef = 96)
./build/vecpath_search  $COMMON --ef 96 --out_raw $OUT/vecpath.csv     --out_counts $OUT/vecpath.counts.csv
./build/vecpath_search  $COMMON --ef 96 --hub_table $W/hub64.u16 --out_raw $OUT/vecpath-hub.csv --out_counts $OUT/vecpath-hub.counts.csv
./build/netfirst_search $COMMON --eps 0,0.02,0.05,0.10,0.15,0.25,0.40,0.50,0.60,0.80,1.0 --out_raw $OUT/netfirst-eps.csv
./build/ssrq_search     $COMMON --ef 96 --out_raw $OUT/ssrq.csv        --out_counts $OUT/ssrq.counts.csv

# Road networks (ef = 192; add --dedup_dir $W/dedup to COMMON)
./build/vecpath_search    $COMMON --ef 192 --landmarks $W/lm64.f32 --out_raw $OUT/vecpath-alt.csv --out_counts $OUT/vecpath-alt.counts.csv
./build/vf_ch_search      $COMMON --ef 192 --rkch $W/ch.rkch --out_raw $OUT/vf-ch.csv --out_counts $OUT/vf-ch.counts.csv
./build/vecpath_ch_search $COMMON --ef 192 --rkch $W/ch.rkch --landmarks $W/lm64.f32 --max_cands 0 \
    --method vf-ch-alt,vecpath-ch-alt --out_raw $OUT/ch-pair.csv --out_counts $OUT/ch-pair.counts.csv
```

### 4.3 Ablations (Exp-5) and Query Time Breakdown (Exp-2)

Replay the main run's calibrated cost profile (`vecpath.csv.profile` on complex networks;
`vecpath-alt.csv.profile` plus `--ef 192 --landmarks $W/lm64.f32` on road networks):

```bash
P=results/amazon-m2/vecpath.csv.profile
./build/vecpath_search  $COMMON --ef 96 --profile_in $P --no_pause   --out_raw $OUT/vecpath-nopause.csv   --out_counts $OUT/vecpath-nopause.counts.csv
./build/vecpath_search  $COMMON --ef 96 --profile_in $P --no_costbal --out_raw $OUT/vecpath-nocostbal.csv --out_counts $OUT/vecpath-nocostbal.counts.csv
./build/vecpath_search  $COMMON --ef 96 --profile_in $P --no_delay   --out_raw $OUT/vecpath-nodelay.csv   --out_counts $OUT/vecpath-nodelay.counts.csv
./build/per_cand_search $COMMON --ef 96 --profile_in $P              --out_raw $OUT/per-cand.csv          --out_counts $OUT/per-cand.counts.csv

# Road-network w/o ALT: run vecpath_search without --landmarks
./build/vecpath_search  $COMMON --ef 192 --out_raw $OUT/vecpath-noalt.csv --out_counts $OUT/vecpath-noalt.counts.csv

# Per-query time breakdown and admitted-label statistics (Exp-2; columns documented in src/vecpath_search.cpp)
./build/vecpath_search  $COMMON --ef 96 --profile_in $P --stats_out $OUT/vecpath.stats.csv --out_raw $OUT/vecpath-stats.csv
```

### 4.4 Parameter Sensitivity (Exp-6)

```bash
# k in {1, 5, 10, 20, 50, 100} (on road networks: --ef 192 --landmarks $W/lm64.f32)
for K in 1 5 10 20 50 100; do
  ./build/vecpath_search $COMMON --ef 96 --k $K --out_raw $OUT/k$K-vecpath.csv --out_counts $OUT/k$K-vecpath.counts.csv
  ./build/ssrq_search    $COMMON --ef 96 --k $K --out_raw $OUT/k$K-ssrq.csv    --out_counts $OUT/k$K-ssrq.counts.csv
  python3 scripts/evaluate.py --truth $W/truth.csv --k $K $OUT/k$K-vecpath.csv $OUT/k$K-ssrq.csv
done

# Hub budget B in {16, 32, 64, 128, 256}
for B in 16 32 64 128 256; do
  ./build/hub_build --graph_dir $W/graph --out $W/hub$B.u16 --num_hubs $B --threads 32
  ./build/vecpath_search $COMMON --ef 96 --hub_table $W/hub$B.u16 --out_raw $OUT/hub$B.csv --out_counts $OUT/hub$B.counts.csv
done
```

### 4.5 Evaluation

```bash
python3 scripts/evaluate.py --truth $W/truth.csv --k 10 --min_recall 0.95 $OUT/*.csv
```

Prints Recall@k and QPS per `(method, ε, λ)` and the fastest qualifying `ε` per `(method, λ)`
(reading `<name>.counts.csv` next to each CSV to exclude settings with capped queries).

## 5. Third-Party Code and License

- `include/hnswlib/`: unmodified [hnswlib](https://github.com/nmslib/hnswlib) v0.10.0-rc.2
  (Apache-2.0; see `include/hnswlib/VENDORED.md`).
- [RoutingKit](https://github.com/RoutingKit/RoutingKit) (optional, BSD-2-Clause).
- This repository is released under Apache-2.0 (`LICENSE`).

## 6. Citation

```bibtex
@misc{xia2026vecpath,
  title  = {When Vector Search Meets Shortest-Path: Efficient Hybrid Queries on Networks},
  author = {Wenxuan Xia and Mingyu Yang and Wentao Li and Wei Wang},
  year   = {2026},
  url    = {https://github.com/gegeji/VecPath}
}
```
