// Builds the compact hub table of a graph (hub_table.h): the B highest-degree vertices as hubs
// (--num_hubs B, default 64), one full Dijkstra per hub (OpenMP over hubs), distances rounded up
// to uint16 codes (2B bytes per vertex). Writes the table and
// an info file (exact sizes, build time, threads, hubs, quantisation check).
// Build time = hub selection + Dijkstras + quantisation (graph loading and file writing excluded).
// The table is written only if no entry under-estimates its distance (exit code 3 otherwise).
#include <fstream>
#include <iomanip>
#include <iostream>

#include "vecpath/bench.h"
#include "vecpath/hub_table.h"

using namespace vecpath;

int main(int argc, char** argv) {
    std::string graph_dir, out, info;
    int threads = 32;
    u32 num_hubs = HubTable::kDefaultHubs;
    po::options_description desc("hub_build: hub distance table of a graph");
    desc.add_options()("help,h", "show help")
        ("graph_dir", po::value(&graph_dir)->required(), "graph directory")
        ("out", po::value(&out)->required(), "hub table to write")
        ("num_hubs", po::value(&num_hubs)->default_value(HubTable::kDefaultHubs), "hub budget B")
        ("threads", po::value(&threads)->default_value(32), "OpenMP threads")
        ("info", po::value(&info)->default_value(""), "info file to write (empty: none)");
    if (!parse_args(argc, argv, desc)) return 0;

    Graph G = Graph::load(graph_dir);
    if (num_hubs == 0) {
        std::cerr << "--num_hubs must be at least 1\n";
        return 2;
    }
    HubTable H = HubTable::build(G, threads, num_hubs);
    if (H.violations == 0) H.save(out);
    std::cerr << "hub table " << H.B << " hubs, " << H.file_bytes() << " bytes, " << H.build_seconds
              << " s, violations " << H.violations << "\n";
    if (!info.empty()) {
        std::ofstream f(info);
        u64 fin = 0;
        for (u64 v = 0; v < G.nv; ++v) fin += H.code[v * H.B] != HubTable::kUnreachable;
        f << std::setprecision(10) << "hubs " << H.B << "\nvertices " << G.nv << "\ntable_bytes "
          << H.table_bytes() << "\nfile_bytes " << H.file_bytes() << "\nbuild_s " << H.build_seconds
          << "\nthreads " << threads << "\nselection top degree (ties: smaller id)"
          << "\nquantisation uint16 ceil, step_h = M_h / 65534 rounded up, 65535 = unreachable"
          << "\nviolations " << H.violations << "\nmax_abs_slack " << H.max_abs_slack
          << "\nreachable_from_hub0 " << fin << "\nhub_vertex_degree_step";
        for (u32 j = 0; j < H.B; ++j)
            f << ' ' << H.hubs[j] << ':' << (G.off[H.hubs[j] + 1] - G.off[H.hubs[j]]) << ':' << H.step[j];
        f << "\n";
    }
    return H.violations == 0 ? 0 : 3;
}
