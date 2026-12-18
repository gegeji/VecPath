// Builds RoutingKit's contraction hierarchy of a road graph (routingkit_ch.h) and writes it as a
// .rkch file for vf_ch_search / vecpath_ch_search --rkch. The graph is read as stored on disk
// (graph.off / graph.adj / graph.w); weights must be multiples of 0.1 (they are stored as
// integers of 0.1). The hierarchy is checked with RoutingKit's consistency check and against
// Dijkstra on --verify random vertex pairs (exit code 7 on a mismatch, nothing written).
// Build time = RoutingKit's ordering and contraction (graph loading and file writing excluded),
// single threaded.
#include <sys/stat.h>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

#include "vecpath/bench.h"
#include "vecpath/ch.h"
#include "vecpath/routingkit_ch.h"

using namespace vecpath;

int main(int argc, char** argv) {
    std::string graph_dir, out, info;
    int verify = 100, cpu = -1;
    unsigned seed = 11;
    bool quiet = false;
    po::options_description desc("rk_ch_build: RoutingKit contraction hierarchy of a road graph");
    desc.add_options()("help,h", "show help")
        ("graph_dir", po::value(&graph_dir)->required(), "graph directory")
        ("out", po::value(&out)->required(), "hierarchy file to write (.rkch)")
        ("info", po::value(&info)->default_value(""), "info file to write (empty: none)")
        ("verify", po::value(&verify)->default_value(100), "random pairs checked against Dijkstra")
        ("seed", po::value(&seed)->default_value(11), "seed of the checked pairs")
        ("cpu", po::value(&cpu)->default_value(-1), "pin to this CPU (-1: no pinning)")
        ("quiet", po::bool_switch(&quiet), "no RoutingKit progress messages");
    if (!parse_args(argc, argv, desc)) return 0;

    const CsrGraph C = CsrGraph::load(graph_dir);
    pin_single_thread(cpu);
    const double t0 = now_seconds();
    RoutingKit::ContractionHierarchy rk = routingkit_build(C, [&](const std::string& m) {
        if (!quiet) std::cerr << "[RoutingKit] " << m << "\n";
    });
    const double build_s = now_seconds() - t0;
    RoutingKit::check_contraction_hierarchy_for_errors(rk);
    const size_t up_fwd = rk.forward.head.size(), up_bwd = rk.backward.head.size();

    RoutingKitCh ch(std::move(rk));
    const Graph G = Graph::load(graph_dir);
    std::mt19937 rng(seed);
    std::vector<double> dist(G.nv);
    int ok = 0;
    for (int i = 0; i < verify; ++i) {
        const u32 a = rng() % G.nv, b = rng() % G.nv;
        const double ref = dijkstra_distance(G, a, b, dist);
        ch.prepare_source(a);
        if (same_distance(ch.query_from_prepared(b, kInf), ref)) ++ok;
    }
    std::cerr << "RoutingKit CH vs Dijkstra " << ok << "/" << verify << "\n";
    if (ok != verify) return 7;
    ch.hierarchy().save_file(out);
    struct stat st;
    const long long bytes = stat(out.c_str(), &st) == 0 ? (long long)st.st_size : -1;
    std::cerr << "rkch " << out << " nodes " << G.nv << " upward arcs " << up_fwd << " + " << up_bwd << " bytes "
              << bytes << " build_s " << build_s << "\n";
    if (!info.empty()) {
        std::ofstream f(info);
        f << std::setprecision(10) << "nodes " << G.nv << "\ninput_arcs " << C.adj.size() << "\nupward_arcs_forward "
          << up_fwd << "\nupward_arcs_backward " << up_bwd << "\nfile_bytes " << bytes << "\nbuild_s " << build_s
          << "\nthreads 1\ncpu " << cpu << "\nweight_unit " << 1.0 / kRoutingKitWeightScale
          << "\nverified_pairs " << ok << "/" << verify << " seed " << seed << "\n";
    }
    return 0;
}
