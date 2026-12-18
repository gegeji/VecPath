// Builds the ALT landmark table (farthest-point selection, single thread) and writes it as
// float[nv * R]. Optionally writes a short info file (size, build time, landmark vertices).
#include <fstream>
#include <iomanip>
#include <iostream>

#include "vecpath/bench.h"
#include "vecpath/landmarks.h"

using namespace vecpath;

int main(int argc, char** argv) {
    std::string graph_dir, out, info;
    u32 count = 64;
    int cpu = -1;
    po::options_description desc("lm_build: ALT landmarks for a graph");
    desc.add_options()("help,h", "show help")
        ("graph_dir", po::value(&graph_dir)->required(), "graph directory")
        ("out", po::value(&out)->required(), "landmark table to write")
        ("num_landmarks", po::value(&count)->default_value(64), "number of landmarks R")
        ("info", po::value(&info)->default_value(""), "info file to write (empty: none)")
        ("cpu", po::value(&cpu)->default_value(-1), "pin to this CPU (-1: no pinning)");
    if (!parse_args(argc, argv, desc)) return 0;

    Graph G = Graph::load(graph_dir);
    pin_single_thread(cpu);
    Landmarks L = Landmarks::build(G, count);
    write_raw(out, L.table);
    std::cerr << "landmarks " << L.bytes() << " bytes " << L.build_seconds << " s\n";
    if (!info.empty()) {
        std::ofstream f(info);
        f << std::setprecision(10) << "bytes " << L.bytes() << "\nbuild_s " << L.build_seconds
          << "\nthreads 1\ncpu " << cpu
          << "\nselection farthest-point (first landmark = farthest from vertex 0, then farthest by"
             " min distance to chosen)\nlandmarks";
        for (u32 j = 0; j < count; ++j) {
            u32 lv = ~0u;
            for (u64 u = 0; u < G.nv; ++u)
                if (L.table[u * count + j] == 0.0f) {
                    lv = (u32)u;
                    break;
                }
            f << ' ' << lv;
        }
        u64 fin = 0, objfin = 0;
        for (u64 u = 0; u < G.nv; ++u) fin += L.table[u * count] < kInfF;
        for (u64 o = 0; o < G.n; ++o) objfin += L.table[(u64)G.objv[o] * count] < kInfF;
        f << "\nvertices " << G.nv << " reachable_from_landmark0 " << fin << "\nobjects " << G.n
          << " objects_reachable " << objfin << "\n";
    }
    return 0;
}
