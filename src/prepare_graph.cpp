// Converts a dataset in the released text format into the binary graph directory that the search
// programs read (README, "Datasets").
//
// Input files (plain or gzip-compressed; lines starting with '#' are comments):
//   edges    one undirected edge per line: "u v w" (0-based vertex ids, weight w >= 0) or "u v"
//            (weight 1). A comment line "# vertices: N" sets the number of vertices; otherwise it
//            is 1 + the largest vertex id in the edge and object files.
//   objects  one line per object, in object order (line i = object i = row i of vectors.fbin):
//            the vertex id first; further columns (e.g. the id in the source data) are ignored.
//   queries  one line per query: "source_object query_object".
// Output files in --out:
//   graph.off  u64[nv + 1]   CSR offsets
//   graph.adj  u32[arcs]     neighbour ids, ascending within a vertex (each edge in both directions)
//   graph.w    f64[arcs]     edge weights
//   objv.u32   u32[n]        vertex of each object
//   queries.u32 u32[2 * nq]  (source object, query object) per query
// Self-loops are dropped. An edge listed more than once (in either direction) is kept once, with
// its smallest weight. Both cases are counted and reported.
#include <zlib.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "vecpath/bench.h"

using namespace vecpath;

namespace {

// Reads a plain or gzip-compressed text file line by line (zlib reads plain files unchanged).
class LineReader {
public:
    explicit LineReader(const std::string& path) : path_(path), f_(gzopen(path.c_str(), "rb")) {
        if (!f_) throw std::runtime_error("cannot open " + path);
        gzbuffer(f_, 1 << 20);
    }
    ~LineReader() { gzclose(f_); }
    // Next line without the line break; false at the end of the file.
    bool next(std::string& line) {
        line.clear();
        char buf[4096];
        while (gzgets(f_, buf, sizeof buf)) {
            line += buf;
            if (!line.empty() && line.back() == '\n') {
                line.pop_back();
                if (!line.empty() && line.back() == '\r') line.pop_back();
                ++lineno_;
                return true;
            }
        }
        int err = 0;
        gzerror(f_, &err);
        if (err != Z_OK && err != Z_STREAM_END) throw std::runtime_error("read error in " + path_);
        if (line.empty()) return false;
        ++lineno_;
        return true;
    }
    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error(path_ + ":" + std::to_string(lineno_) + ": " + what);
    }

private:
    std::string path_;
    gzFile f_;
    u64 lineno_ = 0;
};

// Parses an unsigned 32-bit id at p; advances p.
u32 parse_id(const char*& p, const LineReader& r) {
    while (*p == ' ' || *p == '\t') ++p;
    char* end;
    errno = 0;
    const unsigned long long x = std::strtoull(p, &end, 10);
    if (end == p || errno || x >= 0xffffffffull) r.fail("expected a vertex or object id");
    p = end;
    return (u32)x;
}

bool at_end(const char* p) {
    while (*p == ' ' || *p == '\t') ++p;
    return *p == 0;
}

bool is_comment(const std::string& s) { return s.empty() || s[0] == '#'; }

}  // namespace

int main(int argc, char** argv) {
    std::string edges_path, objects_path, queries_path, out;
    po::options_description desc("prepare_graph: text dataset -> binary graph directory");
    desc.add_options()("help,h", "show help")
        ("edges", po::value(&edges_path)->required(), "edge list (u v [w] per line)")
        ("objects", po::value(&objects_path)->required(), "object list (vertex id first)")
        ("queries", po::value(&queries_path)->required(), "query list (source_object query_object)")
        ("out", po::value(&out)->required(), "output graph directory (created if missing)");
    if (!parse_args(argc, argv, desc)) return 0;

    std::string line;
    u64 nv_header = 0;
    u32 max_id = 0;
    bool any_id = false;

    // edges
    std::vector<u32> eu, ev;
    std::vector<double> ew;
    u64 self_loops = 0;
    {
        LineReader r(edges_path);
        while (r.next(line)) {
            if (is_comment(line)) {
                const auto pos = line.find("vertices:");
                if (pos != std::string::npos) nv_header = std::strtoull(line.c_str() + pos + 9, nullptr, 10);
                continue;
            }
            const char* p = line.c_str();
            const u32 u = parse_id(p, r), v = parse_id(p, r);
            double w = 1.0;
            if (!at_end(p)) {
                char* end;
                w = std::strtod(p, &end);
                if (end == p || !at_end(end)) r.fail("expected \"u v\" or \"u v w\"");
            }
            if (!(w >= 0) || !std::isfinite(w)) r.fail("edge weight must be finite and >= 0");
            max_id = std::max({max_id, u, v});
            any_id = true;
            if (u == v) {
                ++self_loops;
                continue;
            }
            eu.push_back(u);
            ev.push_back(v);
            ew.push_back(w);
        }
    }

    // objects
    std::vector<u32> objv;
    {
        LineReader r(objects_path);
        while (r.next(line)) {
            if (is_comment(line)) continue;
            const char* p = line.c_str();
            const u32 v = parse_id(p, r);
            max_id = std::max(max_id, v);
            any_id = true;
            objv.push_back(v);
        }
    }

    const u64 nv = nv_header ? nv_header : (any_id ? (u64)max_id + 1 : 0);
    if (any_id && max_id >= nv) {
        std::cerr << "vertex id " << max_id << " >= number of vertices " << nv << " (header)\n";
        return 2;
    }

    // queries
    std::vector<u32> queries;
    {
        LineReader r(queries_path);
        while (r.next(line)) {
            if (is_comment(line)) continue;
            const char* p = line.c_str();
            const u32 s = parse_id(p, r), q = parse_id(p, r);
            if (!at_end(p)) r.fail("expected \"source_object query_object\"");
            if (s >= objv.size() || q >= objv.size()) r.fail("object id out of range");
            queries.push_back(s);
            queries.push_back(q);
        }
    }

    // CSR with both directions, neighbours ascending, duplicates merged (smallest weight)
    std::vector<u64> off(nv + 1, 0);
    for (size_t i = 0; i < eu.size(); ++i) {
        ++off[eu[i] + 1];
        ++off[ev[i] + 1];
    }
    for (u64 v = 0; v < nv; ++v) off[v + 1] += off[v];
    std::vector<std::pair<u32, double>> arcs(off[nv]);
    {
        std::vector<u64> pos(off.begin(), off.end() - 1);
        for (size_t i = 0; i < eu.size(); ++i) {
            arcs[pos[eu[i]]++] = {ev[i], ew[i]};
            arcs[pos[ev[i]]++] = {eu[i], ew[i]};
        }
    }
    const u64 m_in = eu.size();
    std::vector<u32>().swap(eu);
    std::vector<u32>().swap(ev);
    std::vector<double>().swap(ew);

    std::vector<u64> off2(nv + 1, 0);
    std::vector<u32> adj;
    std::vector<double> w;
    adj.reserve(arcs.size());
    w.reserve(arcs.size());
    u64 merged = 0;
    for (u64 v = 0; v < nv; ++v) {
        auto b = arcs.begin() + off[v], e = arcs.begin() + off[v + 1];
        std::sort(b, e);  // by neighbour, then weight: the first of a run has the smallest weight
        for (auto it = b; it != e; ++it) {
            if (it != b && it->first == (it - 1)->first) {
                ++merged;
                continue;
            }
            adj.push_back(it->first);
            w.push_back(it->second);
        }
        off2[v + 1] = adj.size();
    }

    std::filesystem::create_directories(out);
    write_raw(out + "/graph.off", off2);
    write_raw(out + "/graph.adj", adj);
    write_raw(out + "/graph.w", w);
    write_raw(out + "/objv.u32", objv);
    write_raw(out + "/queries.u32", queries);
    std::cerr << "vertices " << nv << ", edges read " << m_in << " (self-loops dropped " << self_loops
              << "), stored arcs " << adj.size() << " (= 2 x " << adj.size() / 2
              << " edges; duplicate arcs merged " << merged << "), objects " << objv.size() << ", queries "
              << queries.size() / 2 << "\n";
    return 0;
}
