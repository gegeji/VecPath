// I/O and small command-line helpers.
#pragma once

#ifdef __linux__
#include <sched.h>
#endif

#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "vecpath/common.h"

namespace vecpath {

// Reads a whole binary file as an array of T (no header).
template <class T>
std::vector<T> read_raw(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    const size_t bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<T> v(bytes / sizeof(T));
    if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size()) {
        std::fclose(f);
        throw std::runtime_error("short read " + path);
    }
    std::fclose(f);
    return v;
}

template <class T>
void write_raw(const std::string& path, const std::vector<T>& v) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(v.data(), sizeof(T), v.size(), f) != v.size()) {
        if (f) std::fclose(f);
        throw std::runtime_error("cannot write " + path);
    }
    std::fclose(f);
}

// "0,0.05,.1" -> {0, 0.05, 0.1}; empty items are skipped.
inline std::vector<double> parse_double_list(const std::string& s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ','))
        if (!t.empty()) v.push_back(std::stod(t));
    return v;
}

// Pins the calling thread to one CPU and limits OpenMP to one thread (timing runs are single
// threaded). cpu < 0: no pinning, only the OpenMP limit. Pinning needs Linux (sched_setaffinity);
// on other systems a request to pin is reported once and ignored, so that the drivers still run
// there (development builds; the timing runs of the paper use Linux).
inline void pin_single_thread(int cpu) {
#ifdef __linux__
    if (cpu >= 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask))
            throw std::runtime_error("sched_setaffinity failed for cpu " + std::to_string(cpu));
    }
#else
    static bool warned = false;
    if (cpu >= 0 && !warned) {
        std::fprintf(stderr, "--cpu %d ignored: CPU pinning is only supported on Linux\n", cpu);
        warned = true;
    }
#endif
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
}

}  // namespace vecpath
