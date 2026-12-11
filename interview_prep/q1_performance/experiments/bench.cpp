#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Buffer = std::vector<float>;
using Clock = std::chrono::steady_clock;
// Separate stages model a materialized tensor crossing an operator boundary.
__attribute__((noinline)) void add(const Buffer& x, const Buffer& grid, Buffer& tmp) {
    for (size_t i = 0; i < x.size(); ++i) tmp[i] = x[i] + grid[i];
}
__attribute__((noinline)) void scale(const Buffer& tmp, Buffer& out) {
    for (size_t i = 0; i < tmp.size(); ++i) out[i] = tmp[i] * 8.0f;
}
__attribute__((noinline)) void center(const Buffer& x, const Buffer& grid, Buffer& out) {
    for (size_t i = 0; i < x.size(); ++i) out[i] = (x[i] + grid[i]) * 8.0f;
}
// Both traversals visit every cell and produce the same output in row-major storage.
__attribute__((noinline)) void column_first(const Buffer& x, Buffer& out, size_t side) {
    for (size_t c = 0; c < side; ++c)
        for (size_t r = 0; r < side; ++r) {
            size_t i = r * side + c;
            out[i] = x[i] * 8.0f;
        }
}
double quantile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(std::ceil(p * v.size())) - 1];
}
int main() {
    std::ofstream raw("timings.csv");
    raw << "experiment,side,iteration,variant,us\n" << std::setprecision(12);
    std::cout << "experiment,side,variant,p50_us,p95_us,Melements_per_s,p50_reduction_pct,max_abs_pair\n";
    for (size_t side : {64, 256, 1024}) {
        size_t n = side * side;
        Buffer x(n), grid(n), temp(n), out(n), ref(n);
        for (size_t i = 0; i < n; ++i) {
            x[i] = std::sin(double(i) * 0.013);
            grid[i] = i % side;
        }
        for (std::string experiment : {"fusion", "layout"}) {
            bool fusion = experiment == "fusion";
            auto run = [&](int variant) {
                if (fusion && variant == 0) { add(x, grid, temp); scale(temp, out); }
                else if (fusion) center(x, grid, out);
                else if (variant == 0) column_first(x, out, side);
                else scale(x, out);
            };
            run(0);
            ref = out;
            run(1);
            double error = 0;
            for (size_t i = 0; i < n; ++i) {
                float expected = (fusion ? x[i] + grid[i] : x[i]) * 8.0f;
                if (ref[i] != expected || out[i] != expected) throw std::runtime_error("mismatch");
                error = std::max(error, std::abs(double(ref[i]) - out[i]));
            }
            std::vector<double> times[2];
            for (int trial = -8; trial < 61; ++trial) {
                for (int order = 0; order < 2; ++order) {
                    int v = ((trial + 8) % 2) ^ order;
                    auto start = Clock::now();
                    run(v);
                    asm volatile("" : : "r"(out.data()) : "memory");
                    double us = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
                    if (trial >= 0) times[v].push_back(us);
                }
            }
            double baseline = quantile(times[0], 0.5);
            for (int v : {0,1}) {
                const char* label = fusion ? (v ? "fused" : "staged") : (v ? "contiguous" : "strided");
                double total = 0;
                for (size_t i=0; i<times[v].size(); ++i) {
                    total += times[v][i];
                    raw << experiment << ',' << side << ',' << i << ',' << label << ',' << times[v][i] << '\n';
                }
                double median = quantile(times[v], 0.5);
                std::cout << experiment << ',' << side << ',' << label << ',' << median << ','
                          << quantile(times[v], 0.95) << ',' << n * times[v].size()/total << ','
                          << 100*(baseline-median)/baseline << ',' << error << '\n';
            }
        }
    }
    return !raw.good();
}
