#pragma once

#include "request.h"
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <stdexcept>

/*
 * Collects per-request outcomes and computes aggregate statistics
 * after a benchmark run completes.
 *
 * All latency values are in milliseconds.
 */
class MetricsCollector {
public:
    void record(const Request* req) {
        if (!req || !req->completed) return;
        records_.push_back(req);
    }

    struct Stats {
        size_t   total_requests    = 0;
        size_t   deadline_misses   = 0;
        double   miss_rate_pct     = 0.0;

        double   mean_latency_ms   = 0.0;
        double   p50_latency_ms    = 0.0;
        double   p95_latency_ms    = 0.0;
        double   p99_latency_ms    = 0.0;
        double   max_latency_ms    = 0.0;

        // per SLA class breakdown
        struct ClassStats {
            size_t total         = 0;
            size_t misses        = 0;
            double miss_rate_pct = 0.0;
            double mean_ms       = 0.0;
            double p99_ms        = 0.0;
        } by_class[3]; // indexed by SLAClass uint8_t
    };

    Stats compute() const {
        if (records_.empty())
            throw std::runtime_error("no records to compute stats from");

        Stats s;
        s.total_requests = records_.size();

        std::vector<double> latencies;
        latencies.reserve(records_.size());

        std::vector<double> class_latencies[3];

        for (const auto* r : records_) {
            double lat = static_cast<double>(r->latency_ms());
            latencies.push_back(lat);

            uint8_t idx = static_cast<uint8_t>(r->sla_class);
            class_latencies[idx].push_back(lat);

            s.by_class[idx].total++;
            if (!r->deadline_met) {
                ++s.deadline_misses;
                ++s.by_class[idx].misses;
            }
        }

        std::sort(latencies.begin(), latencies.end());

        s.miss_rate_pct   = 100.0 * s.deadline_misses / s.total_requests;
        s.mean_latency_ms = mean(latencies);
        s.p50_latency_ms  = percentile(latencies, 50.0);
        s.p95_latency_ms  = percentile(latencies, 95.0);
        s.p99_latency_ms  = percentile(latencies, 99.0);
        s.max_latency_ms  = latencies.back();

        for (int i = 0; i < 3; ++i) {
            auto& cs = s.by_class[i];
            if (cs.total == 0) continue;
            cs.miss_rate_pct = 100.0 * cs.misses / cs.total;
            std::sort(class_latencies[i].begin(), class_latencies[i].end());
            cs.mean_ms = mean(class_latencies[i]);
            cs.p99_ms  = percentile(class_latencies[i], 99.0);
        }

        return s;
    }

    std::string format(const Stats& s, const std::string& policy_label) const {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(1);

        ss << "\n=== " << policy_label << " ===\n";
        ss << "Total requests : " << s.total_requests  << "\n";
        ss << "Deadline misses: " << s.deadline_misses
           << " (" << s.miss_rate_pct << "%)\n";
        ss << "Mean latency   : " << s.mean_latency_ms << " ms\n";
        ss << "P50            : " << s.p50_latency_ms  << " ms\n";
        ss << "P95            : " << s.p95_latency_ms  << " ms\n";
        ss << "P99            : " << s.p99_latency_ms  << " ms\n";
        ss << "Max            : " << s.max_latency_ms  << " ms\n";
        ss << "\nPer-class breakdown:\n";

        const char* names[] = { "INTERACTIVE", "BATCH", "BACKGROUND" };
        for (int i = 0; i < 3; ++i) {
            const auto& cs = s.by_class[i];
            if (cs.total == 0) continue;
            ss << "  " << names[i] << ": "
               << cs.total << " reqs, "
               << cs.misses << " misses ("
               << cs.miss_rate_pct << "%), "
               << "mean=" << cs.mean_ms << "ms, "
               << "p99=" << cs.p99_ms  << "ms\n";
        }

        return ss.str();
    }

    void clear() { records_.clear(); }

private:
    std::vector<const Request*> records_;

    static double mean(const std::vector<double>& v) {
        if (v.empty()) return 0.0;
        return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    }

    // linear interpolation percentile
    static double percentile(const std::vector<double>& sorted, double pct) {
        if (sorted.empty()) return 0.0;
        if (sorted.size() == 1) return sorted[0];
        double idx = (pct / 100.0) * (sorted.size() - 1);
        size_t lo  = static_cast<size_t>(std::floor(idx));
        size_t hi  = lo + 1;
        if (hi >= sorted.size()) return sorted.back();
        double frac = idx - lo;
        return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    }
};
