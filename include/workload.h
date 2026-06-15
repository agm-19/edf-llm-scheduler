#pragma once

#include "request.h"
#include <random>
#include <vector>
#include <functional>
#include <stdexcept>

/*
 * Generates synthetic inference request workloads.
 *
 * Arrival process: Poisson arrivals with configurable mean inter-arrival
 * time per SLA class. Poisson is a standard model for request arrivals
 * in queuing theory and matches empirical measurements of web traffic
 * at moderate load.
 *
 * Token counts: uniform distribution within a per-class range.
 * INTERACTIVE requests tend to be short (tight deadline, short response).
 * BACKGROUND requests can be long (relaxed deadline, longer response OK).
 *
 * The workload generator does not run inference itself — it just creates
 * Request objects. The benchmark harness feeds them to the scheduler.
 */
class WorkloadGenerator {
public:
    struct ClassConfig {
        SLAClass    sla_class;
        double      mean_interarrival_ms; // lambda parameter for Poisson
        int         min_tokens;
        int         max_tokens;
        double      fraction;             // fraction of total request mix
    };

    WorkloadGenerator(uint64_t seed = 42)
        : rng_(seed)
        , next_id_(1)
    {
        // sensible defaults matching three realistic serving tiers
        configs_ = {
            { SLAClass::INTERACTIVE, 500.0,  32,  128, 0.50 },
            { SLAClass::BATCH,       200.0,  64,  512, 0.35 },
            { SLAClass::BACKGROUND,  100.0, 128, 1024, 0.15 }
        };
    }

    void set_configs(std::vector<ClassConfig> configs) {
        if (configs.empty())
            throw std::invalid_argument("need at least one class config");
        configs_ = std::move(configs);
    }

    void set_ms_per_token(double mpt) {
        if (mpt <= 0.0)
            throw std::invalid_argument("ms_per_token must be positive");
        ms_per_token_ = mpt;
    }

    /*
     * Generate n requests, sampling class from the configured mix,
     * inter-arrival times from Poisson, token counts from uniform.
     *
     * Note: arrival_time on returned requests is set to Clock::now()
     * at generation time. In the benchmark harness we replay them
     * with the correct spacing using std::this_thread::sleep_for.
     */
    std::vector<Request> generate(size_t n) {
        std::vector<Request> reqs;
        reqs.reserve(n);

        // build cumulative distribution over class fractions
        std::vector<double> cdf;
        double cumsum = 0.0;
        for (const auto& c : configs_) {
            cumsum += c.fraction;
            cdf.push_back(cumsum);
        }
        // normalise in case fractions don't sum to exactly 1.0
        for (auto& v : cdf) v /= cumsum;

        std::uniform_real_distribution<double> class_pick(0.0, 1.0);

        for (size_t i = 0; i < n; ++i) {
            // pick class
            double roll = class_pick(rng_);
            size_t cidx = 0;
            for (; cidx < cdf.size() - 1; ++cidx)
                if (roll <= cdf[cidx]) break;

            const auto& cfg = configs_[cidx];

            // token count
            std::uniform_int_distribution<int> tok_dist(cfg.min_tokens,
                                                        cfg.max_tokens);
            int tokens = tok_dist(rng_);

            reqs.emplace_back(next_id_++,
                              sample_prompt(cfg.sla_class, tokens),
                              cfg.sla_class,
                              tokens,
                              ms_per_token_);
        }

        return reqs;
    }

    /*
     * Returns inter-arrival delays in ms for n requests, sampled from
     * exponential distributions (Poisson process) per class.
     * The benchmark harness sleeps between submissions using these.
     */
    std::vector<double> interarrival_delays_ms(size_t n) {
        std::vector<double> delays;
        delays.reserve(n);

        // aggregate mean inter-arrival across classes weighted by fraction
        double agg_mean = 0.0;
        for (const auto& c : configs_)
            agg_mean += c.fraction * c.mean_interarrival_ms;
        // normalise
        double frac_sum = 0.0;
        for (const auto& c : configs_) frac_sum += c.fraction;
        agg_mean /= frac_sum;

        std::exponential_distribution<double> exp_dist(1.0 / agg_mean);
        for (size_t i = 0; i < n; ++i)
            delays.push_back(exp_dist(rng_));

        return delays;
    }

private:
    std::mt19937_64         rng_;
    uint64_t                next_id_;
    double                  ms_per_token_ = 50.0; // conservative default; calibrated at runtime
    std::vector<ClassConfig> configs_;

    // minimal prompt templates — real content doesn't matter for
    // scheduler benchmarking; what matters is token count
    std::string sample_prompt(SLAClass cls, int /*tokens*/) {
        switch (cls) {
            case SLAClass::INTERACTIVE:
                return "Answer briefly: what is the capital of France?";
            case SLAClass::BATCH:
                return "Summarize the following passage in three sentences: "
                       "The study of scheduling algorithms dates back to the "
                       "early days of operating systems research, where the "
                       "central challenge was to allocate CPU time fairly "
                       "among competing processes while meeting timing constraints.";
            case SLAClass::BACKGROUND:
                return "Write a detailed technical explanation of how "
                       "transformer attention mechanisms work, covering "
                       "scaled dot-product attention, multi-head attention, "
                       "positional encodings, and their computational complexity.";
        }
        return "Hello.";
    }
};
