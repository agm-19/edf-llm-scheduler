#include "scheduler.h"
#include "workload.h"
#include "metrics.h"
#include "utilization_analysis.h"
#include "inference_backend.h"

#include <iostream>
#include <fstream>
#include <thread>
#include <vector>
#include <string>
#include <memory>
#include <chrono>
#include <sstream>
#include <iomanip>
#include <cstdlib>

static constexpr size_t  N_REQUESTS     = 100;
static constexpr double  TARGET_LOAD    = 0.70; // 70% utilization
static constexpr int     MAX_TOKENS_CAP = 256;  // cap for benchmark speed

/*
 * Runs the full benchmark for one scheduling policy.
 *
 * Architecture:
 *   - Producer thread submits requests according to Poisson inter-arrival
 *     times drawn from the workload generator.
 *   - Consumer (main thread) pulls from the scheduler and runs inference.
 *   - Metrics are collected after the consumer drains the queue.
 *
 * We run the same workload (same RNG seed) for all three policies so
 * results are directly comparable.
 */
MetricsCollector::Stats run_policy(
    SchedulePolicy          policy,
    InferenceBackend&       backend,
    WorkloadGenerator&      gen,
    std::vector<Request>&   requests,
    std::vector<double>&    delays_ms,
    bool                    verbose)
{
    std::cout << "\n--- Running policy: " << policy_name(policy) << " ---\n";

    // reset request state from any previous policy run
    for (auto& r : requests) {
        r.arrival_time      = Clock::now(); // will be overwritten below
        r.deadline_met      = false;
        r.completed         = false;
        r.start_time        = {};
        r.finish_time       = {};
        // recompute absolute deadline based on new arrival time
        r.absolute_deadline = r.arrival_time + Ms(deadline_ms_for(r.sla_class));
    }

    Scheduler        sched(policy);
    MetricsCollector metrics;

    // producer thread: submits requests with Poisson-spaced arrivals
    std::thread producer([&]() {
        for (size_t i = 0; i < requests.size(); ++i) {
            auto sleep_dur = std::chrono::duration<double, std::milli>(delays_ms[i]);
            std::this_thread::sleep_for(sleep_dur);

            requests[i].arrival_time      = Clock::now();
            requests[i].absolute_deadline = requests[i].arrival_time +
                                            Ms(deadline_ms_for(requests[i].sla_class));
            sched.enqueue(&requests[i]);

            if (verbose)
                std::cout << "[producer] enqueued req " << requests[i].id
                          << " class=" << sla_name(requests[i].sla_class)
                          << " deadline_in="
                          << deadline_ms_for(requests[i].sla_class) << "ms\n";
        }
        sched.stop();
    });

    // consumer: drain scheduler and run inference
    size_t processed = 0;
    while (true) {
        Request* req = sched.next();
        if (!req) break;

        if (verbose)
            std::cout << "[consumer] running req " << req->id
                      << " deadline_remaining=" << req->deadline_remaining_ms()
                      << "ms\n";

        backend.run(req);
        sched.complete(req);
        metrics.record(req);
        ++processed;

        if (verbose)
            std::cout << "[consumer] req " << req->id
                      << (req->deadline_met ? " MET" : " MISSED")
                      << " latency=" << req->latency_ms() << "ms\n";
    }

    producer.join();

    std::cout << "Processed " << processed << " requests\n";
    return metrics.compute();
}

int main(int argc, char** argv) {
    // --- parse arguments ---
    std::string model_path = "";
    bool        verbose    = false;
    int         n_threads  = static_cast<int>(std::thread::hardware_concurrency());

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc)
            model_path = argv[++i];
        else if (arg == "--threads" && i + 1 < argc)
            n_threads = std::stoi(argv[++i]);
        else if (arg == "--verbose")
            verbose = true;
        else if (arg == "--help") {
            std::cout << "Usage: benchmark [--model <path>] [--threads N] [--verbose]\n"
                      << "  --model   path to GGUF model file\n"
                      << "  --threads number of CPU threads (default: hardware_concurrency)\n"
                      << "  --verbose print per-request events\n";
            return 0;
        }
    }

    // --- set up inference backend ---
    InferenceBackend::Config bcfg;
    bcfg.model_path = model_path;
    bcfg.n_threads  = n_threads;
    bcfg.verbose    = verbose;

    InferenceBackend backend(bcfg);
    std::cout << backend.hardware_summary() << "\n";

    // --- calibrate ms-per-token ---
    // Run a short warmup inference and measure time/token.
    // This is used both by the workload generator (for WCET estimates)
    // and by the utilization bound analysis.
    double ms_per_token = 50.0; // fallback default
    {
        std::cout << "Calibrating ms/token... ";
        std::flush(std::cout);

        Request warmup(0, "What is 2 + 2?", SLAClass::INTERACTIVE, 16, ms_per_token);
        auto t0 = Clock::now();
        int  tok = backend.run(&warmup);
        auto t1 = Clock::now();
        if (tok > 0) {
            ms_per_token = std::chrono::duration<double, std::milli>(t1 - t0).count()
                           / tok;
        }
        std::cout << ms_per_token << " ms/token\n";
    }

    // --- utilization bound analysis ---
    {
        UtilizationAnalyzer analyzer;

        // WCET = max_tokens * ms_per_token for each class
        analyzer.add_task_class({
            "INTERACTIVE",
            128.0 * ms_per_token,  // WCET: 128 tokens
            500.0,                 // min inter-arrival: 500ms
            200.0                  // deadline: 200ms
        });
        analyzer.add_task_class({
            "BATCH",
            512.0 * ms_per_token,
            200.0,
            2000.0
        });
        analyzer.add_task_class({
            "BACKGROUND",
            1024.0 * ms_per_token,
            100.0,
            10000.0
        });

        analyzer.scale_to_utilization(TARGET_LOAD);
        auto result = analyzer.analyze();
        std::cout << "\n" << result.summary();
    }

    // --- generate workload once, reuse across policies ---
    WorkloadGenerator gen(/*seed=*/42);
    gen.set_ms_per_token(ms_per_token);

    auto requests  = gen.generate(N_REQUESTS);
    auto delays_ms = gen.interarrival_delays_ms(N_REQUESTS);

    // cap max_tokens so benchmark completes in reasonable time
    for (auto& r : requests)
        r.max_tokens = std::min(r.max_tokens, MAX_TOKENS_CAP);

    // --- run all three policies ---
    std::vector<SchedulePolicy> policies = {
        SchedulePolicy::EDF,
        SchedulePolicy::FCFS,
        SchedulePolicy::STATIC_PRIORITY
    };

    MetricsCollector reporter;
    std::vector<std::pair<std::string, MetricsCollector::Stats>> all_results;

    for (auto policy : policies) {
        auto stats = run_policy(policy, backend, gen, requests, delays_ms, verbose);
        all_results.push_back({ policy_name(policy), stats });
    }

    // --- print summary table ---
    std::cout << "\n\n========== BENCHMARK RESULTS ==========\n";
    std::cout << std::left
              << std::setw(20) << "Policy"
              << std::setw(12) << "Miss Rate"
              << std::setw(12) << "Mean(ms)"
              << std::setw(12) << "P95(ms)"
              << std::setw(12) << "P99(ms)"
              << "\n";
    std::cout << std::string(68, '-') << "\n";

    for (const auto& [label, s] : all_results) {
        std::cout << std::fixed << std::setprecision(1)
                  << std::left
                  << std::setw(20) << label
                  << std::setw(12) << (std::to_string((int)s.miss_rate_pct) + "%")
                  << std::setw(12) << s.mean_latency_ms
                  << std::setw(12) << s.p95_latency_ms
                  << std::setw(12) << s.p99_latency_ms
                  << "\n";
    }

    // --- write CSV for plotting ---
    std::ofstream csv("results/benchmark_results.csv");
    if (csv.is_open()) {
        csv << "policy,miss_rate_pct,mean_ms,p50_ms,p95_ms,p99_ms,max_ms\n";
        for (const auto& [label, s] : all_results) {
            csv << label << ","
                << s.miss_rate_pct  << ","
                << s.mean_latency_ms << ","
                << s.p50_latency_ms  << ","
                << s.p95_latency_ms  << ","
                << s.p99_latency_ms  << ","
                << s.max_latency_ms  << "\n";
        }
        std::cout << "\nResults written to results/benchmark_results.csv\n";
    }

    return 0;
}
