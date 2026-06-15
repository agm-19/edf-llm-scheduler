/*
 * Minimal unit test runner — no external framework required.
 * Compile and run: if it exits 0, all tests pass.
 */

#include "scheduler.h"
#include "utilization_analysis.h"
#include "metrics.h"
#include "workload.h"

#include <iostream>
#include <cassert>
#include <thread>
#include <vector>
#include <chrono>

// ------------------------------------------------------------------ helpers

static int passed = 0;
static int failed = 0;

#define CHECK(expr)                                                        \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "] "  \
                      << #expr << "\n";                                    \
            ++failed;                                                      \
        } else {                                                           \
            ++passed;                                                      \
        }                                                                  \
    } while (0)

// ------------------------------------------------------------------ scheduler tests

void test_edf_orders_by_deadline() {
    Scheduler sched(SchedulePolicy::EDF);

    // Create three requests with different SLA classes.
    // INTERACTIVE has the tightest deadline (200ms) so it should come first.
    Request r1(1, "prompt", SLAClass::BACKGROUND,   64, 50.0);
    Request r2(2, "prompt", SLAClass::BATCH,        64, 50.0);
    Request r3(3, "prompt", SLAClass::INTERACTIVE,  64, 50.0);

    // enqueue in reverse order of urgency
    sched.enqueue(&r1);
    sched.enqueue(&r2);
    sched.enqueue(&r3);
    sched.stop();

    Request* first  = sched.next();
    Request* second = sched.next();
    Request* third  = sched.next();

    CHECK(first  != nullptr);
    CHECK(second != nullptr);
    CHECK(third  != nullptr);

    // EDF: INTERACTIVE (200ms) before BATCH (2000ms) before BACKGROUND (10000ms)
    CHECK(first->sla_class  == SLAClass::INTERACTIVE);
    CHECK(second->sla_class == SLAClass::BATCH);
    CHECK(third->sla_class  == SLAClass::BACKGROUND);
}

void test_fcfs_orders_by_arrival() {
    Scheduler sched(SchedulePolicy::FCFS);

    // all same class — arrival order should be preserved
    Request r1(1, "p", SLAClass::BATCH, 64, 50.0);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Request r2(2, "p", SLAClass::BATCH, 64, 50.0);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Request r3(3, "p", SLAClass::BATCH, 64, 50.0);

    sched.enqueue(&r2);
    sched.enqueue(&r3);
    sched.enqueue(&r1);
    sched.stop();

    Request* first  = sched.next();
    Request* second = sched.next();
    Request* third  = sched.next();

    CHECK(first  && first->id  == 1);
    CHECK(second && second->id == 2);
    CHECK(third  && third->id  == 3);
}

void test_static_priority_orders_by_class() {
    Scheduler sched(SchedulePolicy::STATIC_PRIORITY);

    Request r1(1, "p", SLAClass::BACKGROUND,  64, 50.0);
    Request r2(2, "p", SLAClass::BATCH,       64, 50.0);
    Request r3(3, "p", SLAClass::INTERACTIVE, 64, 50.0);

    sched.enqueue(&r1);
    sched.enqueue(&r2);
    sched.enqueue(&r3);
    sched.stop();

    Request* first = sched.next();
    CHECK(first && first->sla_class == SLAClass::INTERACTIVE);
}

void test_stop_unblocks_waiting_consumer() {
    Scheduler sched(SchedulePolicy::EDF);

    std::thread t([&]() {
        // consumer blocks — stop() should release it
        Request* r = sched.next();
        CHECK(r == nullptr);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    sched.stop();
    t.join();
}

void test_complete_sets_deadline_met() {
    Scheduler sched(SchedulePolicy::EDF);

    // INTERACTIVE has 200ms deadline — we should easily meet it in tests
    Request r(1, "p", SLAClass::INTERACTIVE, 8, 50.0);
    sched.enqueue(&r);
    sched.stop();

    Request* next = sched.next();
    CHECK(next != nullptr);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    sched.complete(next);

    CHECK(next->completed);
    CHECK(next->deadline_met); // 10ms < 200ms deadline
}

// ------------------------------------------------------------------ utilization tests

void test_utilization_feasible_workload() {
    UtilizationAnalyzer a;
    // light workload: each class uses ~20% CPU
    a.add_task_class({ "A", 20.0, 100.0, 200.0 });
    a.add_task_class({ "B", 20.0, 100.0, 2000.0 });
    auto r = a.analyze();
    CHECK(r.utilization_feasible);  // U=0.4 <= 1
}

void test_utilization_overloaded_workload() {
    UtilizationAnalyzer a;
    // overloaded: total utilization > 1
    a.add_task_class({ "A", 60.0, 50.0, 200.0 });
    a.add_task_class({ "B", 60.0, 50.0, 200.0 });
    auto r = a.analyze();
    CHECK(!r.utilization_feasible); // U=2.4 > 1
    CHECK(!r.is_schedulable);
}

void test_scale_to_utilization() {
    UtilizationAnalyzer a;
    a.add_task_class({ "A", 100.0, 200.0, 500.0 });
    a.add_task_class({ "B", 100.0, 200.0, 2000.0 });
    a.scale_to_utilization(0.5);
    auto r = a.analyze();
    // after scaling, U should be approximately 0.5
    CHECK(r.total_utilization > 0.45 && r.total_utilization < 0.55);
}

// ------------------------------------------------------------------ metrics tests

void test_metrics_miss_rate() {
    MetricsCollector mc;

    // craft two requests: one meets deadline, one misses
    Request r1(1, "p", SLAClass::INTERACTIVE, 8, 50.0);
    r1.completed    = true;
    r1.deadline_met = true;
    r1.arrival_time = Clock::now();
    r1.finish_time  = r1.arrival_time + std::chrono::milliseconds(100);

    Request r2(2, "p", SLAClass::INTERACTIVE, 8, 50.0);
    r2.completed    = true;
    r2.deadline_met = false;
    r2.arrival_time = Clock::now();
    r2.finish_time  = r2.arrival_time + std::chrono::milliseconds(300);

    mc.record(&r1);
    mc.record(&r2);

    auto s = mc.compute();
    CHECK(s.total_requests  == 2);
    CHECK(s.deadline_misses == 1);
    CHECK(s.miss_rate_pct   > 49.0 && s.miss_rate_pct < 51.0);
}

void test_workload_generator_respects_seed() {
    WorkloadGenerator g1(123);
    WorkloadGenerator g2(123);

    auto r1 = g1.generate(10);
    auto r2 = g2.generate(10);

    CHECK(r1.size() == r2.size());
    for (size_t i = 0; i < r1.size(); ++i) {
        CHECK(r1[i].sla_class  == r2[i].sla_class);
        CHECK(r1[i].max_tokens == r2[i].max_tokens);
    }
}

// ------------------------------------------------------------------ main

int main() {
    std::cout << "Running unit tests...\n\n";

    test_edf_orders_by_deadline();
    test_fcfs_orders_by_arrival();
    test_static_priority_orders_by_class();
    test_stop_unblocks_waiting_consumer();
    test_complete_sets_deadline_met();

    test_utilization_feasible_workload();
    test_utilization_overloaded_workload();
    test_scale_to_utilization();

    test_metrics_miss_rate();
    test_workload_generator_respects_seed();

    std::cout << "\nPassed: " << passed << "\n";
    std::cout << "Failed: " << failed << "\n";

    return failed > 0 ? 1 : 0;
}
