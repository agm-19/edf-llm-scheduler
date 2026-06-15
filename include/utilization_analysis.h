#pragma once

#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <stdexcept>

/*
 * Schedulability analysis for non-preemptive EDF.
 *
 * Background
 * ----------
 * For a set of n periodic task classes, EDF is provably optimal in the
 * preemptive case: a feasible schedule exists if and only if total CPU
 * utilization U <= 1. In the non-preemptive case (which applies here
 * because we cannot interrupt a running inference job mid-generation),
 * the condition is slightly stricter.
 *
 * For non-preemptive EDF, a sufficient schedulability condition is:
 *
 *   U = sum_i (C_i / T_i) <= 1 - max_i(C_i) / min_j(D_j)
 *
 * where:
 *   C_i = worst-case execution time of task class i
 *   T_i = minimum inter-arrival period of task class i
 *   D_j = relative deadline of task class j
 *
 * This is a sufficient condition, not necessary. A workload that
 * violates it may still be schedulable, but we cannot guarantee it.
 * The README discusses this distinction.
 *
 * Reference:
 *   Baruah, S., Rosier, L., Howell, R. (1990). Algorithms and
 *   Complexity Concerning the Preemptive Scheduling of Periodic
 *   Real-Time Tasks on One Processor. Real-Time Systems, 2(4).
 */

struct TaskClass {
    std::string name;
    double      wcet_ms;          // worst-case execution time
    double      min_period_ms;    // minimum inter-arrival time
    double      relative_deadline_ms;

    double utilization() const {
        if (min_period_ms <= 0.0)
            throw std::invalid_argument("period must be positive");
        return wcet_ms / min_period_ms;
    }
};

struct SchedulabilityResult {
    double total_utilization;
    double utilization_bound;      // RHS of the sufficient condition
    double max_wcet_ms;
    double min_deadline_ms;
    bool   is_schedulable;         // sufficient condition holds
    bool   utilization_feasible;   // U <= 1 (necessary condition)

    std::string summary() const {
        std::ostringstream ss;
        ss << "Utilization bound analysis\n";
        ss << "---------------------------\n";
        ss << "  Total utilization U       : " << total_utilization  << "\n";
        ss << "  Max WCET                  : " << max_wcet_ms        << " ms\n";
        ss << "  Min deadline              : " << min_deadline_ms    << " ms\n";
        ss << "  Bound (1 - C_max/D_min)  : " << utilization_bound  << "\n";
        ss << "  Necessary condition (U<=1): "
           << (utilization_feasible ? "PASS" : "FAIL") << "\n";
        ss << "  Sufficient condition      : "
           << (is_schedulable ? "PASS" : "FAIL") << "\n";
        return ss.str();
    }
};

class UtilizationAnalyzer {
public:
    void add_task_class(TaskClass tc) {
        task_classes_.push_back(std::move(tc));
    }

    SchedulabilityResult analyze() const {
        if (task_classes_.empty())
            throw std::runtime_error("no task classes registered");

        double U       = 0.0;
        double C_max   = 0.0;
        double D_min   = std::numeric_limits<double>::max();

        for (const auto& tc : task_classes_) {
            U     += tc.utilization();
            C_max  = std::max(C_max, tc.wcet_ms);
            D_min  = std::min(D_min, tc.relative_deadline_ms);
        }

        double bound = 1.0 - (C_max / D_min);

        SchedulabilityResult r;
        r.total_utilization    = U;
        r.utilization_bound    = bound;
        r.max_wcet_ms          = C_max;
        r.min_deadline_ms      = D_min;
        r.utilization_feasible = (U <= 1.0);
        r.is_schedulable       = (U <= bound);

        return r;
    }

    /*
     * Given a target utilization (e.g. 0.80 = 80% load), scale the
     * inter-arrival periods of all task classes proportionally so that
     * total utilization hits the target. Useful for generating
     * benchmark workloads at specific load levels.
     */
    void scale_to_utilization(double target_U) {
        if (task_classes_.empty()) return;
        double current_U = 0.0;
        for (const auto& tc : task_classes_)
            current_U += tc.utilization();
        if (current_U <= 0.0) return;
        double scale = current_U / target_U;
        for (auto& tc : task_classes_)
            tc.min_period_ms *= scale;
    }

    const std::vector<TaskClass>& task_classes() const {
        return task_classes_;
    }

private:
    std::vector<TaskClass> task_classes_;
};
