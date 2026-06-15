#pragma once

#include "request.h"
#include <queue>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <functional>
#include <stdexcept>
#include <string>

/*
 * Policy enum — selects which scheduling discipline the Scheduler
 * instance will use. Keeping all three in one class makes it easy to
 * run back-to-back benchmark comparisons with identical workloads.
 */
enum class SchedulePolicy {
    EDF,            // Earliest Deadline First
    FCFS,           // First Come First Served (baseline)
    STATIC_PRIORITY // Class-based fixed priority (baseline)
};

inline const char* policy_name(SchedulePolicy p) {
    switch (p) {
        case SchedulePolicy::EDF:            return "EDF";
        case SchedulePolicy::FCFS:           return "FCFS";
        case SchedulePolicy::STATIC_PRIORITY: return "STATIC_PRIORITY";
    }
    return "UNKNOWN";
}

/*
 * Thread-safe scheduler.
 *
 * The design is a single-server queue: one request runs at a time,
 * which mirrors real llama.cpp behavior where a single model instance
 * processes one request sequentially. This is non-preemptive by
 * construction — we cannot interrupt a generation mid-flight.
 *
 * Callers:
 *   - Producer threads call enqueue() to submit requests.
 *   - A single consumer thread calls next() to get the next request
 *     to run, blocks if the queue is empty.
 *   - After inference completes, the consumer calls complete() to
 *     record timing and update deadline_met.
 */
class Scheduler {
public:
    explicit Scheduler(SchedulePolicy policy)
        : policy_(policy)
        , stopped_(false)
        , total_enqueued_(0)
    {}

    // non-copyable
    Scheduler(const Scheduler&)            = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    void enqueue(Request* req) {
        if (!req)
            throw std::invalid_argument("null request");
        {
            std::lock_guard<std::mutex> lock(mu_);
            push(req);
            ++total_enqueued_;
        }
        cv_.notify_one();
    }

    /*
     * Block until a request is available or stop() has been called.
     * Returns nullptr on shutdown with empty queue.
     */
    Request* next() {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return !empty() || stopped_; });
        if (empty()) return nullptr;
        return pop();
    }

    /*
     * Non-blocking variant. Returns nullptr immediately if queue empty.
     */
    Request* try_next() {
        std::lock_guard<std::mutex> lock(mu_);
        if (empty()) return nullptr;
        return pop();
    }

    void complete(Request* req) {
        if (!req) return;
        req->finish_time  = Clock::now();
        req->completed    = true;
        req->deadline_met = (req->finish_time <= req->absolute_deadline);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
    }

    bool is_stopped() const { return stopped_.load(); }

    size_t queue_depth() const {
        std::lock_guard<std::mutex> lock(mu_);
        return size();
    }

    uint64_t total_enqueued() const { return total_enqueued_.load(); }

    SchedulePolicy policy() const { return policy_; }

private:
    // --- policy-specific queue internals ---

    using EDF_Queue =
        std::priority_queue<Request*, std::vector<Request*>, EDFComparator>;
    using FCFS_Queue =
        std::priority_queue<Request*, std::vector<Request*>, FCFSComparator>;
    using Prio_Queue =
        std::priority_queue<Request*, std::vector<Request*>, PriorityComparator>;

    void push(Request* r) {
        switch (policy_) {
            case SchedulePolicy::EDF:
                edf_q_.push(r); break;
            case SchedulePolicy::FCFS:
                fcfs_q_.push(r); break;
            case SchedulePolicy::STATIC_PRIORITY:
                prio_q_.push(r); break;
        }
    }

    Request* pop() {
        Request* r = nullptr;
        switch (policy_) {
            case SchedulePolicy::EDF:
                r = edf_q_.top(); edf_q_.pop(); break;
            case SchedulePolicy::FCFS:
                r = fcfs_q_.top(); fcfs_q_.pop(); break;
            case SchedulePolicy::STATIC_PRIORITY:
                r = prio_q_.top(); prio_q_.pop(); break;
        }
        return r;
    }

    bool empty() const {
        switch (policy_) {
            case SchedulePolicy::EDF:            return edf_q_.empty();
            case SchedulePolicy::FCFS:           return fcfs_q_.empty();
            case SchedulePolicy::STATIC_PRIORITY: return prio_q_.empty();
        }
        return true;
    }

    size_t size() const {
        switch (policy_) {
            case SchedulePolicy::EDF:            return edf_q_.size();
            case SchedulePolicy::FCFS:           return fcfs_q_.size();
            case SchedulePolicy::STATIC_PRIORITY: return prio_q_.size();
        }
        return 0;
    }

    SchedulePolicy  policy_;
    std::atomic<bool>     stopped_;
    std::atomic<uint64_t> total_enqueued_;

    mutable std::mutex      mu_;
    std::condition_variable cv_;

    EDF_Queue   edf_q_;
    FCFS_Queue  fcfs_q_;
    Prio_Queue  prio_q_;
};
