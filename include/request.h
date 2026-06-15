#pragma once

#include <chrono>
#include <cstdint>
#include <string>

/*
 * SLA classes modeled after realistic inference serving tiers.
 * Deadlines are relative to arrival time.
 *
 * INTERACTIVE : user-facing chat, tight latency budget (~200ms)
 * BATCH       : offline summarization / classification (~2s)
 * BACKGROUND  : async jobs, best-effort but bounded (~10s)
 */
enum class SLAClass : uint8_t {
    INTERACTIVE = 0,
    BATCH       = 1,
    BACKGROUND  = 2
};

static constexpr int64_t SLA_DEADLINE_MS[] = { 200, 2000, 10000 };

inline int64_t deadline_ms_for(SLAClass cls) {
    return SLA_DEADLINE_MS[static_cast<uint8_t>(cls)];
}

inline const char* sla_name(SLAClass cls) {
    switch (cls) {
        case SLAClass::INTERACTIVE: return "INTERACTIVE";
        case SLAClass::BATCH:       return "BATCH";
        case SLAClass::BACKGROUND:  return "BACKGROUND";
    }
    return "UNKNOWN";
}

using Clock     = std::chrono::steady_clock;
using TimePoint = std::chrono::time_point<Clock>;
using Ms        = std::chrono::milliseconds;

/*
 * A single inference request entering the system.
 *
 * absolute_deadline is computed once at arrival time and never
 * updated. This is intentional: EDF requires deadlines to be fixed
 * at submission, not recomputed as the request waits.
 */
struct Request {
    uint64_t    id;
    std::string prompt;
    SLAClass    sla_class;
    int         max_tokens;

    TimePoint   arrival_time;
    TimePoint   absolute_deadline;

    // filled in after scheduling and completion
    TimePoint   start_time;
    TimePoint   finish_time;

    bool        deadline_met   = false;
    bool        completed      = false;

    // estimated service time in ms — used by utilization bound analysis
    // derived from max_tokens * empirical ms-per-token on this hardware
    double      estimated_service_ms = 0.0;

    Request() = default;

    Request(uint64_t id_,
            std::string prompt_,
            SLAClass cls_,
            int max_tok_,
            double ms_per_token)
        : id(id_)
        , prompt(std::move(prompt_))
        , sla_class(cls_)
        , max_tokens(max_tok_)
        , arrival_time(Clock::now())
        , absolute_deadline(arrival_time + Ms(deadline_ms_for(cls_)))
        , estimated_service_ms(max_tok_ * ms_per_token)
    {}

    int64_t deadline_remaining_ms() const {
        auto now = Clock::now();
        return std::chrono::duration_cast<Ms>(absolute_deadline - now).count();
    }

    int64_t latency_ms() const {
        return std::chrono::duration_cast<Ms>(finish_time - arrival_time).count();
    }
};

/*
 * Comparator for the EDF priority queue.
 * Earliest absolute deadline has highest priority.
 * On ties, lower id wins (FIFO among equal deadlines).
 */
struct EDFComparator {
    bool operator()(const Request* a, const Request* b) const {
        if (a->absolute_deadline != b->absolute_deadline)
            return a->absolute_deadline > b->absolute_deadline;
        return a->id > b->id;
    }
};

/*
 * Comparator for FCFS baseline.
 */
struct FCFSComparator {
    bool operator()(const Request* a, const Request* b) const {
        return a->arrival_time > b->arrival_time;
    }
};

/*
 * Comparator for static-priority baseline.
 * INTERACTIVE > BATCH > BACKGROUND, FIFO within class.
 */
struct PriorityComparator {
    bool operator()(const Request* a, const Request* b) const {
        if (a->sla_class != b->sla_class)
            return static_cast<uint8_t>(a->sla_class) >
                   static_cast<uint8_t>(b->sla_class);
        return a->arrival_time > b->arrival_time;
    }
};
