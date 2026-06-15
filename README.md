# deadline_scheduler

A deadline-aware request scheduler for LLM inference, built in C++ using
Earliest Deadline First (EDF) scheduling theory. Benchmarks it against FCFS
and static-priority baselines on a mixed workload of interactive, batch, and
background inference requests.

The core argument: production LLM serving systems (vLLM, SGLang, TensorRT-LLM)
use heuristic schedulers — mostly FIFO with batching tricks. None of them apply
formal real-time scheduling theory to request ordering. This project does that,
and measures how much deadline miss rate drops as a result.

---

## Why this exists

Running LLM inference at production scale involves heterogeneous request types.
A chat application submits requests with tight latency budgets (200ms to first
token). A document summarization pipeline submits requests with relaxed budgets
(2 seconds is fine). A background indexing job has even more slack (10 seconds).

When these three types share a single inference server, the scheduling order
matters. A naive FIFO queue will let a long background job block an interactive
request that is about to miss its deadline. Static priority queues help but
waste slack — they always favour interactive requests even when background
deadlines are not in danger.

EDF does better: it always runs the request whose absolute deadline is closest,
regardless of class. This is provably optimal in the preemptive case, and
performs well empirically in the non-preemptive case that applies here (you
cannot interrupt a generation mid-flight).

There is existing work on LLM batching (Orca, vLLM's continuous batching,
SGLang's RadixAttention) but it focuses on throughput maximisation and GPU
memory efficiency. Deadline-aware scheduling from real-time systems theory is
not applied in any of these systems as of 2025.

---

## Scheduling theory background

### Earliest Deadline First

For a set of independent tasks arriving over time, each with an absolute
deadline, EDF is optimal in the following sense: if any feasible schedule
exists that meets all deadlines, EDF will find one (Liu & Layland, 1973).
This result holds for preemptive single-processor scheduling.

LLM inference is non-preemptive: once a request starts generating tokens,
it runs to completion. Non-preemptive EDF loses the optimality guarantee,
but retains good empirical behaviour. The intuition is straightforward —
at every scheduling decision point, running the most urgent job minimises
the risk of future deadline violations.

### Utilization bound analysis

For a set of n periodic task classes, define:

- C_i = worst-case execution time (WCET) of class i
- T_i = minimum inter-arrival period of class i  
- D_i = relative deadline of class i

Total utilization: U = Σ (C_i / T_i)

For non-preemptive EDF, a sufficient schedulability condition is:

```
U ≤ 1 - max_i(C_i) / min_j(D_j)
```

This is stricter than the preemptive bound (U ≤ 1) by a term that accounts
for the blocking time introduced by non-preemption. If U exceeds this bound,
we cannot guarantee all deadlines are met — though some workloads may still
be schedulable (the condition is sufficient, not necessary).

The benchmark runs at 70% utilization by default, which comfortably satisfies
the bound for the configured task classes. The `--load` flag lets you sweep
across utilization levels to find the practical breaking point.

Reference: Baruah, S., Rosier, L., Howell, R. (1990). Algorithms and
Complexity Concerning the Preemptive Scheduling of Periodic Real-Time Tasks
on One Processor. Real-Time Systems, 2(4), 301–324.

---

## Model choice: Qwen2.5-3B

Most open-source inference tooling defaults to Llama models. This project
uses Qwen2.5-3B-Instruct (GGUF Q4_K_M quantization) for two reasons.

First, parameter efficiency. Qwen2.5-3B matches or exceeds Llama-3.2-3B on
standard benchmarks (MMLU, HumanEval, GSM8K) while being from a different
architectural lineage — grouped query attention with a different tokenizer and
positional encoding scheme. Using it makes the benchmark numbers more
interesting because the inference characteristics differ from what most
existing tooling is tuned for.

Second, it is underrepresented in open-source inference tooling. Benchmark
results on Qwen2.5 are harder to find than Llama results, which makes the
numbers here more useful as a reference point.

The scheduler itself is model-agnostic. Any GGUF model works — see
Configuration below.

---

## Project structure

```
deadline_scheduler/
├── include/
│   ├── request.h              # Request struct, SLA classes, comparators
│   ├── scheduler.h            # EDF / FCFS / static-priority scheduler
│   ├── utilization_analysis.h # Schedulability analysis
│   ├── workload.h             # Poisson workload generator
│   ├── metrics.h              # Latency statistics and miss rate
│   └── inference_backend.h   # llama.cpp wrapper with Metal/CUDA detection
├── benchmarks/
│   └── benchmark.cpp          # Main benchmark harness
├── tests/
│   └── test_scheduler.cpp     # Unit tests (no external framework)
├── scripts/
│   └── plot_results.py        # Matplotlib plots from CSV output
├── results/                   # Benchmark output (CSV + plots)
└── CMakeLists.txt
```

---

## Building

### Dependencies

- CMake >= 3.18
- A C++17 compiler (clang++ on macOS, g++ on Linux)
- llama.cpp (optional but recommended for real inference numbers)
- Python 3 + matplotlib + numpy (for plotting only)

### Without llama.cpp (stub mode)

Stub mode simulates inference latency using sleep(). The scheduler logic,
utilization analysis, and benchmark comparisons all work correctly. Useful
for development and CI.

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
./benchmark
```

### With llama.cpp (real inference)

```bash
# clone llama.cpp alongside this repo
git clone https://github.com/ggerganov/llama.cpp ../llama.cpp

# download Qwen2.5-3B-Instruct GGUF
# from https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF
# recommended: Qwen2.5-3B-Instruct-Q4_K_M.gguf

mkdir build && cd build
cmake .. -DLLAMA_CPP_DIR=../../llama.cpp
make -j$(nproc)

./benchmark --model /path/to/Qwen2.5-3B-Instruct-Q4_K_M.gguf
```

### Apple Silicon (M-series)

Metal is detected automatically at cmake time when building on macOS with
an Apple Silicon chip. All model layers are offloaded to the GPU. No
additional flags needed.

```bash
cmake .. -DLLAMA_CPP_DIR=../../llama.cpp
make -j$(nproc)
./benchmark --model /path/to/model.gguf
```

### NVIDIA GPU (CUDA)

```bash
cmake .. -DLLAMA_CPP_DIR=../../llama.cpp -DLLAMA_CUDA=ON
make -j$(nproc)
./benchmark --model /path/to/model.gguf
```

---

## Configuration

```
./benchmark [options]

  --model <path>     Path to GGUF model file
  --threads N        CPU thread count (default: hardware_concurrency)
  --verbose          Print per-request scheduling events
  --help             Show this message
```

---

## Benchmark design

### Workload

Three SLA classes with Poisson arrivals:

| Class       | Deadline | Token range | Arrival rate |
|-------------|----------|-------------|--------------|
| INTERACTIVE | 200ms    | 32–128      | 50% of mix   |
| BATCH       | 2000ms   | 64–512      | 35% of mix   |
| BACKGROUND  | 10000ms  | 128–1024    | 15% of mix   |

Total utilization is set to 70% by scaling inter-arrival periods after
calibrating ms-per-token on the target hardware.

The same workload (same RNG seed) is replayed for all three policies so
results are directly comparable. Each run processes 100 requests.

### Metrics

- **Deadline miss rate**: fraction of requests that finish after their
  absolute deadline.
- **Mean / P50 / P95 / P99 latency**: end-to-end latency from arrival
  to completion.
- **Per-class breakdown**: miss rate and tail latency for each SLA class.

### What to expect

At 70% utilization EDF should show meaningfully lower miss rates than FCFS,
particularly for INTERACTIVE requests. The gap widens as utilization increases.
Static priority does well for INTERACTIVE but at the cost of BATCH and
BACKGROUND starvation under high load.

---

## Running tests

```bash
cd build
./test_scheduler
```

Tests cover: EDF ordering correctness, FCFS arrival ordering, static priority
ordering, stop/unblock semantics, deadline_met flag, utilization bound
calculations, metrics accuracy, and workload reproducibility.

---

## Plotting results

```bash
pip3 install matplotlib numpy
python3 scripts/plot_results.py
```

Outputs `results/miss_rate_comparison.png` and `results/latency_percentiles.png`.

---

## Known limitations and honest caveats

**Non-preemptive scheduling loses the optimality guarantee.** The theoretical
results for EDF assume preemption. In practice, with short token budgets and
mixed workloads, non-preemptive EDF still outperforms FCFS, but the gap is
smaller than theory predicts for preemptive systems. A proper evaluation
would measure how much preemption would have helped (by logging how often a
running job is holding up a more urgent one).

**Single-server model.** This assumes one model instance handling one request
at a time. Real deployments use continuous batching to run multiple requests
simultaneously. Extending the scheduler to handle batch scheduling decisions
(which requests to include in the next batch, not just which to run next) is
the natural next step.

**WCET estimation is approximate.** The utilization analysis uses
max_tokens * ms_per_token as the worst-case execution time. Real inference
time depends on KV cache state, speculative decoding, and prefill vs decode
phases, none of which are modelled here. The analysis is useful directionally
but not as a hard guarantee.

**Poisson arrivals.** Real traffic is bursty and correlated. Poisson is a
standard first-order model but underestimates tail behaviour under burst loads.

---

## References

- Liu, C.L., Layland, J.W. (1973). Scheduling Algorithms for Multiprogramming
  in a Hard Real-Time Environment. Journal of the ACM, 20(1), 46–61.
- Baruah, S., Rosier, L., Howell, R. (1990). Algorithms and Complexity
  Concerning the Preemptive Scheduling of Periodic Real-Time Tasks on One
  Processor. Real-Time Systems, 2(4), 301–324.
- Kwon, W. et al. (2023). Efficient Memory Management for Large Language Model
  Serving with PagedAttention. SOSP 2023.
- Yu, G. et al. (2022). Orca: A Distributed Serving System for Transformer-Based
  Generative Models. OSDI 2022.
