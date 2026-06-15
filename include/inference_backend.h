#pragma once

#include "request.h"
#include <string>
#include <stdexcept>
#include <iostream>
#include <chrono>
#include <thread>

// llama.cpp headers — included only if LLAMA_CPP_AVAILABLE is defined
// during cmake configuration. Falls back to a stub for unit testing
// and CI environments where llama.cpp is not installed.
#ifdef LLAMA_CPP_AVAILABLE
#include "llama.h"
#endif

/*
 * Thin wrapper around llama.cpp that:
 *   1. Initialises the model once at startup.
 *   2. Runs inference for a single Request, filling in start_time
 *      and generating output tokens up to max_tokens.
 *   3. Detects available hardware (Metal on Apple Silicon, CUDA on
 *      NVIDIA) and offloads layers accordingly.
 *
 * The wrapper is intentionally stateless between requests — no KV
 * cache is preserved across calls. This is conservative and keeps
 * the scheduling semantics clean: each request is truly independent.
 * Extending to a persistent KV cache would be a meaningful follow-on.
 */
class InferenceBackend {
public:
    struct Config {
        std::string model_path;
        int         context_length  = 2048;
        int         n_threads       = 4;
        int         n_gpu_layers    = -1;  // -1 = auto-detect
        bool        verbose         = false;
    };

    explicit InferenceBackend(Config cfg)
        : cfg_(std::move(cfg))
    {
        resolve_gpu_layers();
        init();
    }

    ~InferenceBackend() {
        teardown();
    }

    // non-copyable — model state is not safe to copy
    InferenceBackend(const InferenceBackend&)            = delete;
    InferenceBackend& operator=(const InferenceBackend&) = delete;

    /*
     * Run inference for req. Fills req.start_time and writes generated
     * text to req's internal buffer (accessible via last_output()).
     *
     * Returns the number of tokens generated.
     */
    int run(Request* req) {
        if (!req) throw std::invalid_argument("null request");
        req->start_time = Clock::now();
        return run_impl(req);
    }

    const std::string& last_output() const { return last_output_; }

    int n_gpu_layers() const { return cfg_.n_gpu_layers; }

    std::string hardware_summary() const {
        std::string s = "Inference backend: ";
#ifdef LLAMA_CPP_AVAILABLE
        if (cfg_.n_gpu_layers > 0)
            s += "llama.cpp with GPU offload (" +
                 std::to_string(cfg_.n_gpu_layers) + " layers)";
        else
            s += "llama.cpp CPU/Metal (n_gpu_layers=0)";
#else
        s += "STUB (llama.cpp not linked)";
#endif
        return s;
    }

private:
    Config      cfg_;
    std::string last_output_;

#ifdef LLAMA_CPP_AVAILABLE
    llama_model*   model_   = nullptr;
    llama_context* ctx_     = nullptr;
#endif

    void resolve_gpu_layers() {
        if (cfg_.n_gpu_layers >= 0) return; // caller specified explicitly

        // Detection heuristic:
        //   On Apple Silicon builds, llama.cpp is typically compiled with
        //   Metal support. We default to offloading all layers (999 is
        //   effectively "all" — llama.cpp clamps to actual layer count).
        //
        //   On CUDA builds, same logic applies.
        //
        //   On CPU-only builds, n_gpu_layers must stay 0.
        //
        // The cmake build sets LLAMA_METAL or LLAMA_CUDA preprocessor
        // defines when the respective backend is compiled in.
#if defined(GGML_USE_METAL) || defined(LLAMA_METAL)
        cfg_.n_gpu_layers = 999; // offload all layers to Metal
        if (cfg_.verbose)
            std::cout << "[backend] Apple Metal detected — offloading all layers\n";
#elif defined(GGML_USE_CUDA) || defined(LLAMA_CUDA)
        cfg_.n_gpu_layers = 999; // offload all layers to CUDA
        if (cfg_.verbose)
            std::cout << "[backend] CUDA detected — offloading all layers\n";
#else
        cfg_.n_gpu_layers = 0;
        if (cfg_.verbose)
            std::cout << "[backend] No GPU backend detected — running on CPU\n";
#endif
    }

    void init() {
#ifdef LLAMA_CPP_AVAILABLE
        llama_backend_init();

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = cfg_.n_gpu_layers;

        model_ = llama_load_model_from_file(cfg_.model_path.c_str(), mparams);
        if (!model_)
            throw std::runtime_error("failed to load model: " + cfg_.model_path);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx     = cfg_.context_length;
        cparams.n_threads = cfg_.n_threads;

        ctx_ = llama_new_context_with_model(model_, cparams);
        if (!ctx_)
            throw std::runtime_error("failed to create llama context");

        if (cfg_.verbose)
            std::cout << "[backend] Model loaded: " << cfg_.model_path << "\n";
#else
        if (cfg_.verbose)
            std::cout << "[backend] Running in stub mode (llama.cpp not linked)\n";
#endif
    }

    void teardown() {
#ifdef LLAMA_CPP_AVAILABLE
        if (ctx_)   { llama_free(ctx_);         ctx_   = nullptr; }
        if (model_) { llama_free_model(model_); model_ = nullptr; }
        llama_backend_free();
#endif
    }

    int run_impl(Request* req) {
#ifdef LLAMA_CPP_AVAILABLE
        return run_llama(req);
#else
        return run_stub(req);
#endif
    }

#ifdef LLAMA_CPP_AVAILABLE
    int run_llama(Request* req) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx     = cfg_.context_length;
        cparams.n_threads = cfg_.n_threads;

        // fresh context per request — no cross-request KV cache leakage
        llama_context* req_ctx = llama_new_context_with_model(model_, cparams);
        if (!req_ctx) throw std::runtime_error("failed to create per-request context");

        // tokenize prompt
        const std::string& prompt = req->prompt;
        std::vector<llama_token> tokens(prompt.size() + 64);
        int n_tok = llama_tokenize(model_,
                                   prompt.c_str(),
                                   static_cast<int>(prompt.size()),
                                   tokens.data(),
                                   static_cast<int>(tokens.size()),
                                   /*add_bos=*/true,
                                   /*special=*/false);
        if (n_tok < 0)
            throw std::runtime_error("tokenization failed");
        tokens.resize(n_tok);

        // decode prompt
        llama_batch batch = llama_batch_get_one(tokens.data(), n_tok);
        if (llama_decode(req_ctx, batch) != 0)
            throw std::runtime_error("prompt decode failed");

        // sample tokens up to max_tokens
        last_output_.clear();
        int generated = 0;
        while (generated < req->max_tokens) {
            llama_token tok = llama_sampler_sample(
                llama_sampler_chain_init(llama_sampler_chain_default_params()),
                req_ctx, -1);

            if (llama_token_is_eog(model_, tok)) break;

            char buf[256];
            int  nb = llama_token_to_piece(model_, tok, buf, sizeof(buf), 0, false);
            if (nb > 0) last_output_.append(buf, nb);

            llama_batch next = llama_batch_get_one(&tok, 1);
            if (llama_decode(req_ctx, next) != 0) break;
            ++generated;
        }

        llama_free(req_ctx);
        return generated;
    }
#endif

    // stub: simulates inference latency so the scheduler can be tested
    // without a real model. Sleeps proportional to token count.
    int run_stub(Request* req) {
        int tokens_to_gen = std::min(req->max_tokens, 64);
        // simulate ~50ms per token at 1x speed, compressed for testing
        std::this_thread::sleep_for(
            std::chrono::milliseconds(tokens_to_gen * 2));
        last_output_ = "[stub output for request " +
                       std::to_string(req->id) + "]";
        return tokens_to_gen;
    }
};
