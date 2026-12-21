// glimmer_eval: Fair, unified benchmark & accuracy evaluator for Muse-Glimmer-1.5-30B (Dense vs QSA).
// Supports:
//   - Vanilla GGUF + sidecar QSA module (--mode qsa --module-dir DIR --index-dtype f16|f32)
//   - Packed native QSA GGUF (--mode qsa without --module-dir)
//   - Exact Dense baseline (--mode dense)
//   - Ironclad D=128 CUDA kernel exactness verification (--verify-kernel)
//   - Speed ladder padding (--pad-to-tokens N) & exact greedy/sampled generation

#include "llama.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double sec_since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

static std::string json_escape(const std::string & s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '\\' || c == '"') { out += '\\'; out += (char) c; }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 32) out += (char) c;
        else { char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
    }
    return out + "\"";
}

static ggml_type parse_kv_type(const std::string & s) {
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "f16")  return GGML_TYPE_F16;
    throw std::runtime_error("unknown kv type: " + s);
}

struct SidecarWeights {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ~SidecarWeights() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static void load_sidecar_qsa(llama_model * model, const fs::path & dir, bool use_f16_proj, SidecarWeights & holder) {
    const int64_t n_embd = model->hparams.n_embd;
    const int64_t d      = model->hparams.indexer_head_size;
    const int64_t nh     = model->hparams.indexer_n_head;
    if (d != 128 || nh != 4) throw std::runtime_error("unexpected indexer dims");

    // Check if native GGUF already loaded them
    if (model->layers[3].index_q_proj != nullptr) {
        std::cerr << "[INFO] QSA tensors already loaded from GGUF; skipping sidecar.\n";
        return;
    }

    ggml_init_params p = { ggml_tensor_overhead() * 64, nullptr, true };
    holder.ctx = ggml_init(p);
    if (!holder.ctx) throw std::runtime_error("ggml_init failed");

    ggml_type proj_type = use_f16_proj ? GGML_TYPE_F16 : GGML_TYPE_F32;
    for (int il = 3; il < 52; il += 4) {
        auto & l = model->layers.at(il);
        l.index_q_proj = ggml_new_tensor_2d(holder.ctx, proj_type,     n_embd, d * nh);
        l.index_k_proj = ggml_new_tensor_2d(holder.ctx, proj_type,     n_embd, d);
        l.index_q_norm = ggml_new_tensor_1d(holder.ctx, GGML_TYPE_F32, d);
        l.index_k_norm = ggml_new_tensor_1d(holder.ctx, GGML_TYPE_F32, d);
        ggml_format_name(l.index_q_proj, "blk.%d.indexer.q_proj.weight", il);
        ggml_format_name(l.index_k_proj, "blk.%d.indexer.k_proj.weight", il);
        ggml_format_name(l.index_q_norm, "blk.%d.indexer.q_norm.weight", il);
        ggml_format_name(l.index_k_norm, "blk.%d.indexer.k_norm.weight", il);
    }

    ggml_backend_dev_t dev = model->dev_layer(3);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    holder.buf = ggml_backend_alloc_ctx_tensors_from_buft(holder.ctx, buft);
    if (!holder.buf) throw std::runtime_error("failed to alloc sidecar GPU buffer");

    auto upload_f32 = [&](ggml_tensor * t, const fs::path & path) {
        size_t ne = (size_t) ggml_nelements(t);
        if (fs::file_size(path) != ne * 4) {
            throw std::runtime_error("size mismatch for " + path.string());
        }
        std::vector<float> f32(ne);
        std::ifstream f(path, std::ios::binary);
        f.read((char *) f32.data(), (std::streamsize) ne * 4);
        if (!f) throw std::runtime_error("read failed: " + path.string());
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, f32.data(), 0, ne * 4);
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> f16(ne);
            ggml_fp32_to_fp16_row(f32.data(), f16.data(), (int64_t) ne);
            ggml_backend_tensor_set(t, f16.data(), 0, ne * 2);
        } else {
            throw std::runtime_error("unsupported sidecar tensor type");
        }
    };

    for (int il = 3; il < 52; il += 4) {
        auto & l = model->layers.at(il);
        upload_f32(l.index_q_proj, dir / (std::to_string(il) + "-query.f32"));
        upload_f32(l.index_k_proj, dir / (std::to_string(il) + "-key.f32"));
        upload_f32(l.index_q_norm, dir / (std::to_string(il) + "-query_norm.f32"));
        upload_f32(l.index_k_norm, dir / (std::to_string(il) + "-key_norm.f32"));
    }
    std::cerr << "[INFO] Loaded 13x4 QSA sidecar weights (" << (use_f16_proj ? "F16 proj" : "F32 proj")
              << ", " << std::fixed << std::setprecision(1) << (double) ggml_backend_buffer_get_size(holder.buf) / (1024.0 * 1024.0)
              << " MiB)\n";
}

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & s, bool add_bos) {
    int n = -llama_tokenize(vocab, s.c_str(), (int) s.size(), nullptr, 0, add_bos, true);
    if (n <= 0) throw std::runtime_error("tokenize size failed");
    std::vector<llama_token> toks(n);
    int got = llama_tokenize(vocab, s.c_str(), (int) s.size(), toks.data(), n, add_bos, true);
    if (got < 0) throw std::runtime_error("tokenize failed");
    toks.resize(got);
    return toks;
}

static std::string detok_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string s(-n, '\0');
        llama_token_to_piece(vocab, tok, s.data(), (int) s.size(), 0, true);
        return s;
    }
    return std::string(buf, n);
}

static int run_verify_kernel(const std::string & model_path, const std::string & kv_str) {
    // Ironclad verification: set GLIMMER_QSA_ENABLE=1, GLIMMER_QSA_TOPK=1024, run a 1028-token prompt
    // (c0=1024 -> 256 earlier blocks = 100% selected + block 256 in tail -> 100% of ALL causal tokens!).
    // Compare logits between LLAMA_QSA_DENSE=1 (standard FlashAttention) and LLAMA_QSA_DENSE=0 (our D=128 qsa_attn_kernel)!
    setenv("GLIMMER_QSA_ENABLE", "1", 1);
    setenv("GLIMMER_QSA_TOPK", "1024", 1);
    ggml_type kv_t = parse_kv_type(kv_str);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    mp.load_mtp = false;
    mp.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) throw std::runtime_error("model load failed");

    // Create tiny deterministic dummy QSA weights (doesn't matter which weights when 100% of blocks are selected!)
    SidecarWeights holder;
    {
        ggml_init_params p = { ggml_tensor_overhead() * 64, nullptr, true };
        holder.ctx = ggml_init(p);
        for (int il = 3; il < 52; il += 4) {
            auto & l = model->layers.at(il);
            l.index_q_proj = ggml_new_tensor_2d(holder.ctx, GGML_TYPE_F16, model->hparams.n_embd, 512);
            l.index_k_proj = ggml_new_tensor_2d(holder.ctx, GGML_TYPE_F16, model->hparams.n_embd, 128);
            l.index_q_norm = ggml_new_tensor_1d(holder.ctx, GGML_TYPE_F32, 128);
            l.index_k_norm = ggml_new_tensor_1d(holder.ctx, GGML_TYPE_F32, 128);
        }
        holder.buf = ggml_backend_alloc_ctx_tensors_from_buft(holder.ctx, ggml_backend_dev_buffer_type(model->dev_layer(3)));
        std::vector<ggml_fp16_t> ones_q(model->hparams.n_embd * 512, ggml_fp32_to_fp16(0.01f));
        std::vector<ggml_fp16_t> ones_k(model->hparams.n_embd * 128, ggml_fp32_to_fp16(0.01f));
        std::vector<float> ones_n(128, 1.0f);
        for (int il = 3; il < 52; il += 4) {
            auto & l = model->layers.at(il);
            ggml_backend_tensor_set(l.index_q_proj, ones_q.data(), 0, ones_q.size() * 2);
            ggml_backend_tensor_set(l.index_k_proj, ones_k.data(), 0, ones_k.size() * 2);
            ggml_backend_tensor_set(l.index_q_norm, ones_n.data(), 0, ones_n.size() * 4);
            ggml_backend_tensor_set(l.index_k_norm, ones_n.data(), 0, ones_n.size() * 4);
        }
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::string seed_text = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n";
    std::string big;
    while (big.size() < 8000) big += seed_text;
    auto toks = tokenize_str(vocab, big, true);
    toks.resize(1028); // 1024 prefix + 4 tokens processed in fast sparse mode with 100% block coverage!

    auto eval_logits = [&](bool dense) -> std::vector<float> {
        setenv("LLAMA_QSA_DENSE", dense ? "1" : "0", 1);
        auto cp = llama_context_default_params();
        cp.n_ctx = 2048;
        cp.n_batch = 512;
        cp.n_ubatch = 512;
        cp.n_threads = 8;
        cp.n_threads_batch = 8;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.swa_full = false;
        cp.type_k = kv_t;
        cp.type_v = kv_t;
        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("ctx init failed");
        llama_set_qsa_enabled(ctx, !dense);

        // Prefill first 1024 tokens (in 2 chunks of 512), then 4 tokens (fast sparse kernel at c0=1024!), then 1 decode token!
        for (int off = 0; off < 1024; off += 512) {
            if (llama_decode(ctx, llama_batch_get_one(toks.data() + off, 512)) != 0)
                throw std::runtime_error("prefill failed");
        }
        // Test prefill fast kernel (n_tokens = 3)
        if (llama_decode(ctx, llama_batch_get_one(toks.data() + 1024, 3)) != 0)
            throw std::runtime_error("fast prefill failed");
        // Test decode fast kernel (n_tokens = 1, c0 = 1027 -> own=256, rem=4, earlier=0..255 = 256 blocks = 100%!)
        if (llama_decode(ctx, llama_batch_get_one(toks.data() + 1027, 1)) != 0)
            throw std::runtime_error("fast decode failed");
        llama_synchronize(ctx);

        int n_vocab = llama_vocab_n_tokens(vocab);
        const float * lg = llama_get_logits_ith(ctx, 0);
        std::vector<float> res(lg, lg + n_vocab);
        llama_free(ctx);
        return res;
    };

    auto l_dense = eval_logits(true);
    auto l_qsa   = eval_logits(false);

    double max_diff = 0.0, sum_sq = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    int top_d = 0, top_q = 0;
    int n_nan = 0;
    for (size_t i = 0; i < l_dense.size(); ++i) {
        if (!std::isfinite(l_qsa[i])) { n_nan++; continue; }
        double d = std::abs((double) l_dense[i] - (double) l_qsa[i]);
        if (d > max_diff) max_diff = d;
        sum_sq += d * d;
        dot += (double) l_dense[i] * (double) l_qsa[i];
        n1  += (double) l_dense[i] * (double) l_dense[i];
        n2  += (double) l_qsa[i]   * (double) l_qsa[i];
        if (l_dense[i] > l_dense[top_d]) top_d = (int) i;
        if (l_qsa[i]   > l_qsa[top_q])   top_q = (int) i;
    }
    double rmse = std::sqrt(sum_sq / (double) l_dense.size());
    double cos  = dot / (std::sqrt(n1) * std::sqrt(n2));
    std::cout << "[KERNEL_VERIFY kv=" << kv_str << "] n_nan=" << n_nan
              << " max_abs_diff=" << std::fixed << std::setprecision(6) << max_diff
              << " rmse=" << rmse << " cos=" << std::setprecision(8) << cos
              << " argmax_match=" << (top_d == top_q ? "YES" : "NO")
              << " (dense=" << top_d << " qsa=" << top_q << ")" << std::endl;

    llama_model_free(model);
    llama_backend_free();
    return (n_nan == 0 && cos > 0.999 && top_d == top_q) ? 0 : 2;
}

int main(int argc, char ** argv) {
    try {
        std::string model_path, mode = "dense", module_dir, prompt_file, out_json, kv_str = "q4_0", index_dtype = "f16";
        int n_ctx = 16384, n_batch = 512, n_ubatch = 512, max_gen = 128, topk = 2048, pad_to = 0, n_threads = 8;
        bool verify_kernel = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing arg for " + a);
                return argv[++i];
            };
            if (a == "--model") model_path = next();
            else if (a == "--mode") mode = next();
            else if (a == "--module-dir") module_dir = next();
            else if (a == "--prompt-file") prompt_file = next();
            else if (a == "--out-json") out_json = next();
            else if (a == "--kv-type") kv_str = next();
            else if (a == "--index-dtype") index_dtype = next();
            else if (a == "--n-ctx") n_ctx = std::stoi(next());
            else if (a == "--n-batch") n_batch = std::stoi(next());
            else if (a == "--n-ubatch") n_ubatch = std::stoi(next());
            else if (a == "--max-gen") max_gen = std::stoi(next());
            else if (a == "--topk") topk = std::stoi(next());
            else if (a == "--pad-to-tokens") pad_to = std::stoi(next());
            else if (a == "--threads") n_threads = std::stoi(next());
            else if (a == "--verify-kernel") verify_kernel = true;
            else throw std::runtime_error("unknown arg: " + a);
        }
        if (model_path.empty()) throw std::runtime_error("--model is required");

        if (verify_kernel) {
            return run_verify_kernel(model_path, kv_str);
        }

        const bool use_qsa = (mode == "qsa");
        if (use_qsa) {
            setenv("GLIMMER_QSA_ENABLE", "1", 1);
            setenv("GLIMMER_QSA_TOPK", std::to_string(topk).c_str(), 1);
            setenv("LLAMA_QSA_DENSE", "0", 1);
        } else {
            setenv("GLIMMER_QSA_ENABLE", "0", 1);
            setenv("LLAMA_QSA_DENSE", "1", 1);
        }

        ggml_type kv_t = parse_kv_type(kv_str);

        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = -1;
        mp.load_mtp = false;
        mp.use_extra_bufts = false;

        auto t_load0 = Clock::now();
        auto * model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!model) throw std::runtime_error("model load failed");

        SidecarWeights sidecar;
        if (use_qsa && !module_dir.empty()) {
            load_sidecar_qsa(model, module_dir, index_dtype == "f16", sidecar);
        }
        double load_sec = sec_since(t_load0);

        auto cp = llama_context_default_params();
        cp.n_ctx = (uint32_t) n_ctx;
        cp.n_batch = (uint32_t) n_batch;
        cp.n_ubatch = (uint32_t) n_ubatch;
        cp.n_threads = n_threads;
        cp.n_threads_batch = n_threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.swa_full = false;
        cp.type_k = kv_t;
        cp.type_v = kv_t;

        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("context init failed");
        llama_set_qsa_enabled(ctx, use_qsa);

        const llama_vocab * vocab = llama_model_get_vocab(model);
        std::string prompt_text = "Write a concise Python function implementing Dijkstra's shortest path algorithm.";
        if (!prompt_file.empty()) {
            std::ifstream pf(prompt_file);
            if (!pf) throw std::runtime_error("cannot read prompt file: " + prompt_file);
            std::ostringstream ss;
            ss << pf.rdbuf();
            prompt_text = ss.str();
        }
        auto toks = tokenize_str(vocab, prompt_text, true);

        if (pad_to > 0) {
            if ((int) toks.size() < pad_to) {
                std::vector<llama_token> base = toks;
                if (base.size() > 1) base.erase(base.begin()); // don't repeat BOS
                while ((int) toks.size() < pad_to) {
                    size_t need = std::min(base.size(), (size_t) pad_to - toks.size());
                    toks.insert(toks.end(), base.begin(), base.begin() + need);
                }
            } else if ((int) toks.size() > pad_to) {
                toks.resize(pad_to);
            }
        }
        if ((int) toks.size() + max_gen + 16 > n_ctx) {
            throw std::runtime_error("prompt + max_gen exceeds n_ctx");
        }

        // Prefill
        auto t_prefill0 = Clock::now();
        for (int off = 0; off < (int) toks.size(); ) {
            int cnt = std::min(n_batch, (int) toks.size() - off);
            auto b = llama_batch_get_one(toks.data() + off, cnt);
            if (llama_decode(ctx, b) != 0) throw std::runtime_error("prefill decode failed at off=" + std::to_string(off));
            off += cnt;
        }
        llama_synchronize(ctx);
        double prefill_sec = sec_since(t_prefill0);

        // Greedy decode loop
        const int n_vocab = llama_vocab_n_tokens(vocab);
        std::string generated;
        std::vector<double> step_times;
        step_times.reserve(max_gen);

        auto argmax_last = [&]() -> llama_token {
            const float * lg = llama_get_logits_ith(ctx, -1);
            int best = 0;
            float best_v = lg[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (lg[i] > best_v) { best_v = lg[i]; best = i; }
            }
            return (llama_token) best;
        };

        auto t_dec0 = Clock::now();
        llama_token tok = argmax_last();
        int gen_count = 0;
        for (int step = 0; step < max_gen; ++step) {
            if (llama_vocab_is_eog(vocab, tok)) break;
            generated += detok_piece(vocab, tok);
            gen_count++;
            if (step + 1 >= max_gen) break;

            auto ts = Clock::now();
            auto b = llama_batch_get_one(&tok, 1);
            if (llama_decode(ctx, b) != 0) throw std::runtime_error("decode step failed");
            llama_synchronize(ctx);
            step_times.push_back(sec_since(ts));
            tok = argmax_last();
        }
        double decode_sec = sec_since(t_dec0);
        double steady_decode_sec = 0.0;
        int steady_cnt = 0;
        for (size_t i = (step_times.size() > 8 ? 4 : 0); i < step_times.size(); ++i) {
            steady_decode_sec += step_times[i];
            steady_cnt++;
        }

        size_t free_mem = 0, total_mem = 0;
        ggml_backend_cuda_get_device_memory(0, &free_mem, &total_mem);
        double vram_used_mb = (double) (total_mem - free_mem) / (1024.0 * 1024.0);

        double prefill_tps = (double) toks.size() / std::max(1e-9, prefill_sec);
        double decode_tps  = steady_cnt > 0 ? ((double) steady_cnt / std::max(1e-9, steady_decode_sec))
                                            : ((double) std::max(1, gen_count) / std::max(1e-9, decode_sec));

        std::ostringstream js;
        js << "{\n"
           << "  \"mode\": " << json_escape(mode) << ",\n"
           << "  \"kv_type\": " << json_escape(kv_str) << ",\n"
           << "  \"topk\": " << (use_qsa ? topk : 0) << ",\n"
           << "  \"n_ctx\": " << n_ctx << ",\n"
           << "  \"prompt_tokens\": " << toks.size() << ",\n"
           << "  \"gen_tokens\": " << gen_count << ",\n"
           << "  \"load_sec\": " << std::fixed << std::setprecision(4) << load_sec << ",\n"
           << "  \"prefill_sec\": " << prefill_sec << ",\n"
           << "  \"prefill_tps\": " << std::setprecision(2) << prefill_tps << ",\n"
           << "  \"decode_sec\": " << std::setprecision(4) << decode_sec << ",\n"
           << "  \"decode_tps\": " << std::setprecision(2) << decode_tps << ",\n"
           << "  \"total_sec\": " << std::setprecision(4) << (prefill_sec + decode_sec) << ",\n"
           << "  \"vram_used_mb\": " << std::setprecision(1) << vram_used_mb << ",\n"
           << "  \"text\": " << json_escape(generated) << "\n"
           << "}\n";

        if (!out_json.empty()) {
            auto p = fs::path(out_json).parent_path();
            if (!p.empty()) fs::create_directories(p);
            std::ofstream of(out_json);
            of << js.str();
        }
        std::cout << js.str() << std::flush;

        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
