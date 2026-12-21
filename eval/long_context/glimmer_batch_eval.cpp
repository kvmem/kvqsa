// glimmer_batch_eval: Zero-reload batch evaluator for authoritative long-context benchmarks
// (LongBench-v2, InfiniteBench En.MC, NVIDIA RULER-128K) on Muse-Glimmer-1.5-30B (Dense vs QSA).
// Reads a manifest TSV/file list or simple binary/text records? Even cleaner: reads a directory of
// pre-split prompt files + metadata TSV (`uid \t max_gen \t prompt_path`) so zero JSON parser is needed in C++!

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

struct SidecarWeights {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ~SidecarWeights() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static void load_sidecar_qsa(llama_model * model, const fs::path & dir, SidecarWeights & holder) {
    const int64_t n_embd = model->hparams.n_embd;
    const int64_t d      = model->hparams.indexer_head_size;
    const int64_t nh     = model->hparams.indexer_n_head;
    if (d != 128 || nh != 4) throw std::runtime_error("unexpected indexer dims");
    if (model->layers[3].index_q_proj != nullptr) return;

    ggml_init_params p = { ggml_tensor_overhead() * 64, nullptr, true };
    holder.ctx = ggml_init(p);
    for (int il = 3; il < 52; il += 4) {
        auto & l = model->layers.at(il);
        l.index_q_proj = ggml_new_tensor_2d(holder.ctx, GGML_TYPE_F16, n_embd, d * nh);
        l.index_k_proj = ggml_new_tensor_2d(holder.ctx, GGML_TYPE_F16, n_embd, d);
        l.index_q_norm = ggml_new_tensor_1d(holder.ctx, GGML_TYPE_F32, d);
        l.index_k_norm = ggml_new_tensor_1d(holder.ctx, GGML_TYPE_F32, d);
    }
    holder.buf = ggml_backend_alloc_ctx_tensors_from_buft(holder.ctx, ggml_backend_dev_buffer_type(model->dev_layer(3)));

    auto upload = [&](ggml_tensor * t, const fs::path & path) {
        size_t ne = (size_t) ggml_nelements(t);
        std::vector<float> f32(ne);
        std::ifstream f(path, std::ios::binary);
        f.read((char *) f32.data(), (std::streamsize) ne * 4);
        if (!f) throw std::runtime_error("read failed: " + path.string());
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, f32.data(), 0, ne * 4);
        } else {
            std::vector<ggml_fp16_t> f16(ne);
            ggml_fp32_to_fp16_row(f32.data(), f16.data(), (int64_t) ne);
            ggml_backend_tensor_set(t, f16.data(), 0, ne * 2);
        }
    };
    for (int il = 3; il < 52; il += 4) {
        auto & l = model->layers.at(il);
        upload(l.index_q_proj, dir / (std::to_string(il) + "-query.f32"));
        upload(l.index_k_proj, dir / (std::to_string(il) + "-key.f32"));
        upload(l.index_q_norm, dir / (std::to_string(il) + "-query_norm.f32"));
        upload(l.index_k_norm, dir / (std::to_string(il) + "-key_norm.f32"));
    }
}

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & s) {
    int n = -llama_tokenize(vocab, s.c_str(), (int) s.size(), nullptr, 0, true, true);
    if (n <= 0) throw std::runtime_error("tokenize size failed");
    std::vector<llama_token> toks(n);
    int got = llama_tokenize(vocab, s.c_str(), (int) s.size(), toks.data(), n, true, true);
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

int main(int argc, char ** argv) {
    try {
        std::string model_path, mode = "dense", module_dir, tsv_path, out_jsonl;
        int n_ctx = 262144, n_batch = 512, n_ubatch = 512, topk = 2048, n_threads = 8;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing arg for " + a);
                return argv[++i];
            };
            if (a == "--model") model_path = next();
            else if (a == "--mode") mode = next();
            else if (a == "--module-dir") module_dir = next();
            else if (a == "--tsv") tsv_path = next();
            else if (a == "--out-jsonl") out_jsonl = next();
            else if (a == "--n-ctx") n_ctx = std::stoi(next());
            else if (a == "--topk") topk = std::stoi(next());
            else throw std::runtime_error("unknown arg: " + a);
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

        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = -1;
        mp.load_mtp = false;
        mp.use_extra_bufts = false;

        auto * model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!model) throw std::runtime_error("model load failed");

        SidecarWeights sidecar;
        if (use_qsa && !module_dir.empty()) {
            load_sidecar_qsa(model, module_dir, sidecar);
        }

        auto cp = llama_context_default_params();
        cp.n_ctx = (uint32_t) n_ctx;
        cp.n_batch = (uint32_t) n_batch;
        cp.n_ubatch = (uint32_t) n_ubatch;
        cp.n_threads = n_threads;
        cp.n_threads_batch = n_threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.swa_full = false;
        cp.type_k = GGML_TYPE_Q4_0;
        cp.type_v = GGML_TYPE_Q4_0;

        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("ctx init failed");
        llama_set_qsa_enabled(ctx, use_qsa);

        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);

        auto argmax_last = [&]() -> llama_token {
            const float * lg = llama_get_logits_ith(ctx, -1);
            int best = 0;
            float best_v = lg[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (lg[i] > best_v) { best_v = lg[i]; best = i; }
            }
            return (llama_token) best;
        };

        std::ifstream tf(tsv_path);
        if (!tf) throw std::runtime_error("cannot open tsv: " + tsv_path);
        auto out_p = fs::path(out_jsonl).parent_path();
        if (!out_p.empty()) fs::create_directories(out_p);
        std::ofstream of(out_jsonl);

        std::string line;
        int done_cnt = 0;
        while (std::getline(tf, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string uid, mg_s, ppath;
            if (!std::getline(iss, uid, '\t') || !std::getline(iss, mg_s, '\t') || !std::getline(iss, ppath, '\t')) {
                continue;
            }
            int max_gen = std::stoi(mg_s);
            std::ifstream pf(ppath);
            std::ostringstream ss;
            ss << pf.rdbuf();
            auto toks = tokenize_str(vocab, ss.str());

            // Official LongBench-v2 middle-truncation if tokenized length exceeds n_ctx budget
            int max_prompt = n_ctx - max_gen - 64;
            if ((int) toks.size() > max_prompt) {
                int head = max_prompt / 2;
                int tail = max_prompt - head;
                std::vector<llama_token> trunc;
                trunc.reserve(max_prompt);
                trunc.insert(trunc.end(), toks.begin(), toks.begin() + head);
                trunc.insert(trunc.end(), toks.end() - tail, toks.end());
                toks.swap(trunc);
            }

            llama_memory_clear(llama_get_memory(ctx), true);

            auto t_pre0 = Clock::now();
            for (int off = 0; off < (int) toks.size(); ) {
                int cnt = std::min(n_batch, (int) toks.size() - off);
                if (llama_decode(ctx, llama_batch_get_one(toks.data() + off, cnt)) != 0) {
                    throw std::runtime_error("prefill failed on " + uid);
                }
                off += cnt;
            }
            llama_synchronize(ctx);
            double prefill_sec = sec_since(t_pre0);

            auto t_dec0 = Clock::now();
            llama_token tok = argmax_last();
            std::string gen;
            int gcnt = 0;
            for (int step = 0; step < max_gen; ++step) {
                if (llama_vocab_is_eog(vocab, tok)) break;
                gen += detok_piece(vocab, tok);
                gcnt++;
                if (step + 1 >= max_gen) break;
                if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) {
                    throw std::runtime_error("decode failed on " + uid);
                }
                llama_synchronize(ctx);
                tok = argmax_last();
            }
            double decode_sec = sec_since(t_dec0);
            double prefill_tps = (double) toks.size() / std::max(1e-9, prefill_sec);
            double decode_tps  = (double) std::max(1, gcnt) / std::max(1e-9, decode_sec);

            of << "{\"uid\":" << json_escape(uid)
               << ",\"mode\":" << json_escape(mode)
               << ",\"prompt_tokens\":" << toks.size()
               << ",\"gen_tokens\":" << gcnt
               << ",\"prefill_sec\":" << std::fixed << std::setprecision(4) << prefill_sec
               << ",\"prefill_tps\":" << std::setprecision(2) << prefill_tps
               << ",\"decode_sec\":" << std::setprecision(4) << decode_sec
               << ",\"decode_tps\":" << std::setprecision(2) << decode_tps
               << ",\"text\":" << json_escape(gen) << "}\n" << std::flush;

            done_cnt++;
            std::cout << "[" << mode << " #" << done_cnt << "] " << uid
                      << " tok=" << toks.size() << " prefill=" << std::setprecision(1) << prefill_tps
                      << " t/s decode=" << std::setprecision(2) << decode_tps
                      << " t/s pred=" << gen.substr(0, 40) << std::endl;
        }

        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        std::cout << "BATCH_EVAL_DONE mode=" << mode << " count=" << done_cnt << std::endl;
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
