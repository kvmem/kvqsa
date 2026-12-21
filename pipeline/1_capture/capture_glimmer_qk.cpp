// Capture post-attn-norm X and post-QK-norm NoPE Q/K at all 13 global layers of Muse-Glimmer-1.5-30B.
// Global layers (!is_swa): 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51.
// Usage: capture_glimmer_qk MODEL TEXT_LIST_FILE OUT_DIR MAX_TOKENS_PER_DOC
// Writes OUT_DIR/doc_{idx}/{il}-{x,q,k}.f16 (FP16 binary: x=[T,6656], q=[T,32,128], k=[T,2,128])
// and OUT_DIR/meta.json.

#include "llama.h"
#include "llama-model.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static bool is_global_layer(int il) {
    return il >= 3 && il < 52 && (il - 3) % 4 == 0;
}

static constexpr int N_EMBD    = 6656;
static constexpr int HEAD_DIM  = 128;
static constexpr int N_HEAD_Q  = 32;
static constexpr int N_HEAD_KV = 2;

struct Capture {
    std::map<int, std::vector<uint16_t>> x, q, k;
    std::map<int, long long> nx, nq, nk;
};

static inline void f32_to_f16_append(std::vector<uint16_t> & dst, const float * src, size_t n) {
    size_t old = dst.size();
    dst.resize(old + n);
    ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) (dst.data() + old), (int64_t) n);
}

static bool parse_prefix_il(const std::string & name, const char * prefix, int & il_out) {
    size_t plen = std::strlen(prefix);
    if (name.size() <= plen || name.compare(0, plen, prefix) != 0) return false;
    try {
        size_t pos = 0;
        int v = std::stoi(name.substr(plen), &pos);
        if (pos != name.size() - plen) return false;
        il_out = v;
        return true;
    } catch (...) {
        return false;
    }
}

static bool callback(ggml_tensor * t, bool ask, void * opaque) {
    Capture & c = *(Capture *) opaque;
    std::string name = t->name;
    int il = -1;
    int kind = 0; // 1=x, 2=q, 3=k
    if (parse_prefix_il(name, "attn_norm-", il) && is_global_layer(il) &&
        t->ne[0] == N_EMBD && t->ne[2] == 1 && t->ne[3] == 1 && t->ne[1] > 0) {
        kind = 1;
    } else if (parse_prefix_il(name, "Qcur_normed-", il) && is_global_layer(il) &&
        t->ne[0] == HEAD_DIM && t->ne[1] == N_HEAD_Q && t->ne[3] == 1 && t->ne[2] > 0) {
        kind = 2;
    } else if (parse_prefix_il(name, "Kcur_normed-", il) && is_global_layer(il) &&
        t->ne[0] == HEAD_DIM && t->ne[1] == N_HEAD_KV && t->ne[3] == 1 && t->ne[2] > 0) {
        kind = 3;
    }
    if (ask) return kind != 0;
    if (kind == 0) return true;
    if (t->type != GGML_TYPE_F32) throw std::runtime_error("unexpected non-F32 tensor: " + name);

    std::vector<unsigned char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());

    if (kind == 1) {
        const int tokens = (int) t->ne[1];
        auto & out = c.x[il];
        for (int i = 0; i < tokens; ++i) {
            const float * row = (const float *) (raw.data() + (size_t) i * t->nb[1]);
            f32_to_f16_append(out, row, N_EMBD);
        }
        c.nx[il] += tokens;
    } else if (kind == 2) {
        const int tokens = (int) t->ne[2];
        auto & out = c.q[il];
        for (int i = 0; i < tokens; ++i) {
            const float * row = (const float *) (raw.data() + (size_t) i * t->nb[2]);
            f32_to_f16_append(out, row, (size_t) HEAD_DIM * N_HEAD_Q);
        }
        c.nq[il] += tokens;
    } else if (kind == 3) {
        const int tokens = (int) t->ne[2];
        auto & out = c.k[il];
        for (int i = 0; i < tokens; ++i) {
            const float * row = (const float *) (raw.data() + (size_t) i * t->nb[2]);
            f32_to_f16_append(out, row, (size_t) HEAD_DIM * N_HEAD_KV);
        }
        c.nk[il] += tokens;
    }
    return true;
}

static std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text) {
    int n = -llama_tokenize(vocab, text.c_str(), (int) text.size(), nullptr, 0, true, true);
    if (n <= 0) throw std::runtime_error("tokenize size failed");
    std::vector<llama_token> toks(n);
    int got = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), n, true, true);
    if (got < 0) throw std::runtime_error("tokenize failed");
    toks.resize(got);
    return toks;
}

int main(int argc, char ** argv) {
    try {
        if (argc < 5) {
            throw std::runtime_error("Usage: capture_glimmer_qk MODEL TEXT_LIST_FILE OUT_DIR MAX_TOKENS_PER_DOC");
        }
        std::string model_path = argv[1];
        std::string list_path  = argv[2];
        fs::path out_dir       = argv[3];
        int max_toks           = std::stoi(argv[4]);
        max_toks               = (max_toks / 4) * 4; // exact multiple of block size r=4

        std::vector<std::string> doc_paths;
        {
            std::ifstream lf(list_path);
            if (!lf) throw std::runtime_error("cannot open list file: " + list_path);
            std::string line;
            while (std::getline(lf, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty() && line[0] != '#') doc_paths.push_back(line);
            }
        }
        if (doc_paths.empty()) throw std::runtime_error("no documents in list file");

        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = -1;
        mp.load_mtp = false;
        mp.use_extra_bufts = false;
        auto * model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!model) throw std::runtime_error("model load failed");
        const llama_vocab * vocab = llama_model_get_vocab(model);

        Capture cap;
        auto cp = llama_context_default_params();
        cp.n_ctx = (uint32_t) (max_toks + 256);
        cp.n_batch = 512;
        cp.n_ubatch = 512;
        cp.n_threads = 8;
        cp.n_threads_batch = 8;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.cb_eval = callback;
        cp.cb_eval_user_data = &cap;

        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("context init failed");

        fs::create_directories(out_dir);
        std::ostringstream meta;
        meta << "{\n  \"n_embd\": " << N_EMBD << ", \"head_dim\": " << HEAD_DIM
             << ", \"n_head_q\": " << N_HEAD_Q << ", \"n_head_kv\": " << N_HEAD_KV
             << ", \"layers\": [3,7,11,15,19,23,27,31,35,39,43,47,51],\n  \"docs\": [\n";

        for (size_t di = 0; di < doc_paths.size(); ++di) {
            std::ifstream tf(doc_paths[di]);
            if (!tf) throw std::runtime_error("cannot read doc: " + doc_paths[di]);
            std::ostringstream ss;
            ss << tf.rdbuf();
            auto toks = tokenize_text(vocab, ss.str());
            if ((int) toks.size() < 256) throw std::runtime_error("doc too short: " + doc_paths[di]);
            int n = std::min((int) toks.size(), max_toks);
            n = (n / 4) * 4;
            toks.resize(n);

            cap.x.clear(); cap.q.clear(); cap.k.clear();
            cap.nx.clear(); cap.nq.clear(); cap.nk.clear();
            llama_memory_clear(llama_get_memory(ctx), true);

            for (int off = 0; off < n; ) {
                int cnt = std::min(512, n - off);
                auto b = llama_batch_get_one(toks.data() + off, cnt);
                if (llama_decode(ctx, b) != 0) throw std::runtime_error("llama_decode failed");
                off += cnt;
            }
            llama_synchronize(ctx);

            if (cap.x.size() != 13 || cap.q.size() != 13 || cap.k.size() != 13) {
                throw std::runtime_error("expected 13 global layers, got x=" + std::to_string(cap.x.size()) +
                                         " q=" + std::to_string(cap.q.size()) + " k=" + std::to_string(cap.k.size()));
            }
            fs::path ddir = out_dir / ("doc_" + std::to_string(di));
            fs::create_directories(ddir);
            for (int il = 3; il < 52; il += 4) {
                if (cap.nx[il] != n || cap.nq[il] != n || cap.nk[il] != n) {
                    throw std::runtime_error("token count mismatch at layer " + std::to_string(il));
                }
                auto write_bin = [&](const std::string & fn, const std::vector<uint16_t> & v) {
                    std::ofstream f(ddir / fn, std::ios::binary);
                    f.write((const char *) v.data(), (std::streamsize) v.size() * 2);
                    if (!f) throw std::runtime_error("write failed: " + fn);
                };
                write_bin(std::to_string(il) + "-x.f16", cap.x[il]);
                write_bin(std::to_string(il) + "-q.f16", cap.q[il]);
                write_bin(std::to_string(il) + "-k.f16", cap.k[il]);
            }
            std::cout << "[CAPTURED] doc_" << di << " tokens=" << n << " path=" << doc_paths[di] << std::endl;
            meta << "    {\"id\": " << di << ", \"tokens\": " << n << ", \"path\": \"" << doc_paths[di] << "\"}"
                 << (di + 1 < doc_paths.size() ? "," : "") << "\n";
        }
        meta << "  ]\n}\n";
        std::ofstream mf(out_dir / "meta.json");
        mf << meta.str();

        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        std::cout << "CAPTURE_GLIMMER_ALL_DONE" << std::endl;
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
