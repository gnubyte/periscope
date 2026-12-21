// Parity harness: llama.cpp's qwen4exp PLE (engram) n-gram row addressing, compiled on its own.
//
// The functions between the "BEGIN COPY" / "END COPY" markers are copied verbatim from llama.cpp
// (https://github.com/ggml-org/llama.cpp) at commit 6a72ead8115d17ffe8d37bd32d49cd1135548f96 (master on
// 2026-12-21). The hash and window code is identical in tag b12973 (59b716523f1ba73be12a9f0f51eb4c072b7fa523),
// whose set_input only lacks the no-memory branch (it always reads predecessors from the KV cells).
//
//   src/models/qwen4exp.cpp     1608-1634  class llm_graph_input_qwen4exp_ple
//                               1636-1719  llm_graph_input_qwen4exp_ple::set_input   (the hash)
//                                117-128   load_arch_hparams: ple_embd_token, ple_n_heads
//   src/llama-kv-cache.cpp      2159-2216  llama_kv_cache::get_prev_tokens           (predecessors from KV cells)
//                               1189-1208  llama_kv_cache::apply_ubatch: the ext.tok each cell records
//   src/llama-kv-cells.h         396-411   llama_kv_cells::seq_pos_tok_le
//
// Everything outside the markers is a minimal stand-in for the llama.cpp types those functions touch
// (llama_hparams, llama_ubatch, llama_kv_cells, llama_kv_cache, the KV context) plus a main() that feeds test
// cases. The only edits inside the copied code are noted with "HARNESS:" comments: the prefetch call and the
// ggml_backend_tensor_set at the end of set_input become a copy into a std::vector, and the KV context's
// static_cast in can_reuse is dropped together with that method.
//
// Input on stdin, whitespace separated, any number of cases until EOF:
//   ngram_size heads_per_ngram eos_token_id image_token_id
//   multipliers[ngram_size]   head_offsets[n_heads]   head_vocab_sizes[n_heads]
//   mode ubatch_size           (mode 0: no memory, every sequence interleaved in one ubatch;
//                               mode 1: KV cache, each sequence fed in ubatches of ubatch_size tokens)
//   n_seqs, then per sequence: T, tokens[T], types[T] (0 = token, 1 = embedding/image position)
// Output: per case, per sequence, per position, one line with n_heads row ids.
//
// ---------------------------------------------------------------------------------------------------------------
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// ---------------------------------------------------------------------------------------------------------------

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

// ---- stand-ins: include/llama.h, src/llama-hparams.h -------------------------------------------------------------
typedef int32_t llama_pos;
typedef int32_t llama_token;
typedef int32_t llama_seq_id;
#define LLAMA_TOKEN_NULL -1
#define LLAMA_MAX_SEQ 64
#define LLAMA_MAX_PLE_NGRAM 8
#define LLAMA_MAX_PLE_HEADS 64
#define GGML_ASSERT(x) do { if (!(x)) { fprintf(stderr, "GGML_ASSERT(%s) failed\n", #x); exit(3); } } while (0)

struct llama_hparams {   // the fields the PLE code reads, same names and types as src/llama-hparams.h
    uint32_t ple_ngram_size      = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_n_heads         = 0;
    uint32_t ple_eos_token_id    = 0;
    uint32_t ple_image_token_id  = 0;
    llama_token ple_embd_token   = LLAMA_TOKEN_NULL;
    std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>  ple_layer_multipliers = {};
    std::array<uint32_t, LLAMA_MAX_PLE_HEADS>  ple_head_offsets      = {};
    std::array<uint32_t, LLAMA_MAX_PLE_HEADS>  ple_head_vocab_sizes  = {};
};

struct llama_model {
    llama_hparams hparams;
};

// ---- stand-in: src/llama-batch.h llama_ubatch (fields used) --------------------------------------------------------
struct llama_ubatch {
    bool is_mixed() const {
        return type != nullptr;
    }
    uint32_t        n_tokens;
    llama_token  *  token;
    llama_pos    *  pos;
    int32_t      *  n_seq_id;
    llama_seq_id ** seq_id;
    int8_t       *  type;
};

// ---- stand-in: src/llama-kv-cells.h (only what seq_pos_tok_le needs) -----------------------------------------------
struct llama_kv_cell_ext {
    llama_token tok = LLAMA_TOKEN_NULL;
};

class llama_kv_cells {
public:
    std::vector<llama_kv_cell_ext> ext;
    std::set<std::pair<llama_pos, uint32_t>> seq_pos[LLAMA_MAX_SEQ];

    // BEGIN COPY src/llama-kv-cells.h:396-411 (with the comment line above it, 395)
    // the token of the cell of sequence seq_id at the largest position <= p
    // when several cells share that position, the one with the highest index wins
    // return LLAMA_TOKEN_NULL if the sequence has no cell at or before p
    // note: used by n-gram input embeddings to recover the tokens preceding a ubatch
    llama_token seq_pos_tok_le(llama_seq_id seq_id, llama_pos p) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        auto it = sp.upper_bound({ p, std::numeric_limits<uint32_t>::max() });
        if (it == sp.begin()) {
            return LLAMA_TOKEN_NULL;
        }

        return ext[(--it)->second].tok;
    }
    // END COPY
};

// ---- stand-in: src/llama-kv-cache.h (one stream) -------------------------------------------------------------------
class llama_kv_cache {
public:
    const llama_hparams & hparams;
    std::vector<llama_kv_cells> v_cells;
    std::vector<uint32_t> seq_to_stream;

    explicit llama_kv_cache(const llama_hparams & hp) : hparams(hp), v_cells(1), seq_to_stream(LLAMA_MAX_SEQ, 0) {}

    // what apply_ubatch() records per cell: append the ubatch's tokens as new cells
    void apply_ubatch(const llama_ubatch & ubatch) {
        auto & cells = v_cells[0];
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const uint32_t idx = (uint32_t) cells.ext.size();
            cells.ext.emplace_back();
            // BEGIN COPY src/llama-kv-cache.cpp:1189-1208 (M-RoPE x/y fields dropped, ext_set is a plain store)
            if (ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (false) { // HARNESS: is_pos_2d() x/y fields not modelled
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext[idx] = ext; // HARNESS: ext_set
            }
            // END COPY
            const llama_seq_id seq_id = ubatch.seq_id[i][0];
            cells.seq_pos[seq_id].insert({ ubatch.pos[i], idx });
        }
    }

    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;
};

// BEGIN COPY src/llama-kv-cache.cpp:2159-2216
void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}
// END COPY

class llama_kv_cache_context {
public:
    const llama_kv_cache * kv;
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
        kv->get_prev_tokens(ubatch, n, res);   // src/llama-kv-cache.cpp:3299-3301
    }
};

struct ggml_tensor_stub {   // HARNESS: the I32 rows tensor becomes a vector
    std::vector<int32_t> data;
};

struct llm_graph_input_i {
    virtual ~llm_graph_input_i() = default;
    virtual void set_input(const llama_ubatch * ubatch) = 0;
};

// BEGIN COPY src/models/qwen4exp.cpp:1608-1634 (can_reuse dropped; rows is a vector)
// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor_stub rows;   // I32 [ple_n_heads * n_tokens]   (HARNESS: was ggml_tensor *)

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};
// END COPY

// BEGIN COPY src/models/qwen4exp.cpp:1636-1719
void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    // HARNESS: llama_prefetch_rows(per_layer_tok_embd, ...) removed

    rows.data = idx; // HARNESS: was ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}
// END COPY

// ---- driver ---------------------------------------------------------------------------------------------------------
template <typename T> static bool rd(T & v) { return static_cast<bool>(std::cin >> v); }

int main() {
    std::ios::sync_with_stdio(false);
    uint64_t ngram, per_gram, eos, img;
    while (rd(ngram)) {
        if (!rd(per_gram) || !rd(eos) || !rd(img)) { fprintf(stderr, "bad header\n"); return 2; }
        llama_model model;
        auto & hp = model.hparams;
        hp.ple_ngram_size      = (uint32_t) ngram;
        hp.ple_heads_per_ngram = (uint32_t) per_gram;
        hp.ple_eos_token_id    = (uint32_t) eos;
        hp.ple_image_token_id  = (uint32_t) img;
        // BEGIN COPY src/models/qwen4exp.cpp:117-119,123,127 (the derived fields; range checks are the loader's)
        hp.ple_embd_token = hp.ple_image_token_id != 0
            ? (llama_token) hp.ple_image_token_id
            : (llama_token) hp.ple_eos_token_id;
        const uint64_t ple_n_heads = (uint64_t)(hp.ple_ngram_size - 1) * hp.ple_heads_per_ngram;
        hp.ple_n_heads  = (uint32_t) ple_n_heads;
        // END COPY
        if (ngram < 2 || ngram > LLAMA_MAX_PLE_NGRAM || ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            fprintf(stderr, "spec out of range\n"); return 2;
        }
        for (uint64_t j = 0; j < ngram; ++j) { if (!rd(hp.ple_layer_multipliers[j])) return 2; }
        for (uint32_t h = 0; h < hp.ple_n_heads; ++h) { uint64_t v; if (!rd(v)) return 2; hp.ple_head_offsets[h] = (uint32_t) v; }
        for (uint32_t h = 0; h < hp.ple_n_heads; ++h) { uint64_t v; if (!rd(v)) return 2; hp.ple_head_vocab_sizes[h] = (uint32_t) v; }

        int mode, ub_size, n_seqs;
        if (!rd(mode) || !rd(ub_size) || !rd(n_seqs) || n_seqs < 1 || n_seqs > LLAMA_MAX_SEQ) { fprintf(stderr, "bad mode\n"); return 2; }
        std::vector<std::vector<llama_token>> toks(n_seqs);
        std::vector<std::vector<int8_t>> types(n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            int T; if (!rd(T) || T < 0) return 2;
            toks[s].resize(T); types[s].resize(T);
            for (int k = 0; k < T; ++k) { if (!rd(toks[s][k])) return 2; }
            for (int k = 0; k < T; ++k) { int t; if (!rd(t)) return 2; types[s][k] = (int8_t) t; }
        }
        std::vector<std::vector<std::vector<int32_t>>> res(n_seqs);
        const uint32_t nh = hp.ple_n_heads;

        // a ubatch over the given (seq, position) list; type is null unless some row is an embedding (mixed batch)
        auto run = [&](const std::vector<std::pair<int, int>> & items, const llama_kv_cache_context * mctx) {
            const uint32_t n = (uint32_t) items.size();
            std::vector<llama_token> tk(n); std::vector<llama_pos> ps(n); std::vector<int32_t> nsid(n, 1);
            std::vector<llama_seq_id> sid(n); std::vector<llama_seq_id *> sidp(n); std::vector<int8_t> ty(n);
            bool any_embd = false;
            for (uint32_t i = 0; i < n; ++i) {
                tk[i] = toks[items[i].first][items[i].second]; ps[i] = items[i].second;
                sid[i] = items[i].first; ty[i] = types[items[i].first][items[i].second]; any_embd |= ty[i] != 0;
            }
            for (uint32_t i = 0; i < n; ++i) sidp[i] = &sid[i];
            llama_ubatch ub { n, tk.data(), ps.data(), nsid.data(), sidp.data(), any_embd ? ty.data() : nullptr };
            if (mctx) const_cast<llama_kv_cache *>(mctx->kv)->apply_ubatch(ub);   // cells first, as in llama.cpp
            llm_graph_input_qwen4exp_ple inp(model, mctx);
            inp.set_input(&ub);
            for (uint32_t i = 0; i < n; ++i) {
                auto & r = res[items[i].first];
                if ((int) r.size() <= items[i].second) r.resize(items[i].second + 1);
                r[items[i].second].assign(inp.rows.data.begin() + i * nh, inp.rows.data.begin() + (i + 1) * nh);
            }
        };

        if (mode == 0) {
            std::vector<std::pair<int, int>> items;   // round-robin interleave of all sequences in one ubatch
            size_t longest = 0; for (auto & t : toks) longest = std::max(longest, t.size());
            for (size_t k = 0; k < longest; ++k)
                for (int s = 0; s < n_seqs; ++s)
                    if (k < toks[s].size()) items.push_back({ s, (int) k });
            if (!items.empty()) run(items, nullptr);
        } else {
            if (ub_size < 1) { fprintf(stderr, "bad ubatch size\n"); return 2; }
            llama_kv_cache kv(hp);
            llama_kv_cache_context ctx { &kv };
            for (int s = 0; s < n_seqs; ++s) {
                for (int k0 = 0; k0 < (int) toks[s].size(); k0 += ub_size) {
                    std::vector<std::pair<int, int>> items;
                    for (int k = k0; k < std::min<int>(k0 + ub_size, (int) toks[s].size()); ++k) items.push_back({ s, k });
                    run(items, &ctx);
                }
            }
        }
        for (int s = 0; s < n_seqs; ++s) {
            for (size_t k = 0; k < toks[s].size(); ++k) {
                for (uint32_t h = 0; h < nh; ++h) printf(h ? " %d" : "%d", res[s][k][h]);
                printf("\n");
            }
        }
    }
    return 0;
}
