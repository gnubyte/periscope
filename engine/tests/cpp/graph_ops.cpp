// Runs the operations of ggml, one small graph each, on ggml's own CPU code with random inputs, and writes down the
// graph (as engine/native/periscope_graph.cpp does), the inputs and the result. graph_ops_test.py compares graph/ops.py
// with them.
//
//     g++ -O1 -std=c++17 -I LLAMA_CPP/ggml/include tests/cpp/graph_ops.cpp -o graph_ops \
//         -L LLAMA_CPP/build/bin -lggml-base -lggml-cpu -lggml -Wl,-rpath,LLAMA_CPP/build/bin
//     ./graph_ops cases && python tests/graph_ops_test.py pack cases      # -> tests/fixtures/graph_ops.npz
//
// The fixture was made with llama.cpp d0a75b3. gelu and its gated kin look their values up in a table with 16-bit
// numbers there.
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

typedef ggml_tensor * T;
typedef std::initializer_list<int64_t> L;
static ggml_context * C;
static FILE *OUT, *BIN;
static size_t POS = 0;
static int N = 0;
static std::mt19937 R(7);

// ---- inputs: multiples of 1/64, so that the file packs well
static float unit() { return (float)(R() % 4096) / 4096.f; }
static T vals(L ne, const std::vector<float> & v, ggml_type ty = GGML_TYPE_F32) {
    std::vector<int64_t> n(ne);
    T t = ggml_new_tensor(C, ty, (int)n.size(), n.data());
    for (size_t i = 0; i < v.size(); ++i) {
        switch (ty) {
        case GGML_TYPE_F32:
            ((float *)t->data)[i] = v[i];
            break;
        case GGML_TYPE_F16:
            ((ggml_fp16_t *)t->data)[i] = ggml_fp32_to_fp16(v[i]);
            break;
        case GGML_TYPE_I32:
            ((int32_t *)t->data)[i] = (int32_t)v[i];
            break;
        case GGML_TYPE_I64:
            ((int64_t *)t->data)[i] = (int64_t)v[i];
            break;
        default:
            abort();
        }
    }
    return t;
}
static size_t count(L ne) {
    size_t n = 1;
    for (auto k : ne) n *= k;
    return n;
}
static T nt(ggml_type ty, L ne) { return vals(ne, {}, ty); }
static T r(L ne, float lo = -2, float hi = 2, ggml_type ty = GGML_TYPE_F32) {
    std::vector<float> v(count(ne));
    for (auto & x : v) x = std::round((lo + (hi - lo) * unit()) * 64) / 64;
    return vals(ne, v, ty);
}
static T h(L ne, float lo = -2, float hi = 2) { return r(ne, lo, hi, GGML_TYPE_F16); }
static T ints(L ne, int lo, int hi, ggml_type ty = GGML_TYPE_I32) {
    std::vector<float> v(count(ne));
    for (auto & x : v) x = (float)(lo + (int)(R() % (hi - lo)));
    return vals(ne, v, ty);
}
// k different numbers below n in every row
static T perms(int64_t n, int64_t k, int64_t rows, ggml_type ty = GGML_TYPE_I32) {
    std::vector<float> v;
    for (int j = 0; j < rows; ++j) {
        std::vector<int> p(n);
        for (int i = 0; i < n; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), R);
        for (int i = 0; i < k; ++i) v.push_back((float)p[i]);
    }
    return vals({k, rows}, v, ty);
}
static T mask(L ne, float p = 0.3, ggml_type ty = GGML_TYPE_F32) {
    std::vector<float> v(count(ne));
    for (size_t i = 0; i < v.size(); ++i) v[i] = i % *ne.begin() != 0 && unit() < p ? -INFINITY : 0;
    return vals(ne, v, ty);
}

// ---- writing a case down
static void save(const void * d, size_t z) {
    static const char pad[64] = {0};
    const size_t e = (64 - z % 64) % 64;
    fwrite(d, 1, z, BIN);
    fwrite(pad, 1, e, BIN);
    POS += z + e;
}
static void done(const char * name, T out) {
    ggml_cgraph * g = ggml_new_graph(C);
    ggml_build_forward_expand(g, out);
    std::unordered_map<const ggml_tensor *, int> id;
    std::vector<const ggml_tensor *> all;
    std::function<void(const ggml_tensor *)> go = [&](const ggml_tensor * t) {
        if (!t || id.count(t)) return;
        go(t->view_src);
        for (auto * s : t->src)
            if (s != t) go(s);
        if (id.count(t)) return;
        id[t] = (int)all.size();
        all.push_back(t);
    };
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) go(ggml_graph_node(g, i));
    fprintf(OUT, "%s{\"case\":\"%s\",\"logits\":%d,\"tensors\":[", N++ ? ",\n" : "", name, id[out]);
    for (size_t i = 0; i < all.size(); ++i) {
        auto * t = all[i];
        fprintf(OUT, "%s{\"i\":%zu,\"op\":\"%s\",\"name\":\"\",\"type\":\"%s\"", i ? "," : "", i, ggml_op_desc(t),
                ggml_type_name(t->type));
        fprintf(OUT, ",\"ne\":[%lld,%lld,%lld,%lld]", (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                (long long)t->ne[3]);
        fprintf(OUT, ",\"nb\":[%zu,%zu,%zu,%zu],\"src\":[", t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
        int last = -1;
        for (int s = 0; s < GGML_MAX_SRC; ++s)
            if (t->src[s]) last = s;
        for (int s = 0; s <= last; ++s)
            fprintf(OUT, "%s%d", s ? "," : "", t->src[s] && t->src[s] != t ? id[t->src[s]] : -1);
        fprintf(OUT, "]");
        if (t->view_src) fprintf(OUT, ",\"view\":%d,\"offs\":%zu", id[t->view_src], t->view_offs);
        if (t->op == GGML_OP_NONE && !t->view_src) {
            fprintf(OUT, ",\"at\":%zu,\"size\":%zu,\"use\":\"input\"", POS, ggml_nbytes(t));
            save(t->data, ggml_nbytes(t));
        }
        last = -1;
        for (int k = 0; k < (int)(GGML_MAX_OP_PARAMS / 4); ++k)
            if (t->op_params[k]) last = k;
        fprintf(OUT, ",\"p\":[");
        for (int k = 0; k <= last; ++k) fprintf(OUT, "%s%d", k ? "," : "", t->op_params[k]);
        fprintf(OUT, "]}");
    }
    if (ggml_graph_compute_with_ctx(C, g, 1) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s failed\n", name);
        exit(1);
    }
    const size_t z = ggml_type_size(out->type);
    std::vector<char> v(ggml_nelements(out) * z);
    size_t o = 0;
    for (int64_t d = 0; d < out->ne[3]; ++d)
        for (int64_t c = 0; c < out->ne[2]; ++c)
            for (int64_t b = 0; b < out->ne[1]; ++b)
                for (int64_t a = 0; a < out->ne[0]; ++a, o += z)
                    memcpy(&v[o], (char *)out->data + a * out->nb[0] + b * out->nb[1] + c * out->nb[2] + d * out->nb[3],
                           z);
    fprintf(OUT, "],\"out\":%zu}", POS);
    save(v.data(), o);
}
#define DO(name, ...)                                                                                                  \
    {                                                                                                                  \
        C = ggml_init({(size_t)64 << 20, nullptr, false});                                                             \
        done(name, __VA_ARGS__);                                                                                       \
        ggml_free(C);                                                                                                  \
    }

int main(int, char ** argv) {
    std::string o = argv[1];
    OUT = fopen((o + ".json").c_str(), "w");
    BIN = fopen((o + ".bin").c_str(), "wb");
    fprintf(OUT, "[");
    ggml_cpu_init();
// --- two sources, broadcast over the first
#define PAIR(nm, f, lo)                                                                                                \
    DO(nm, f(C, r({5, 4, 3, 2}), r({5, 4, 3, 2}, lo, 2)))                                                              \
    DO(nm " row", f(C, r({5, 4, 3, 2}), r({5}, lo, 2)))                                                                \
        DO(nm " column", f(C, r({5, 4, 3, 2}), r({1, 4, 1, 2}, lo, 2)))                                                \
            DO(nm " tiled", f(C, r({6, 4, 3}), r({3, 2, 3}, lo, 2)))
    PAIR("add", ggml_add, -2)
    PAIR("sub", ggml_sub, -2)
    PAIR("mul", ggml_mul, -2)
    PAIR("div", ggml_div, 0.5f)
    DO("add inplace", ggml_add_inplace(C, r({5, 4}), r({5})))
    DO("mul transposed", ggml_mul(C, ggml_cont(C, ggml_transpose(C, r({5, 4}))), r({4})))
    DO("add f16", ggml_add(C, h({5, 4}), r({5, 4})))
    DO("add cast", ggml_add_cast(C, h({5, 4}), r({5, 4}), GGML_TYPE_F32))
    DO("mul f16", ggml_mul(C, h({5, 4}), h({5, 4})))
// --- one source
#define ONE(nm, f, lo, hi) DO(nm, f(C, r({11, 3, 2, 2}, lo, hi)))
    ONE("abs", ggml_abs, -3, 3)
    ONE("sgn", ggml_sgn, -3, 3)
    ONE("neg", ggml_neg, -3, 3)
    ONE("step", ggml_step, -3, 3)
    ONE("tanh", ggml_tanh, -3, 3)
    ONE("elu", ggml_elu, -3, 3)
    ONE("relu", ggml_relu, -3, 3)
    ONE("sigmoid", ggml_sigmoid, -3, 3)
    ONE("gelu", ggml_gelu, -12, 12)
    ONE("gelu_erf", ggml_gelu_erf, -4, 4)
    ONE("gelu_quick", ggml_gelu_quick, -4, 4)
    ONE("silu", ggml_silu, -4, 4)
    ONE("hardswish", ggml_hardswish, -5, 5)
    ONE("hardsigmoid", ggml_hardsigmoid, -5, 5)
    ONE("exp", ggml_exp, -3, 3)
    ONE("expm1", ggml_expm1, -3, 3)
    ONE("softplus", ggml_softplus, -3, 3)
    ONE("floor", ggml_floor, -3, 3)
    ONE("ceil", ggml_ceil, -3, 3)
    ONE("trunc", ggml_trunc, -3, 3)
    ONE("sqr", ggml_sqr, -3, 3)
    ONE("sqrt", ggml_sqrt, 0, 3)
    ONE("log", ggml_log, 0.1f, 3)
    ONE("sin", ggml_sin, -3, 3)
    ONE("cos", ggml_cos, -3, 3)
    DO("round", ggml_round(C, vals({8}, {-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 0.4f, -3.7f})))
    DO("silu inplace", ggml_silu_inplace(C, r({5, 4})))
    DO("gelu large", ggml_gelu(C, vals({6}, {-20, -10.5f, -9.5f, 9.5f, 10.5f, 20})))
    DO("xielu", ggml_xielu(C, r({7, 3}, -3, 3), 0.5f, 0.7f, 1.1f, 0.2f))
    DO("leaky_relu", ggml_leaky_relu(C, r({7, 3}), 0.1f, false))
    DO("silu f16", ggml_silu(C, h({7, 3})))
    DO("scale", ggml_scale(C, r({7, 3}), 0.3f))
    DO("scale bias", ggml_scale_bias(C, r({7, 3}), 0.3f, -1.5f))
    DO("scale inplace", ggml_scale_inplace(C, r({7, 3}), 0.3f))
    DO("clamp", ggml_clamp(C, r({7, 3}), -0.5f, 1))
    DO("silu_back", ggml_silu_back(C, r({7, 3}), r({7, 3})))
    DO("sigmoid_back", ggml_sigmoid_back(C, r({7, 3}), r({7, 3})))
    DO("add_id", ggml_add_id(C, r({6, 3, 5}), r({6, 4}), ints({3, 5}, 0, 4)))
    DO("add_id none", ggml_add_id(C, r({6, 3, 5}), r({6, 4}), ints({3, 5}, -1, 4)))
    // --- moving numbers
    DO("acc", [&] {
        T a = r({6, 5, 3}), b = r({3, 2, 2});
        return ggml_acc(C, a, b, a->nb[1], a->nb[2], a->nb[3], a->nb[2] + a->nb[1] + 2 * 4);
    }())
    DO("set", [&] {
        T a = r({6, 5, 3}), b = r({3, 2, 2});
        return ggml_set(C, a, b, a->nb[1], a->nb[2], a->nb[3], a->nb[2] + a->nb[1] + 2 * 4);
    }())
    DO("set_1d", ggml_set_1d(C, r({9}), r({4}), 12))
    DO("set_2d", [&] {
        T a = r({6, 5});
        return ggml_set_2d(C, a, r({2, 3}), a->nb[1], 4);
    }())
    DO("set_2d inplace", [&] {
        T a = r({6, 5});
        return ggml_set_2d_inplace(C, ggml_scale(C, a, 2), r({2, 3}), a->nb[1], 4);
    }())
    DO("dup", ggml_dup(C, ggml_permute(C, r({4, 3, 2, 5}), 2, 0, 3, 1)))
    DO("cont permuted", ggml_cont(C, ggml_permute(C, r({4, 3, 2, 5}), 1, 2, 0, 3)))
    DO("cont view", [&] {
        T a = r({6, 5, 3});
        return ggml_cont(C, ggml_view_3d(C, a, 3, 2, 2, 2 * a->nb[1], a->nb[2], a->nb[1] + 4));
    }())
    DO("cont_2d", ggml_cont_2d(C, ggml_transpose(C, r({6, 4})), 8, 3))
    DO("cast f16", ggml_cast(C, r({6, 4}), GGML_TYPE_F16))
    DO("cast bf16", ggml_cast(C, r({6, 4}), GGML_TYPE_BF16))
    DO("cast f32", ggml_cast(C, h({6, 4}), GGML_TYPE_F32))
    DO("cast i32", ggml_cast(C, r({6, 4}, -5, 5), GGML_TYPE_I32))
    DO("cast from i32", ggml_cast(C, ints({6, 4}, -9, 9), GGML_TYPE_F32))
    DO("cpy", [&] {
        T a = r({6, 4}), b = r({8, 6});
        return ggml_cpy(C, ggml_transpose(C, a), ggml_view_2d(C, b, 4, 6, b->nb[1], 8));
    }())
    DO("cpy then whole", [&] {
        T a = r({6, 4}), b = ggml_scale(C, r({8, 6}), 1);
        T c = ggml_cpy(C, ggml_transpose(C, a), ggml_view_2d(C, b, 4, 6, b->nb[1], 8));
        return ggml_add(C, ggml_view_2d(C, c, 3, 6, c->nb[1], 0), ggml_view_2d(C, b, 3, 6, b->nb[1], 0));
    }())
    DO("cpy reshaped", ggml_cpy(C, ggml_transpose(C, r({6, 4})), nt(GGML_TYPE_F32, {3, 8})))
    DO("repeat", ggml_repeat(C, r({3, 2, 2}), nt(GGML_TYPE_F32, {6, 4, 2, 3})))
    DO("repeat_4d", ggml_repeat_4d(C, r({3, 1, 2}), 3, 5, 4, 1))
    DO("repeat_back", ggml_repeat_back(C, r({6, 4, 2, 3}), nt(GGML_TYPE_F32, {3, 2, 2, 1})))
    DO("repeat i32", ggml_repeat(C, ints({3, 1}, 0, 9), nt(GGML_TYPE_I32, {3, 4})))
    DO("concat 0", ggml_concat(C, r({3, 2, 2}), r({4, 2, 2}), 0))
    DO("concat 1", ggml_concat(C, r({3, 2, 2}), r({3, 4, 2}), 1))
    DO("concat 2", ggml_concat(C, r({3, 2, 2}), r({3, 2, 3}), 2))
    DO("concat 3", ggml_concat(C, r({3, 2, 2}), r({3, 2, 2, 2}), 3))
    DO("concat i32", ggml_concat(C, ints({3, 2}, 0, 9), ints({1, 2}, 0, 9), 0))
    DO("pad", ggml_pad(C, r({3, 2, 2}), 2, 1, 0, 1))
    DO("pad_ext", ggml_pad_ext(C, r({3, 2, 2}), 1, 2, 0, 1, 2, 0, 0, 1))
    DO("pad circular", ggml_pad_circular(C, r({4, 3}), 2, 1, 0, 0))
    DO("pad_ext circular", ggml_pad_ext_circular(C, r({4, 3, 2}), 1, 2, 2, 1, 0, 1, 0, 0))
    DO("pad_reflect", ggml_pad_reflect_1d(C, r({6, 3}), 2, 3))
    DO("roll", ggml_roll(C, r({5, 4, 3}), 2, -1, 1, 0))
    DO("diag", ggml_diag(C, r({4, 1, 3})))
    DO("tri 0", ggml_tri(C, r({5, 5, 2}), GGML_TRI_TYPE_UPPER_DIAG))
    DO("tri 1", ggml_tri(C, r({5, 5, 2}), GGML_TRI_TYPE_UPPER))
    DO("tri 2", ggml_tri(C, r({5, 5, 2}), GGML_TRI_TYPE_LOWER_DIAG))
    DO("tri 3", ggml_tri(C, r({5, 5, 2}), GGML_TRI_TYPE_LOWER))
    DO("fill", ggml_fill(C, r({3, 4}), 1.25f))
    DO("fill inplace", [&] {
        T a = ggml_scale(C, r({4, 3}), 1);
        T b = ggml_fill_inplace(C, ggml_view_1d(C, a, 5, 12), 7);
        return ggml_add(C, b, ggml_view_1d(C, a, 5, 8));
    }())
    DO("arange", ggml_scale(C, ggml_arange(C, 1, 8, 0.75f), 1))
    DO("timestep", ggml_timestep_embedding(C, r({4}, 0, 50), 9, 10000))
    DO("timestep even", ggml_timestep_embedding(C, r({3}, 0, 50), 8, 1000))
    DO("sleep", ggml_scale(C, ggml_sleep(C, r({4}), 1), 1))
    // --- rows
    DO("get_rows", ggml_get_rows(C, r({5, 7}), ints({4}, 0, 7)))
    DO("get_rows batch", ggml_get_rows(C, r({5, 7, 2}), ints({4, 2}, 0, 7)))
    DO("get_rows batch4", ggml_get_rows(C, r({5, 7, 2, 3}), ints({4, 2, 3}, 0, 7)))
    DO("get_rows f16", ggml_get_rows(C, h({5, 7}), ints({4}, 0, 7)))
    DO("get_rows i32", ggml_get_rows(C, ints({1, 7}, 0, 99), ints({4}, 0, 7)))
    DO("get_rows of a view", [&] {
        T a = r({5, 7, 3});
        return ggml_get_rows(C, ggml_permute(C, a, 0, 2, 1, 3), ints({4, 7}, 0, 3));
    }())
    DO("get_rows_back", ggml_get_rows_back(C, r({5, 4}), ints({4}, 0, 7), nt(GGML_TYPE_F32, {5, 7})))
    DO("set_rows", ggml_set_rows(C, ggml_scale(C, r({5, 7}), 1), r({5, 3}), perms(7, 3, 1)))
    DO("set_rows i64", ggml_set_rows(C, ggml_scale(C, r({5, 7}), 1), r({5, 3}), perms(7, 3, 1, GGML_TYPE_I64)))
    DO("set_rows batch", ggml_set_rows(C, ggml_scale(C, r({5, 7, 2}), 1), r({5, 3, 2}), perms(7, 3, 2)))
    DO("set_rows f16", ggml_set_rows(C, ggml_cast(C, r({5, 7}), GGML_TYPE_F16), r({5, 3}), perms(7, 3, 1)))
    DO("argmax", ggml_argmax(C, r({9, 4})))
    DO("argsort asc", ggml_argsort(C, vals({6, 2}, {3, 1, 2, 6, 5, 4, -1, 0, 7, 2, 9, 8}), GGML_SORT_ORDER_ASC))
    DO("argsort desc", ggml_argsort(C, vals({6, 2}, {3, 1, 2, 6, 5, 4, -1, 0, 7, 2, 9, 8}), GGML_SORT_ORDER_DESC))
    DO("argsort_top_k", ggml_cont(C, ggml_argsort_top_k(C, vals({6, 2}, {3, 1, 2, 6, 5, 4, -1, 0, 7, 2, 9, 8}), 3)))
    DO("count_equal", ggml_count_equal(C, ints({8, 2}, 0, 3), ints({8, 2}, 0, 3)))
    // --- sums and norms
    ONE("sum", ggml_sum, -3, 3)
    ONE("sum_rows", ggml_sum_rows, -3, 3)
    ONE("mean", ggml_mean, -3, 3)
    ONE("cumsum", ggml_cumsum, -3, 3)
    DO("norm", ggml_norm(C, r({9, 3, 2}), 1e-5f))
    DO("rms_norm", ggml_rms_norm(C, r({9, 3, 2}), 1e-6f))
    DO("rms_norm eps", ggml_rms_norm(C, r({9, 3, 2}), 0.5f))
    DO("norm eps", ggml_norm(C, r({9, 3, 2}), 0.5f))
    DO("l2_norm", ggml_l2_norm(C, r({9, 3, 2}), 1e-12f))
    DO("l2_norm eps", ggml_l2_norm(C, r({9, 3, 2}, -.1f, .1f), 0.5f))
    DO("group_norm", ggml_group_norm(C, r({4, 3, 7, 2}), 3, 1e-5f))
    DO("group_norm even", ggml_group_norm(C, r({4, 3, 8}), 2, 1e-5f))
    DO("norm of a view", ggml_norm(C, ggml_permute(C, r({3, 9, 2}), 1, 0, 2, 3), 1e-5f))
    DO("rms_norm inplace", ggml_rms_norm_inplace(C, r({9, 3, 2}), 1e-6f))
    // --- softmax
    DO("soft_max", ggml_soft_max(C, r({9, 4, 3})))
    DO("soft_max mask", ggml_soft_max_ext(C, r({9, 4, 3}), mask({9, 4}), 0.6f, 0))
    DO("soft_max mask per head", ggml_soft_max_ext(C, r({9, 4, 3, 2}), mask({9, 4, 1, 2}), 0.6f, 0))
    DO("soft_max f16 mask", ggml_soft_max_ext(C, r({9, 4, 3}), mask({9, 4}, 0.3f, GGML_TYPE_F16), 0.6f, 0))
    DO("soft_max alibi",
       ggml_soft_max_ext(
           C, r({6, 6, 5}),
           vals({6, 6}, {0,  -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1, 0,  -1e30f, -1e30f, -1e30f, -1e30f,
                         -2, -1,     0,      -1e30f, -1e30f, -1e30f, -3, -2, -1,     0,      -1e30f, -1e30f,
                         -4, -3,     -2,     -1,     0,      -1e30f, -5, -4, -3,     -2,     -1,     0}),
           1, 8))
    DO("soft_max_back", ggml_soft_max_ext_back(C, r({6, 4}), ggml_soft_max(C, r({6, 4})), 1, 0))
    DO("cross_entropy", ggml_cross_entropy_loss(C, r({6, 4}), ggml_soft_max(C, r({6, 4}))))
// --- glu
#define GLU(nm, f)                                                                                                     \
    DO(nm, f(C, r({8, 3, 2})))                                                                                         \
    DO(nm " swapped", f##_swapped(C, r({8, 3, 2}))) DO(nm " split", f##_split(C, r({8, 3}), r({8, 3})))
    GLU("reglu", ggml_reglu)
    GLU("geglu", ggml_geglu)
    GLU("swiglu", ggml_swiglu)
    GLU("geglu_erf", ggml_geglu_erf)
    GLU("geglu_quick", ggml_geglu_quick)
    DO("swiglu_oai", ggml_swiglu_oai(C, r({8, 3}, -6, 6), r({8, 3}, -6, 6), 1.702f, 3))
    DO("swiglu_clamp", ggml_swiglu_clamp(C, r({8, 3}, -6, 6), r({8, 3}, -6, 6), 3))
    // --- products
    DO("mul_mat", ggml_mul_mat(C, r({6, 5}), r({6, 4})))
    DO("mul_mat batch", ggml_mul_mat(C, r({6, 5, 2}), r({6, 4, 2})))
    DO("mul_mat broadcast", ggml_mul_mat(C, r({6, 5, 2}), r({6, 4, 4, 3})))
    DO("mul_mat one matrix", ggml_mul_mat(C, r({6, 5}), r({6, 4, 3, 2})))
    DO("mul_mat f16", ggml_mul_mat(C, h({6, 5}), r({6, 4})))
    DO("mul_mat f16 f16", ggml_mul_mat(C, h({6, 5}), h({6, 4})))
    DO("mul_mat view",
       ggml_mul_mat(C, ggml_permute(C, r({6, 2, 5}), 0, 2, 1, 3), ggml_permute(C, r({6, 2, 4}), 0, 2, 1, 3)))
    DO("mul_mat scaled", ggml_mul_mat_ext(C, r({6, 5}), r({6, 4}), r({5}), r({1})))
    DO("mul_mat scaled once", ggml_mul_mat_ext(C, r({6, 5}), r({6, 4}), r({1}), nullptr))
    DO("out_prod", ggml_out_prod(C, r({6, 4}), r({5, 4})))
    DO("out_prod batch", ggml_out_prod(C, r({6, 4, 2}), r({5, 4, 2, 3})))
    DO("solve_tri", [&] {
        T a = r({4, 4, 2}, -.5f, .5f);
        for (int b = 0; b < 2; ++b)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    float * x = (float *)a->data + b * 16 + i * 4 + j;
                    if (j > i) *x = 0;
                    if (i == j) *x = 2;
                }
        return ggml_solve_tri(C, a, r({3, 4, 2}), true, true, false);
    }())
    DO("mul_mat_id", ggml_mul_mat_id(C, r({6, 5, 4}), r({6, 1, 7}), perms(4, 2, 7)))
    DO("mul_mat_id own", ggml_mul_mat_id(C, r({6, 5, 4}), r({6, 2, 7}), perms(4, 2, 7)))
    DO("mul_mat_id half", ggml_mul_mat_id(C, r({6, 5, 4}), r({6, 2, 7}), perms(4, 4, 7)))
    DO("mul_mat_id scaled", ggml_mul_mat_id_ext(C, r({6, 5, 4}), r({6, 2, 7}), perms(4, 2, 7), r({4}), r({4})))
    DO("mul_mat_id scaled rows", ggml_mul_mat_id_ext(C, r({6, 5, 4}), r({6, 1, 7}), perms(4, 2, 7), r({5, 4}), nullptr))
    DO("mul_mat_id f16", ggml_mul_mat_id(C, h({6, 5, 4}), r({6, 1, 7}), perms(4, 2, 7)))
// --- rope
#define ROPE(nm, a, pos, fac, dims, mode, ctx, base, scale, ext, attn, bf, bs)                                         \
    DO(nm, ggml_rope_ext(C, a, pos, fac, dims, mode, ctx, base, scale, ext, attn, bf, bs))
    ROPE("rope", r({8, 3, 5}), ints({5}, 0, 900), nullptr, 8, 0, 0, 10000, 1, 0, 1, 32, 1)
    ROPE("rope neox", r({8, 3, 5}), ints({5}, 0, 900), nullptr, 8, 2, 0, 10000, 1, 0, 1, 32, 1)
    ROPE("rope part", r({10, 3, 5}), ints({5}, 0, 900), nullptr, 6, 2, 0, 10000, 0.5f, 0, 1, 32, 1)
    ROPE("rope part normal", r({10, 3, 5}), ints({5}, 0, 900), nullptr, 6, 0, 0, 10000, 0.5f, 0, 1.3f, 32, 1)
    ROPE("rope factors", r({8, 3, 5}), ints({5}, 0, 900), r({4}, 1, 3), 8, 0, 0, 10000, 1, 0, 1.2f, 32, 1)
    ROPE("rope yarn", r({16, 3, 5}), ints({5}, 0, 9000), nullptr, 16, 0, 4096, 10000, 0.25f, 1, 1, 32, 1)
    ROPE("rope yarn neox", r({16, 3, 5}), ints({5}, 0, 9000), nullptr, 16, 2, 4096, 1000000, 0.125f, 0.7f, 1.1f, 32, 1)
    ROPE("rope f16", h({8, 3, 5}), ints({5}, 0, 900), nullptr, 8, 0, 0, 10000, 1, 0, 1, 32, 1)
    DO("rope back", ggml_rope_ext_back(C, r({8, 3, 5}), ints({5}, 0, 900), nullptr, 8, 0, 0, 10000, 1, 0, 1, 32, 1))
    DO("rope negative", ggml_rope_ext(C, r({8, 3, 5}), ints({5}, -90, 0), nullptr, 8, 0, 0, 10000, 1, 0, 1, 32, 1)) {
        int s[4] = {2, 1, 1, 0};
        DO("rope mrope", ggml_rope_multi(C, r({8, 3, 5}), ints({20}, 0, 90), nullptr, 8, s, GGML_ROPE_TYPE_MROPE, 0,
                                         10000, 1, 0, 1, 32, 1))
    }
    {
        int s[4] = {2, 1, 1, 0};
        DO("rope imrope", ggml_rope_multi(C, r({8, 3, 5}), ints({20}, 0, 90), nullptr, 8, s, GGML_ROPE_TYPE_IMROPE, 0,
                                          10000, 1, 0, 1, 32, 1))
    }
    {
        int s[4] = {2, 2, 2, 2};
        DO("rope vision", ggml_rope_multi(C, r({16, 3, 5}), ints({20}, 0, 90), nullptr, 8, s, GGML_ROPE_TYPE_VISION, 0,
                                          10000, 1, 0, 1, 32, 1))
    }
    DO("rope offset",
       ggml_rope_set_offset(ggml_rope_ext(C, r({12, 3, 5}), ints({5}, 0, 900), nullptr, 6, 2, 0, 10000, 1, 0, 1, 32, 1),
                            4))
    // --- attention
    DO("flash", ggml_flash_attn_ext(C, r({8, 4, 3}), r({8, 6, 3}), r({5, 6, 3}), nullptr, 0.35f, 0, 0))
    DO("flash mask", ggml_flash_attn_ext(C, r({8, 4, 3, 2}), r({8, 6, 3, 2}), r({5, 6, 3, 2}),
                                         mask({6, 4, 1, 2}, 0.3f, GGML_TYPE_F16), 0.35f, 0, 0))
    DO("flash f16",
       ggml_flash_attn_ext(C, r({8, 4, 3}), h({8, 6, 3}), h({5, 6, 3}), mask({6, 4}, 0.3f, GGML_TYPE_F16), 0.35f, 0, 0))
    DO("flash grouped",
       ggml_flash_attn_ext(C, r({8, 4, 6}), r({8, 6, 3}), r({5, 6, 3}), mask({6, 4}, 0.3f, GGML_TYPE_F16), 0.35f, 0, 0))
    DO("flash cap",
       ggml_flash_attn_ext(C, r({8, 4, 3}), r({8, 6, 3}), r({5, 6, 3}), mask({6, 4}, 0.3f, GGML_TYPE_F16), 0.35f, 0, 2))
    DO("flash alibi", ggml_flash_attn_ext(C, r({8, 2, 4}), r({8, 3, 4}), r({5, 3, 4}),
                                          vals({3, 2}, {0, -1, -2, -1, 0, -1}, GGML_TYPE_F16), 0.35f, 8, 0))
    DO("lightning",
       ggml_lightning_indexer(C, r({6, 3, 4, 2}), r({6, 1, 7, 2}), r({3, 4, 1, 2}), mask({7, 4}, 0.3f, GGML_TYPE_F16)))
    DO("ssm_conv", ggml_ssm_conv(C, r({3 + 5, 4, 2}), r({4, 4})))
    DO("ssm_scan 1", ggml_ssm_scan(C, r({3, 1, 4, 2}), r({1, 4, 5, 2}), r({4, 5, 2}), r({3, 4}, -2, -.1f),
                                   r({3, 1, 5, 2}), r({3, 1, 5, 2}), ints({2}, 0, 2), 1))
    DO("ssm_scan 2", ggml_ssm_scan(C, r({3, 2, 4, 2}), r({2, 4, 5, 2}), r({4, 5, 2}), r({1, 4}, -2, -.1f),
                                   r({3, 4, 5, 2}), r({3, 4, 5, 2}), ints({2}, 0, 2), 1))
    DO("wkv6", ggml_rwkv_wkv6(C, r({4, 2, 6}), r({4, 2, 6}), r({4, 2, 6}), r({4, 2}), r({4, 2, 6}, .1f, .9f),
                              r({4 * 4 * 2, 2})))
    DO("gla", ggml_gated_linear_attn(C, r({4, 2, 6}), r({4, 2, 6}), r({4, 2, 6}), r({4, 2, 6}, .1f, .9f),
                                     r({4 * 4 * 2, 2}), 0.5f))
    DO("wkv7", ggml_rwkv_wkv7(C, r({32, 1, 4}), r({32, 1, 4}, .1f, .9f), r({32, 1, 4}), r({32, 1, 4}),
                              r({32, 1, 4}, -.02f, .02f), r({32, 1, 4}), r({32 * 32, 2})))
    DO("hc_comb", ggml_dsv4_hc_comb(C, r({24, 5}), r({3}), r({24}), 1e-6f, 5))
    DO("hc_pre", ggml_dsv4_hc_pre(C, r({6, 4, 5}), r({4, 5})))
    DO("hc_pre gated", ggml_dsv4_hc_pre_gated(C, r({6, 4, 5}), r({6, 4, 5}), 0.7f))
    DO("hc_post", ggml_dsv4_hc_post(C, r({6, 5}), r({6, 4, 5}), r({4, 5}), r({4, 4, 5})))
    DO("hc_post plain", ggml_dsv4_hc_post(C, r({6, 5}), r({6, 4, 5}), r({4, 5}), nullptr))
    DO("delta short", ggml_gated_delta_net(C, r({4, 2, 3, 2}), r({4, 2, 3, 2}), r({4, 2, 3, 2}), r({1, 2, 3, 2}, -1, 0),
                                           r({1, 2, 3, 2}, 0, .3f), r({4, 4, 2, 2}), 1))
    DO("delta blocks", ggml_gated_delta_net(C, r({4, 2, 37}), r({4, 2, 37}, -1, 1), r({4, 2, 37}), r({1, 2, 37}, -1, 0),
                                            r({1, 2, 37}, 0, .3f), r({4, 4, 2}), 1))
    DO("delta states", ggml_gated_delta_net(C, r({4, 2, 9}), r({4, 2, 9}, -1, 1), r({4, 2, 9}), r({1, 2, 9}, -1, 0),
                                            r({1, 2, 9}, 0, .3f), r({4, 4, 2}), 3))
    DO("delta wide", ggml_gated_delta_net(C, r({4, 2, 21}), r({4, 2, 21}, -1, 1), r({4, 2, 21}), r({4, 2, 21}, -1, 0),
                                          r({1, 2, 21}, 0, .3f), r({4, 4, 2}), 1))
    DO("delta late",
       ggml_gated_delta_net_ext(C, r({4, 2, 3, 2}), r({4, 2, 3, 2}, -1, 1), r({4, 2, 3, 2}), r({1, 2, 3, 2}, -1, 0),
                                r({1, 2, 3, 2}, 0, .3f), r({4, 4, 2, 2}), r({4, 2, 5, 2}, -1, 1), r({4, 2, 5, 2}),
                                r({1, 2, 10, 2}, -1, 0), vals({2}, {4, 2}, GGML_TYPE_I32), false))
    DO("delta late kept",
       ggml_gated_delta_net_ext(C, r({4, 2, 3, 2}), r({4, 2, 3, 2}, -1, 1), r({4, 2, 3, 2}), r({1, 2, 3, 2}, -1, 0),
                                r({1, 2, 3, 2}, 0, .3f), r({4, 4, 2, 2}), r({4, 2, 5, 2}, -1, 1), r({4, 2, 5, 2}),
                                r({1, 2, 10, 2}, -1, 0), vals({2}, {0, 5}, GGML_TYPE_I32), true))
    DO("delta late wide",
       ggml_gated_delta_net_ext(C, r({4, 2, 3}), r({4, 2, 3}, -1, 1), r({4, 2, 3}), r({4, 2, 3}, -1, 0),
                                r({1, 2, 3}, 0, .3f), r({4, 4, 2}), r({4, 2, 5}, -1, 1), r({4, 2, 5}),
                                r({4, 2, 10}, -1, 0), vals({1}, {4}, GGML_TYPE_I32), false))
    DO("top_k", ggml_top_k(C, r({12, 4}), 5))
    DO("top_k_mask", ggml_top_k_mask(C, mask({12, 4}), perms(12, 5, 4), nullptr, nullptr, nullptr))
    DO("top_k_mask score", ggml_top_k_mask(C, mask({12, 1}), perms(12, 5, 4), mask({12, 4}), nullptr, nullptr))
    DO("top_k_mask blocks", ggml_top_k_mask(C, mask({12, 4}, 0.3f, GGML_TYPE_F16), perms(4, 2, 4), mask({4, 4}),
                                            ints({3, 4}, -1, 12), ints({2, 4}, -1, 12)))
    // --- windows and pictures
    DO("im2col 1d", ggml_im2col(C, r({3, 2, 4}), r({9, 2, 2}), 2, 0, 1, 0, 1, 0, false, GGML_TYPE_F32))
    DO("im2col 1d dilated", ggml_im2col(C, r({3, 2, 4}), r({9, 2, 2}), 1, 0, 2, 0, 2, 0, false, GGML_TYPE_F32))
    DO("im2col 2d", ggml_im2col(C, r({3, 2, 2, 4}), r({7, 6, 2, 2}), 2, 1, 1, 1, 1, 2, true, GGML_TYPE_F32))
    DO("im2col f16", ggml_im2col(C, h({3, 2, 2, 4}), r({7, 6, 2, 2}), 1, 1, 1, 0, 1, 1, true, GGML_TYPE_F16))
    DO("im2col 3d", ggml_im2col_3d(C, r({3, 2, 2, 6}), r({5, 4, 4, 4}), 2, 1, 1, 2, 1, 1, 0, 1, 1, 1, GGML_TYPE_F32))
    DO("conv_1d", ggml_conv_1d(C, h({3, 2, 4}), r({9, 2}), 1, 1, 1))
    DO("conv_1d_dw", ggml_conv_1d_dw(C, h({3, 1, 4}), r({9, 4}), 1, 1, 1))
    DO("conv_2d", ggml_conv_2d(C, h({3, 3, 2, 4}), r({7, 6, 2}), 1, 1, 1, 1, 1, 1))
    DO("conv_2d_dw", ggml_conv_2d_dw(C, h({3, 3, 1, 2}), r({7, 6, 2}), 1, 1, 1, 1, 1, 1))
    DO("conv_2d direct", ggml_conv_2d_direct(C, r({3, 2, 2, 4}), r({7, 6, 2, 2}), 2, 1, 1, 0, 1, 2))
    DO("conv_2d_dw direct", ggml_conv_2d_dw_direct(C, r({3, 2, 1, 2}), r({7, 6, 2, 2}), 2, 1, 1, 0, 1, 1))
    DO("conv_3d direct", ggml_conv_3d_direct(C, r({2, 2, 3, 6}), r({5, 4, 4, 4}), 1, 2, 1, 1, 0, 1, 1, 1, 1, 2, 2, 3))
    DO("conv_transpose_1d", ggml_conv_transpose_1d(C, r({3, 4, 2}), r({5, 2}), 2, 0, 1))
    DO("conv_transpose_1d f16", ggml_conv_transpose_1d(C, h({3, 4, 2}), r({5, 2}), 2, 0, 1))
    DO("conv_transpose_2d", ggml_conv_transpose_2d_p0(C, h({2, 2, 3, 2}), r({4, 3, 2}), 2))
    DO("conv_transpose_2d f32", ggml_conv_transpose_2d_p0(C, r({3, 3, 3, 2}), r({4, 3, 2}), 2))
    DO("col2im_1d", ggml_col2im_1d(C, r({3 * 4, 5}), 2, 4, 1))
    DO("pool_1d avg", ggml_pool_1d(C, r({9, 3}), GGML_OP_POOL_AVG, 3, 3, 0))
    DO("pool_1d max", ggml_pool_1d(C, r({9, 3}), GGML_OP_POOL_MAX, 3, 3, 0))
    DO("pool_1d padded", ggml_pool_1d(C, r({9, 3}), GGML_OP_POOL_AVG, 3, 2, 1))
    DO("pool_2d avg", ggml_pool_2d(C, r({6, 6, 2}), GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0))
    DO("pool_2d max", ggml_pool_2d(C, r({6, 6, 2}), GGML_OP_POOL_MAX, 3, 2, 2, 1, 1, 0))
    DO("pool_2d avg padded", ggml_pool_2d(C, r({6, 6, 2}), GGML_OP_POOL_AVG, 3, 3, 2, 2, 1, 1))
    DO("upscale nearest", ggml_upscale(C, r({4, 3, 2}), 2, GGML_SCALE_MODE_NEAREST))
    DO("upscale bilinear", ggml_upscale(C, r({4, 3, 2}), 3, GGML_SCALE_MODE_BILINEAR))
    DO("interpolate nearest", ggml_interpolate(C, r({4, 3, 2}), 7, 5, 2, 1, GGML_SCALE_MODE_NEAREST))
    DO("interpolate bilinear", ggml_interpolate(C, r({4, 3, 2}), 7, 2, 2, 1, GGML_SCALE_MODE_BILINEAR))
    DO("interpolate corners",
       ggml_interpolate(C, r({4, 3, 2}), 7, 5, 2, 1, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS))
    DO("interpolate bicubic", ggml_interpolate(C, r({5, 4, 2}), 9, 7, 2, 1, GGML_SCALE_MODE_BICUBIC))
    DO("interpolate bicubic corners",
       ggml_interpolate(C, r({5, 4, 2}), 9, 7, 2, 1, GGML_SCALE_MODE_BICUBIC | GGML_SCALE_FLAG_ALIGN_CORNERS))
    DO("win_part", ggml_win_part(C, r({3, 5, 4}), 2))
    DO("win_unpart", ggml_win_unpart(C, r({3, 2, 2, 6}), 5, 4, 2))
    DO("get_rel_pos", ggml_get_rel_pos(C, h({3, 7}), 4, 4))
    DO("add_rel_pos", ggml_add_rel_pos(C, r({4, 6, 2}), r({2, 2, 3, 2}), r({2, 2, 3, 2})))
    // --- all kinds of views
    DO("view stride", [&] {
        T a = r({6, 5, 3});
        return ggml_cont(C, ggml_view_2d(C, a, 4, 3, a->nb[2], a->nb[1] + 4));
    }())
    DO("view step in row", [&] {
        T a = r({12, 4});
        return ggml_cont(C, ggml_view_3d(C, a, 2, 3, 4, 4 * 4, a->nb[1], 4));
    }())
    DO("view permuted twice", ggml_cont(C, ggml_permute(C, ggml_reshape_4d(C, r({12, 10}), 3, 4, 5, 2), 3, 1, 0, 2)))
    DO("view column", [&] {
        T a = r({6, 5});
        return ggml_cont(C, ggml_view_2d(C, a, 1, 5, a->nb[1], 8));
    }())
    DO("view overlapping", [&] {
        T a = r({12});
        return ggml_cont(C, ggml_view_2d(C, a, 4, 5, 8, 0));
    }())
    DO("view across rows", [&] {
        T a = r({6, 5});
        return ggml_cont(C, ggml_view_1d(C, a, 13, 20));
    }())
    DO("transposed twice", ggml_cont(C, ggml_transpose(C, ggml_cont(C, ggml_transpose(C, r({6, 5, 2}))))))
    DO("reshape", ggml_cont(C, ggml_reshape_3d(C, r({6, 4}), 2, 3, 4)))
    fprintf(OUT, "]");
    fclose(OUT);
    fclose(BIN);
    printf("%d cases, %zu bytes\n", N, POS);
    return 0;
}
