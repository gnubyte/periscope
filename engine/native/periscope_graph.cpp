// periscope-graph: llama.cpp's own description of a model, step by step, for Periscope's engine.
//
// It opens a GGUF's metadata (never its weights) with llama.cpp's ordinary loader, gives llama.cpp a device that
// computes nothing, and lets it process tokens as always. When llama.cpp hands that device the graph to compute, the graph
// and the inputs llama.cpp filled in for this step (tokens, positions, masks, cache slots) are written down instead.
// Periscope then runs that graph itself in PyTorch (engine/periscope/graph/). engine/periscope/graph/llama.py starts this
// program, one per open model, and talks to it over stdin and stdout; when it crashes, only this program is gone.
//
// A request is one line, then BYTES raw bytes:      COMMAND ARGUMENT... BYTES\n
// An answer is one line, then JSON, then raw bytes: ok|error JSON_BYTES BYTES\n
//   open N_CTX MODE        blob: the model's files, separated by a 0 byte -> facts about the model. MODE: graph; words
//                          (only its vocabulary); real (for tests: see below)
//   vocab                  -> facts; blob: an attribute (u32) per token, a length (u32) per token, then their texts
//   tokenize SPECIAL MARKS blob: text -> blob: token ids (i32). SPECIAL: add the tokens llama.cpp adds around a text;
//                          MARKS: read "<|im_end|>" and the like as tokens
//   pieces MARKS           blob: ids -> blob: a length (u32) per id, then the bytes each stands for
//   step last|all|none     blob: ids -> {"id", "pos"} with the graph when this shape is new; blob: this step's inputs
//   skip                   blob: ids -> {"pos"}: read, but nothing is said about it. (For a text that was computed before)
//   forget ID              that graph is sent again when it comes back (under a new id)
//   rewind N               -> {"done"}: only the first N tokens are left (false: this kind of memory can't)
//   clear
//   lora 0|1               -> names of the weights that a LoRA adapter reaches in llama.cpp (1: the table of tokens too)
//   quantize TYPE THREADS MB DRY  blob: a .gguf file (of a split one: its first part) and the new file, separated by a 0
//                          byte -> writes the new one with its weights in fewer bits, as llama.cpp's llama-quantize does;
//                          weights whose names follow in the blob (a 0 byte before each) keep 8 bits, or more where TYPE has more;
//                          blob: llama.cpp's log of it. MB: memory for the weights at work. DRY 1: nothing is written, and
//                          the log says how large it would be. Needs no open model. (convert.py asks this of a program of its own)
// It ends when stdin closes. Everything it has to say goes to stderr (PERISCOPE_GRAPH_LOG=1: all of llama.cpp's log).
// `periscope-graph --version` says which llama.cpp it was built from: "llama.cpp b13562 d0a75b3...".
//
// MODE real is for tests: the weights are loaded and llama.cpp computes on the CPU; `step` then gives the logits (f32),
// and after `watch` (blob: names of tensors, separated by a 0 byte) also every tensor of those names it computed ("seen").
//
// The device's memory is only address space until something writes to it, so a 180 GB model takes a few MB here.
#include "llama.h"
#include "llama-ext.h"
#include "llama-adapter.h"
#include "llama-context.h"
#include "llama-model.h"
#include "llama-model-loader.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

// ------------------------------------------------------------------------------------------------ talking to Periscope

static int ANSWERS = 1;                      // the answers go here; the ordinary stdout becomes stderr (see main)
static std::vector<std::string> SAID;        // what llama.cpp called an error since the request came

static void put(const void * p, size_t n) {
    const char * c = (const char *) p;
    while (n) {
#ifdef _WIN32
        const int w = _write(ANSWERS, c, (unsigned) std::min<size_t>(n, 1u << 20));
#else
        const ssize_t w = write(ANSWERS, c, n);
        if (w < 0 && errno == EINTR) continue;
#endif
        if (w <= 0) _exit(0);                // nobody listens any more
        c += w; n -= (size_t) w;
    }
}

// Names come out of the file, so they may hold anything. Bytes that are no UTF-8 stay as they are; Periscope copes.
static void quote(std::string & o, const char * s) {
    o += '"';
    for (; *s; ++s) {
        const unsigned char c = (unsigned char) *s;
        if (c == '"' || c == '\\') { o += '\\'; o += (char) c; }
        else if (c < 32) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char) c;
    }
    o += '"';
}
static void number(std::string & o, long long v) {
    char b[24]; int i = sizeof b; const bool neg = v < 0; unsigned long long u = neg ? 0ull - (unsigned long long) v : (unsigned long long) v;
    do { b[--i] = (char) ('0' + u % 10); u /= 10; } while (u);
    if (neg) b[--i] = '-';
    o.append(b + i, sizeof b - i);
}

struct Answer {
    std::string json = "{}", blob;
};
static void answer(const char * kind, const std::string & json, const std::string & blob) {
    const std::string head = std::string(kind) + " " + std::to_string(json.size()) + " " + std::to_string(blob.size()) + "\n";
    put(head.data(), head.size()); put(json.data(), json.size()); put(blob.data(), blob.size());
}
static int position();                       // how many tokens the open model has read
static void fail(const std::string & why, bool over) {     // over: this program ends with it
    std::string j = "{\"message\":";
    quote(j, why.c_str());
    j += ",\"said\":[";
    for (size_t i = 0; i < SAID.size(); ++i) { if (i) j += ','; quote(j, SAID[i].c_str()); }
    j += "],\"pos\":" + std::to_string(over ? 0 : position()) + ",\"over\":" + (over ? "true}" : "false}");
    answer("error", j, "");
}

static std::string * HEARD = nullptr;        // where all of llama.cpp's log goes, while somebody wants it

static void log_line(ggml_log_level level, const char * text, void *) {
    static const bool all = getenv("PERISCOPE_GRAPH_LOG") != nullptr;
    static ggml_log_level last = GGML_LOG_LEVEL_NONE;
    if (level != GGML_LOG_LEVEL_CONT) last = level;
    if (last == GGML_LOG_LEVEL_ERROR && SAID.size() < 20) {
        std::string s(text);
        while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
        if (!s.empty()) SAID.push_back(s);
    }
    if (HEARD) *HEARD += text;
    if (all || last == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); fflush(stderr); }
}

// A failed check inside llama.cpp (GGML_ASSERT) ends the program. Say which one first.
static void aborted(const char * message) {
    std::string m(message);
    const size_t colon = m.find(": "), slash = m.substr(0, colon).find_last_of("/\\");
    if (slash != std::string::npos) m = m.substr(slash + 1);
    fprintf(stderr, "%s\n", m.c_str());
    fail("a check inside llama.cpp failed: " + m, true);
    _exit(3);
}
static void terminated() {
    std::string why = "llama.cpp gave up";
    if (auto e = std::current_exception()) {
        try { std::rethrow_exception(e); } catch (const std::exception & x) { why += std::string(": ") + x.what(); } catch (...) {}
    }
    fail(why, true);
    _exit(3);
}
#ifndef _WIN32
static std::string CRASHED[32];               // made at the start: nothing can be allocated once it has crashed
static void crashed(int sig) {
    if (sig > 0 && sig < 32) put(CRASHED[sig].data(), CRASHED[sig].size());
    _exit(4);
}
static void watch_for_crashes() {
    static char stack[1 << 16];               // a stack of its own, since a full stack is one way to crash
    stack_t s = {}; s.ss_sp = stack; s.ss_size = sizeof stack;
    sigaltstack(&s, nullptr);
    struct sigaction a = {};
    a.sa_handler = crashed; a.sa_flags = SA_ONSTACK;
    for (int sig : { SIGSEGV, SIGBUS, SIGFPE, SIGILL }) {
        const std::string j = "{\"message\":\"llama.cpp crashed (signal " + std::to_string(sig) + ")\",\"said\":[],\"pos\":0,\"over\":true}";
        CRASHED[sig] = "error " + std::to_string(j.size()) + " 0\n" + j;
        sigaction(sig, &a, nullptr);
    }
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, SIG_IGN);                  // Ctrl-C is for Periscope, which then closes this
}
#endif

// ------------------------------------------------------------------------------------- memory that is only address space

#ifdef _WIN32
// Windows has no memory that appears when it is first touched, so the pages are asked for when touching them fails.
static std::mutex SPACES_LOCK;
static std::unordered_map<char *, size_t> SPACES;
static LONG CALLBACK touched(EXCEPTION_POINTERS * e) {
    if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || e->ExceptionRecord->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    char * at = (char *) e->ExceptionRecord->ExceptionInformation[1];
    std::lock_guard<std::mutex> hold(SPACES_LOCK);
    for (auto & [base, size] : SPACES) {
        if (at < base || at >= base + size) continue;
        char * page = base + ((size_t) (at - base) & ~(size_t) 0xffff);
        const size_t n = std::min<size_t>(0x10000, size - (size_t) (page - base));
        return VirtualAlloc(page, n, MEM_COMMIT, PAGE_READWRITE) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
static void * space(size_t n) {
    void * p = VirtualAlloc(nullptr, n, MEM_RESERVE, PAGE_READWRITE);
    if (p) { std::lock_guard<std::mutex> hold(SPACES_LOCK); SPACES[(char *) p] = n; }
    return p;
}
static void give_back(void * p, size_t) {
    { std::lock_guard<std::mutex> hold(SPACES_LOCK); SPACES.erase((char *) p); }
    VirtualFree(p, 0, MEM_RELEASE);
}
#else
static void * space(size_t n) {
    void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}
static void give_back(void * p, size_t n) { munmap(p, n); }
#endif

// ------------------------------------------------------------------------------------- the device that computes nothing

struct Recorder {                             // what the device was handed in this step
    const ggml_cgraph * graph = nullptr;
    int graphs = 0;
    const ggml_tensor * logits = nullptr;     // llama.cpp reads this one back
    bool wrote_state = false;                 // llama.cpp wrote into a cache by itself, which Periscope wouldn't know of
    llama_model_loader * loading = nullptr;   // set while a model's tensors are made
    llama_files files;                        // ... and its files, taken away from the loader (see Model::load)
};
static Recorder REC;

extern ggml_backend_device       DEVICE;
extern ggml_backend_buffer_type  MEMORY;

static ggml_backend_buffer_t mem_alloc(ggml_backend_buffer_type_t type, size_t n) {
    if (REC.loading && !REC.loading->files.empty()) REC.files = std::move(REC.loading->files);
    n = std::max<size_t>(n, 64);
    void * p = space(n);
    if (!p) return nullptr;
    ggml_backend_buffer_i i = {};
    i.free_buffer   = [](ggml_backend_buffer_t b) { give_back(b->context, b->size); };
    i.get_base      = [](ggml_backend_buffer_t b) { return b->context; };
    i.set_tensor    = [](ggml_backend_buffer_t b, ggml_tensor * t, const void * data, size_t at, size_t n) {
        memcpy((char *) t->data + at, data, n);
        if (b->usage == GGML_BACKEND_BUFFER_USAGE_ANY) REC.wrote_state = true;
    };
    // Results are never computed, so there is nothing to read back but the few numbers llama.cpp wrote itself.
    i.get_tensor    = [](ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t at, size_t n) {
        if (n <= 4096) memcpy(data, (const char *) t->data + at, n);
    };
    i.memset_tensor = [](ggml_backend_buffer_t b, ggml_tensor * t, uint8_t v, size_t at, size_t n) {
        if (b->usage == GGML_BACKEND_BUFFER_USAGE_ANY) REC.wrote_state = true;
        else memset((char *) t->data + at, v, n);
    };
    i.clear         = [](ggml_backend_buffer_t, uint8_t) {};      // new memory is zero, and caches are never written here
    return ggml_backend_buffer_init(type, i, p, n);
}

static ggml_backend_t dev_start(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 'p','e','r','i','s','c','o','p','e',' ','g','r','a','p','h',0 };
    auto * b = new ggml_backend {};
    b->guid = &guid; b->device = dev;
    b->iface.get_name = [](ggml_backend_t) { return "RECORD"; };
    b->iface.free     = [](ggml_backend_t b) { delete b; };
    b->iface.graph_compute = [](ggml_backend_t, ggml_cgraph * g) { REC.graph = g; REC.graphs++; return GGML_STATUS_SUCCESS; };
    b->iface.get_tensor_async = [](ggml_backend_t, const ggml_tensor * t, void * data, size_t at, size_t n) {
        if (n > 4096 || t->op != GGML_OP_NONE) { if (!REC.logits) REC.logits = t; }
        else memcpy(data, (const char *) t->data + at, n);
    };
    b->iface.set_tensor_async = [](ggml_backend_t, ggml_tensor * t, const void * data, size_t at, size_t n) {
        ggml_backend_tensor_set(t, data, at, n);
    };
    return b;
}

static ggml_backend_device_i dev_interface() {
    ggml_backend_device_i i = {};
    i.get_name        = [](ggml_backend_dev_t) { return "RECORD"; };
    i.get_description = [](ggml_backend_dev_t) { return "writes the graph down"; };
    i.get_memory      = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = (size_t) 1 << 46; };
    i.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    i.get_props       = [](ggml_backend_dev_t dev, ggml_backend_dev_props * p) {
        *p = {};
        p->name = dev->iface.get_name(dev); p->description = dev->iface.get_description(dev);
        p->memory_free = p->memory_total = (size_t) 1 << 46;
        p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    i.init_backend         = dev_start;
    i.get_buffer_type      = [](ggml_backend_dev_t) -> ggml_backend_buffer_type_t { return &MEMORY; };
    i.get_host_buffer_type = [](ggml_backend_dev_t) -> ggml_backend_buffer_type_t { return &MEMORY; };
    i.supports_op          = [](ggml_backend_dev_t, const ggml_tensor *) { return true; };
    i.supports_buft        = [](ggml_backend_dev_t, ggml_backend_buffer_type_t t) { return t == &MEMORY || ggml_backend_buft_is_host(t); };
    return i;
}
static ggml_backend_reg REGISTRY = { GGML_BACKEND_API_VERSION, {
    [](ggml_backend_reg_t) { return "RECORD"; }, [](ggml_backend_reg_t) -> size_t { return 1; },
    [](ggml_backend_reg_t, size_t) -> ggml_backend_dev_t { return &DEVICE; }, nullptr }, nullptr };
ggml_backend_device DEVICE = { dev_interface(), &REGISTRY, nullptr };
ggml_backend_buffer_type MEMORY = { {
    [](ggml_backend_buffer_type_t) { return "RECORD"; }, mem_alloc, nullptr,
    [](ggml_backend_buffer_type_t) -> size_t { return 64; }, nullptr, nullptr, nullptr,
    [](ggml_backend_buffer_type_t) { return true; } }, &DEVICE, nullptr };

// ----------------------------------------------------------------------------------------------------- a graph as JSON

// Caches live on from step to step, and Periscope tells them apart by name. llama.cpp doesn't always: a model with an
// index over its keys has two of "cache_k_l0". The second one is called "cache_k_l0#2" here.
struct States {
    std::unordered_map<const ggml_tensor *, std::string> names;
    std::unordered_map<std::string, int> count;
    const std::string & name(const ggml_tensor * t) {
        std::string & s = names[t];
        if (s.empty()) { s = t->name; const int n = ++count[s]; if (n > 1) s += "#" + std::to_string(n); }
        return s;
    }
};

struct Graph {
    std::vector<const ggml_tensor *> all;                      // every tensor, in the order to compute them
    std::unordered_map<const ggml_tensor *, int> at;           // its place in `all` (BUSY while its sources are visited)
    std::vector<std::pair<const ggml_tensor *, size_t>> inputs;    // filled in by llama.cpp for every step, and the bytes of each
    static constexpr int BUSY = -2;

    int place(const ggml_tensor * t) const { auto i = t ? at.find(t) : at.end(); return i == at.end() || i->second == BUSY ? -1 : i->second; }

    // A tensor after the memory it lives in and the tensors it is made from. A tensor can name itself as a source
    // (ggml_cast does), so going round in circles has to end.
    void add(const ggml_tensor * root) {
        struct Visit { const ggml_tensor * t; int next; };
        std::vector<Visit> todo;
        auto visit = [&](const ggml_tensor * t) { if (t && at.emplace(t, BUSY).second) todo.push_back({ t, -1 }); };
        visit(root);
        while (!todo.empty()) {
            const ggml_tensor * t = todo.back().t;
            const int next = todo.back().next++;
            if (next < 0) visit(t->view_src);
            else if (next < GGML_MAX_SRC) visit(t->src[next]);
            else { at[t] = (int) all.size(); all.push_back(t); todo.pop_back(); }
        }
    }

    std::string json(const ggml_cgraph * g, const std::unordered_set<const ggml_tensor *> & weights, States & states) {
        const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(g));
        all.reserve(2 * (size_t) n); at.reserve(2 * (size_t) n);
        for (int i = 0; i < n; ++i) add(ggml_graph_node(const_cast<ggml_cgraph *>(g), i));
        size_t from = 0;
        std::string o; o.reserve(all.size() * 220);
        o += "\"nodes\":"; number(o, n); o += ",\"tensors\":[";
        for (size_t i = 0; i < all.size(); ++i) {
            const ggml_tensor * t = all[i];
            if (i) o += ",\n";
            o += "{\"i\":"; number(o, (long long) i);
            o += ",\"op\":"; quote(o, ggml_op_desc(t));
            const bool leaf = t->op == GGML_OP_NONE && !t->view_src, weight = leaf && weights.count(t);
            const bool state = leaf && !weight && t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_ANY;
            o += ",\"name\":"; quote(o, state ? states.name(t).c_str() : t->name);
            o += ",\"type\":"; quote(o, ggml_type_name(t->type));
            o += ",\"ne\":["; for (int d = 0; d < 4; ++d) { if (d) o += ','; number(o, t->ne[d]); }
            o += "],\"nb\":["; for (int d = 0; d < 4; ++d) { if (d) o += ','; number(o, (long long) t->nb[d]); }
            o += "],\"flags\":"; number(o, t->flags);
            int last = GGML_MAX_SRC - 1; while (last >= 0 && place(t->src[last]) < 0) --last;
            while (last >= 0 && t->src[last] == t) --last;
            o += ",\"src\":["; for (int s = 0; s <= last; ++s) { if (s) o += ','; number(o, t->src[s] == t ? -1 : place(t->src[s])); }
            last = (int) (GGML_MAX_OP_PARAMS / sizeof(int32_t)) - 1; while (last >= 0 && !t->op_params[last]) --last;
            o += "],\"p\":["; for (int k = 0; k <= last; ++k) { if (k) o += ','; number(o, t->op_params[k]); }
            o += ']';
            if (t->view_src) { o += ",\"view\":"; number(o, place(t->view_src)); o += ",\"offs\":"; number(o, (long long) t->view_offs); }
            else if (weight) o += ",\"use\":\"weight\"";
            else if (state) o += ",\"use\":\"state\"";
            else if (leaf) {                                   // (also tables llama.cpp made up itself: they aren't in the file)
                // One that isn't marked as an input only lends its shape to an operation; what is in it means nothing.
                const bool filled = t->data && ((t->flags & GGML_TENSOR_FLAG_INPUT) || (t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
                const size_t size = filled ? ggml_nbytes(t) : 0;
                o += ",\"use\":\"input\",\"at\":"; number(o, (long long) from); o += ",\"size\":"; number(o, (long long) size);
                inputs.emplace_back(t, size);
                from += (size + 63) & ~(size_t) 63;
            }
            o += '}';
        }
        o += ']';
        return o;
    }

    std::string data() const {
        size_t n = 0;
        for (auto & [t, size] : inputs) n += (size + 63) & ~(size_t) 63;
        std::string o(n, '\0');
        n = 0;
        for (auto & [t, size] : inputs) { if (size) memcpy(&o[n], t->data, size); n += (size + 63) & ~(size_t) 63; }
        return o;
    }
};

struct Shape {                                // two unrelated 64-bit hashes of a graph's JSON
    uint64_t a, b;
    bool operator==(const Shape & o) const { return a == o.a && b == o.b; }
    static Shape of(const std::string & s) {
        Shape h = { 0xcbf29ce484222325ull, 0x9e3779b97f4a7c15ull };
        size_t i = 0;
        for (; i + 8 <= s.size(); i += 8) {
            uint64_t w; memcpy(&w, &s[i], 8);
            h.a = (h.a ^ w) * 0x100000001b3ull; h.a ^= h.a >> 29;
            h.b = (h.b + w) * 0xff51afd7ed558ccdull; h.b ^= h.b >> 33;
        }
        for (; i < s.size(); ++i) { h.a = (h.a ^ (uint8_t) s[i]) * 0x100000001b3ull; h.b = (h.b + (uint8_t) s[i]) * 0xc4ceb9fe1a85ec53ull; h.b ^= h.b >> 31; }
        return h;
    }
};
struct ShapeHash { size_t operator()(const Shape & h) const { return (size_t) h.a; } };

// ------------------------------------------------------------------------------------------------------- an open model

struct Model {
    std::unique_ptr<llama_model> model;
    std::unique_ptr<llama_context> ctx;
    std::unordered_set<const ggml_tensor *> weights;           // the tensors that are in the file
    std::vector<std::string> unused;                           // tensors of the file llama.cpp has no use for
    bool real = false;
    uint32_t n_ctx = 0;
    int pos = 0;
    int64_t reused = 0;                                        // how often llama.cpp has used a graph twice
    States states;
    Graph graph;                                               // the last step's, and its id
    int id = -1, next = 0;
    std::unordered_map<Shape, int, ShapeHash> seen;
    std::unordered_map<int, Shape> known;

    // llama.cpp's own way of opening a file (llama.cpp: llama_model_load), with the weights left where they are.
    void load(std::vector<std::string> files, bool words) {
        llama_model_params p = llama_model_default_params();
        p.n_gpu_layers = 999; p.load_mode = LLAMA_LOAD_MODE_NONE; p.lazy_mode = LLAMA_LAZY_MODE_OFF;
        p.use_extra_bufts = false; p.load_mtp = false;
        p.progress_callback = [](float, void *) { return true; };
        const std::string first = files.at(0);
        if (files.size() == 1) files.clear();                  // (a list means a split model)
        llama_model_loader ml(nullptr, nullptr, nullptr, first, files, nullptr, p.load_mode, false, false, false, nullptr, nullptr);
        ml.lazy.mode = p.lazy_mode;
        ml.print_info();
        model.reset(llama_model_create(ml, p));
        if (!model) throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
        model->devices.push_back({ false, &DEVICE });
        model->hparams.vocab_only = words;
        try { model->load_hparams(ml); } catch (const std::exception & e) { throw std::runtime_error(std::string("error loading model hyperparameters: ") + e.what()); }
        if (model->arch == LLM_ARCH_CLIP) throw std::runtime_error("CLIP cannot be used as main model, use it with --mmproj instead");
        try { model->load_vocab(ml); } catch (const std::exception & e) { throw std::runtime_error(std::string("error loading model vocabulary: ") + e.what()); }
        model->load_stats(ml);
        model->print_info();
        if (words) return;

        // The loader reads the weights from its files. Once it has checked every tensor against them and asks for memory,
        // mem_alloc takes the files away; it then asks `one` for each tensor's data, as for a model that isn't in a file.
        // Only the few single numbers that llama.cpp itself reads later are read.
        struct Give {
            llama_model_loader * ml;
            static void one(ggml_tensor * t, void * self) {
                const size_t n = ggml_nbytes(t);
                auto * w = ((Give *) self)->ml->get_weight(t->name);
                if (!w || n > 256) return;
                std::vector<char> data(n);
                REC.files.at(w->idx)->seek(w->offs, SEEK_SET);
                REC.files.at(w->idx)->read_raw(data.data(), n);
                ggml_backend_tensor_set(t, data.data(), 0, n);
            }
        } give { &ml };
        ml.set_tensor_data = Give::one; ml.set_tensor_data_ud = &give;
        struct Loading {                                       // whatever happens, the recorder lets go of the loader
            explicit Loading(llama_model_loader * ml) { REC.loading = ml; }
            ~Loading() { REC.loading = nullptr; REC.files.clear(); }
        } loading(&ml);
        if (!model->load_tensors(ml)) throw std::runtime_error("loading was cancelled");

        std::unordered_set<std::string> used;
        for (auto & [name, t] : model->tensors_by_name) if (ml.get_weight(name.c_str())) { weights.insert(t); used.insert(name); }
        for (auto & [name, w] : ml.weights_map) if (!used.count(name)) unused.push_back(name);
    }

    // For tests: what llama.cpp computed on the way, by the names its graph has.
    std::unordered_set<std::string> watched;
    std::string seen_json, seen_data;
    static bool watch(ggml_tensor * t, bool ask, void * self) {
        Model * m = (Model *) self;
        const bool wanted = m->watched.count(t->name) > 0;
        if (ask || !wanted) return wanted || !ask;
        std::string & j = m->seen_json;
        j += j.empty() ? "{\"name\":" : ",{\"name\":"; quote(j, t->name); j += ",\"op\":"; quote(j, ggml_op_desc(t)); j += ",\"type\":"; quote(j, ggml_type_name(t->type));
        j += ",\"ne\":["; for (int d = 0; d < 4; ++d) { if (d) j += ','; number(j, t->ne[d]); }
        const size_t row = ggml_row_size(t->type, t->ne[0]);
        j += "],\"at\":"; number(j, (long long) m->seen_data.size()); j += ",\"size\":"; number(j, (long long) (row * (size_t) ggml_nrows(t))); j += "}";
        if (ggml_is_contiguous_rows(t)) {
            for (int64_t c = 0; c < t->ne[3]; ++c) for (int64_t b = 0; b < t->ne[2]; ++b) for (int64_t a = 0; a < t->ne[1]; ++a)
                m->seen_data.append((const char *) t->data + a * t->nb[1] + b * t->nb[2] + c * t->nb[3], row);
        } else {                                               // (a permuted view: number by number)
            const size_t z = ggml_type_size(t->type);
            for (int64_t c = 0; c < t->ne[3]; ++c) for (int64_t b = 0; b < t->ne[2]; ++b) for (int64_t a = 0; a < t->ne[1]; ++a) for (int64_t i = 0; i < t->ne[0]; ++i)
                m->seen_data.append((const char *) t->data + i * t->nb[0] + a * t->nb[1] + b * t->nb[2] + c * t->nb[3], z);
        }
        return true;
    }

    void load_real(const std::vector<std::string> & files) {
        llama_model_params p = llama_model_default_params();
        static ggml_backend_dev_t none[1] = { nullptr };
        p.devices = none; p.n_gpu_layers = 0; p.use_extra_bufts = false; p.load_mtp = false; p.lazy_mode = LLAMA_LAZY_MODE_OFF;
        std::vector<const char *> paths;
        for (auto & f : files) paths.push_back(f.c_str());
        model.reset(paths.size() == 1 ? llama_model_load_from_file(paths[0], p) : llama_model_load_from_splits(paths.data(), paths.size(), p));
        if (!model) throw std::runtime_error("llama.cpp can't open this file");
    }

    std::unique_ptr<llama_context> context(uint32_t n) {
        llama_context_params p = llama_context_default_params();
        p.n_ctx = p.n_batch = p.n_ubatch = n; p.n_seq_max = 1;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;    // so the attention pattern is a tensor of its own
        p.type_k = p.type_v = GGML_TYPE_F32; p.swa_full = true;
        p.no_perf = true; p.n_threads = p.n_threads_batch = 1;
        if (!watched.empty()) { p.cb_eval = watch; p.cb_eval_user_data = this; }
        std::unique_ptr<llama_context> c(llama_init_from_model(model.get(), p));
        if (!c) throw std::runtime_error("llama.cpp can't set this model up");
        return c;
    }

    void restart() { ctx.reset(); if (model->hparams.vocab_only) return; ctx = context(n_ctx); pos = 0; id = -1; reused = 0; states = States(); }

    void check(llama_context * c, const int32_t * ids, int n, int at) const {
        const int vocab = llama_vocab_n_tokens(&model->vocab);
        for (int i = 0; i < n; ++i) if (ids[i] < 0 || ids[i] >= vocab) throw std::runtime_error("token " + std::to_string(ids[i]) + " is not in this model's vocabulary of " + std::to_string(vocab));
        if (n < 1) throw std::runtime_error("no tokens");
        if ((uint32_t) (at + n) > llama_n_ctx(c)) throw std::runtime_error("the text is longer than the " + std::to_string(llama_n_ctx(c)) + " tokens this model was opened for");
    }

    // Decodes these tokens after the others; the recorder then holds what the device was asked to compute.
    void decode(llama_context * c, const int32_t * ids, int n, int at, const std::string & outputs) {
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> b(llama_batch_ext_init(c), llama_batch_ext_free);
        for (int i = 0; i < n; ++i) {
            const llama_pos where = at + i;
            if (llama_batch_ext_add_token(b.get(), 0, ids[i]) != i || !llama_batch_ext_set_pos(b.get(), i, &where)) throw std::runtime_error("llama.cpp takes no such tokens");
            llama_batch_ext_set_output_logits(b.get(), i, outputs == "all" || (outputs == "last" && i == n - 1));
        }
        REC.graph = nullptr; REC.graphs = 0; REC.logits = nullptr; REC.wrote_state = false;
        const int r = llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b.get());
        if (r == 1) throw std::runtime_error("the model's memory has no room for these tokens");
        if (r) throw std::runtime_error("llama.cpp could not read these tokens (" + std::to_string(r) + ")");
        if (real) return;
        if (REC.graphs != 1 || ggml_backend_sched_get_n_splits(c->get_sched()) != 1) throw std::runtime_error("llama.cpp cut this step into " + std::to_string(std::max(REC.graphs, ggml_backend_sched_get_n_splits(c->get_sched()))) + " graphs, where Periscope expects one");
        if (REC.wrote_state) throw std::runtime_error("llama.cpp changed this model's memory outside its graph, which Periscope can't follow");
    }

    Answer step(const std::string & blob, const std::string & outputs) {
        Answer a;
        const int n = (int) (blob.size() / 4);
        std::vector<int32_t> ids(n);
        if (n) memcpy(ids.data(), blob.data(), (size_t) n * 4);
        if (outputs != "last" && outputs != "all" && outputs != "none") throw std::runtime_error("outputs is last, all or none");
        check(ctx.get(), ids.data(), n, pos);
        seen_json.clear(); seen_data.clear();
        // (CogVLM's graph gives every token's logits whatever is asked, and llama.cpp then takes the wrong token's)
        const bool every = real && model->arch == LLM_ARCH_COGVLM;
        try { decode(ctx.get(), ids.data(), n, pos, every ? "all" : outputs); }
        catch (...) { restart(); throw; }                      // what it had read may be half gone: start over
        const int from = pos;
        pos += n;
        a.json = "{\"pos\":" + std::to_string(from);
        if (real) {
            const size_t row = (size_t) llama_vocab_n_tokens(&model->vocab) * 4;
            for (int i = 0; i < n; ++i) if (outputs == "all" || (outputs == "last" && i == n - 1)) {
                const float * l = llama_get_logits_ith(ctx.get(), i);
                if (!l) throw std::runtime_error("this model gives no logits");
                a.blob.append((const char *) l, row);
            }
            a.json += ",\"seen\":[" + seen_json + "],\"rows\":" + std::to_string(a.blob.size()) + "}";
            a.blob += seen_data;
            return a;
        }
        const int64_t times = llama_perf_context(ctx.get()).n_reused;
        if (times == reused || id < 0) {                       // (a graph used again has only new inputs)
            reused = times;
            graph = Graph();
            std::string j = graph.json(REC.graph, weights, states);
            const int logits = graph.place(REC.logits);
            j = "\"logits\":" + (logits < 0 ? "null" : std::to_string(logits)) + "," + j;     // (a part of what tells two graphs apart)
            const Shape shape = Shape::of(j);
            auto old = seen.find(shape);
            id = old != seen.end() ? old->second : next++;
            a.json += ",\"id\":" + std::to_string(id);
            if (old == seen.end()) {
                seen[shape] = id; known[id] = shape;
                a.json += ",\"graph\":{\"id\":" + std::to_string(id) + "," + j + "}";
            }
        } else {
            reused = times;
            a.json += ",\"id\":" + std::to_string(id);
        }
        a.json += "}";
        a.blob = graph.data();
        return a;
    }

    Answer skip(const std::string & blob) {
        Answer a;
        std::vector<int32_t> ids(blob.size() / 4);
        const int n = (int) ids.size(), from = pos;
        if (n) memcpy(ids.data(), blob.data(), (size_t) n * 4);
        check(ctx.get(), ids.data(), n, pos);
        try {
            for (int i = 0, k; i < n; i += k, pos += k) {     // (in pieces: masks are as large as a piece times the text)
                k = std::min(n - i, 256);
                decode(ctx.get(), ids.data() + i, k, pos, "none");
            }
        } catch (...) { restart(); throw; }
        id = -1;                                               // the next graph is looked at anew
        a.json = "{\"pos\":" + std::to_string(from) + "}";
        return a;
    }

    void forget(int which) {
        auto k = known.find(which);
        if (k == known.end()) return;
        seen.erase(k->second); known.erase(k);
        if (id == which) id = -1;
    }

    bool rewind(int n) {
        if (n < 0) throw std::runtime_error("a text can't be shorter than nothing");
        if (n >= pos) return true;
        auto * mem = llama_get_memory(ctx.get());
        if (n == 0) { if (mem) llama_memory_clear(mem, true); }
        else if (!mem || !llama_memory_seq_rm(mem, 0, n, -1)) return false;
        pos = n;
        return true;
    }

    // Which weights a LoRA adapter reaches: hand llama.cpp an adapter with a pair for every matrix, and look which of the
    // pairs it puts in its graph. (The pairs have rank 1 and no numbers.)
    std::string lora(bool tables) {
        if (real) throw std::runtime_error("not with real weights");
        llama_adapter_lora adapter(model.get());
        adapter.alpha = 1.0f;
        std::unordered_map<const ggml_tensor *, std::string> pair_of;
        ggml_context_ptr c { ggml_init({ 2 * (weights.size() + 1) * ggml_tensor_overhead(), nullptr, true }) };
        if (!c) throw std::runtime_error("no memory for the adapter");
        for (auto & [name, t] : model->tensors_by_name) {
            if (!weights.count(t) || t->ne[1] < 2 || t->ne[3] != 1) continue;
            // A table of rows (token_embd) has its pair the other way round: a row of A per row of the table.
            const std::string table = "token_embd.weight";
            const bool rows = name.size() >= table.size() && name.compare(name.size() - table.size(), table.size(), table) == 0;
            // When the table is the output matrix too, llama.cpp uses the pair there as well, and ends on its shape.
            if (rows && (!tables || !model->output || name == model->output->name)) continue;
            auto * a = ggml_new_tensor_3d(c.get(), GGML_TYPE_F32, rows ? 1 : t->ne[0], rows ? t->ne[1] : 1, t->ne[2]);
            auto * b = ggml_new_tensor_3d(c.get(), GGML_TYPE_F32, 1, t->ne[rows ? 0 : 1], t->ne[2]);
            ggml_set_name(a, "lora_a"); ggml_set_name(b, "lora_b");
            pair_of[a] = name;
            adapter.ab_map[name] = llama_adapter_lora_weight(a, b);
        }
        std::vector<std::string> names;
        if (!pair_of.empty()) {
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(c.get(), &MEMORY) };
            if (!buf) throw std::runtime_error("no memory for the adapter");
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            struct Known {                                     // (the model makes room in its graphs for the adapters it knows)
                llama_model * m; llama_adapter_lora * a;
                ~Known() { m->loras.erase(a); }
            } known_to { model.get(), &adapter };
            model->loras.insert(&adapter);
            auto other = context(std::min<uint32_t>(n_ctx, 256));
            llama_adapter_lora * list[1] = { &adapter }; float scale[1] = { 1.0f };
            if (llama_set_adapters_lora(other.get(), list, 1, scale)) throw std::runtime_error("llama.cpp takes no adapter for this model");
            std::unordered_set<std::string> reached;
            const int32_t ids[4] = { 0, 0, 0, 0 };
            decode(other.get(), ids, std::min(4, llama_vocab_n_tokens(&model->vocab)), 0, "all");
            Graph g; States none;
            g.json(REC.graph, weights, none);
            for (auto * t : g.all) { auto p = pair_of.find(t); if (p != pair_of.end() && reached.insert(p->second).second) names.push_back(p->second); }
        }
        std::string j = "{\"names\":[";
        for (size_t i = 0; i < names.size(); ++i) { if (i) j += ','; quote(j, names[i].c_str()); }
        return j + "]}";
    }

    std::string facts() const {
        const llama_model * m = model.get();
        const auto & h = m->hparams;
        std::string j = "{\"arch\":"; quote(j, m->arch_name().c_str());
        j += ",\"name\":"; quote(j, m->name.c_str());
        auto num = [&](const char * k, long long v) { j += std::string(",\"") + k + "\":"; number(j, v); };
        auto yes = [&](const char * k, bool v) { j += std::string(",\"") + k + "\":" + (v ? "true" : "false"); };
        num("layers", h.n_layer()); num("vocab_size", llama_vocab_n_tokens(&m->vocab)); num("n_embd", h.n_embd);
        num("n_ctx_train", h.n_ctx_train); num("n_ctx", ctx ? llama_n_ctx(ctx.get()) : 0);
        num("n_params", (long long) m->n_elements()); num("n_bytes", (long long) m->size());
        yes("memory", ctx && llama_get_memory(ctx.get())); yes("recurrent", llama_model_is_recurrent(m)); yes("hybrid", llama_model_is_hybrid(m));
        yes("writes", ctx && ctx->get_gf_res_reserve() && ctx->get_gf_res_reserve()->get_logits());     // text, that is
        yes("diffusion", llama_model_is_diffusion(m)); yes("encoder", llama_model_has_encoder(m)); yes("causal", !ctx || ctx->get_cparams().causal_attn);
        yes("tokenizer", m->vocab.get_type() != LLAMA_VOCAB_TYPE_NONE);
        j += ",\"windows\":[";       // how many words back each layer looks; 0: all; null: there is a number, but it isn't used here
        for (uint32_t il = 0; il < h.n_layer(); ++il) {
            if (il) j += ',';
            if (h.swa_type == LLAMA_SWA_TYPE_NONE && h.n_swa) j += "null";
            else number(j, h.swa_type != LLAMA_SWA_TYPE_NONE && h.is_swa(il) ? h.n_swa : 0);
        }
        j += "]";
        j += ",\"tensors\":{";
        bool first = true;
        std::unordered_set<std::string> told;                  // (a table that is the output matrix too is there twice)
        for (auto & [name, t] : m->tensors_by_name) {
            if ((!real && !weights.count(t)) || !told.insert(name).second) continue;
            if (!first) j += ',';
            first = false;
            quote(j, name.c_str()); j += ":{\"type\":"; quote(j, ggml_type_name(t->type)); j += ",\"ne\":[";
            for (int d = 0; d < 4; ++d) { if (d) j += ','; number(j, t->ne[d]); }
            j += "]}";
        }
        j += "},\"unused\":[";
        for (size_t i = 0; i < unused.size(); ++i) { if (i) j += ','; quote(j, unused[i].c_str()); }
        return j + "]}";
    }

    Answer words() const {
        const llama_vocab & v = model->vocab;
        const int n = v.get_type() == LLAMA_VOCAB_TYPE_NONE ? 0 : llama_vocab_n_tokens(&v);
        Answer a;
        std::string & j = a.json;
        j = "{\"type\":"; quote(j, v.type_name().c_str()); j += ",\"pre\":"; quote(j, v.get_tokenizer_pre().c_str());
        auto num = [&](const char * k, long long x) { j += std::string(",\"") + k + "\":"; number(j, x); };
        num("n", n);
        if (n) {
            // (llama.cpp has a default for the first and last token of a text, which means nothing if the file names none)
            auto named = [&](const char * key, int id) { return model->gguf_kv.count(key) || (id >= 0 && llama_vocab_is_control(&v, id)) ? id : -1; };
            num("bos", named("tokenizer.ggml.bos_token_id", llama_vocab_bos(&v))); num("eos", named("tokenizer.ggml.eos_token_id", llama_vocab_eos(&v))); num("eot", llama_vocab_eot(&v)); num("sep", llama_vocab_sep(&v));
            num("pad", llama_vocab_pad(&v)); num("nl", llama_vocab_nl(&v));
            j += std::string(",\"add_bos\":") + (llama_vocab_get_add_bos(&v) ? "true" : "false") + ",\"add_eos\":" + (llama_vocab_get_add_eos(&v) ? "true" : "false");
            j += ",\"end\":[";
            bool first = true;
            for (int i = 0; i < n; ++i) if (llama_vocab_is_eog(&v, i)) { if (!first) j += ','; first = false; number(j, i); }
            j += "]";
        }
        if (const char * t = llama_model_chat_template(model.get(), nullptr)) { j += ",\"template\":"; quote(j, t); }
        j += "}";
        std::vector<uint32_t> head(2 * (size_t) n);
        std::string text;
        for (int i = 0; i < n; ++i) {
            const auto & d = v.get_token_data(i);
            head[i] = (uint32_t) d.attr; head[n + i] = (uint32_t) d.text.size(); text += d.text;
        }
        a.blob.assign((const char *) head.data(), head.size() * 4); a.blob += text;
        return a;
    }

    Answer tokenize(const std::string & text, bool special, bool marks) const {
        needs_vocab();
        const auto ids = model->vocab.tokenize(text, special, marks);
        Answer a;
        a.blob.assign((const char *) ids.data(), ids.size() * sizeof(llama_token));
        return a;
    }

    Answer pieces(const std::string & blob, bool marks) const {
        needs_vocab();
        const size_t n = blob.size() / 4;
        std::vector<uint32_t> sizes(n);
        std::string text;
        for (size_t i = 0; i < n; ++i) {
            int32_t id; memcpy(&id, &blob[i * 4], 4);
            if (id < 0 || id >= llama_vocab_n_tokens(&model->vocab)) throw std::runtime_error("token " + std::to_string(id) + " is not in this model's vocabulary");
            if (!marks && (model->vocab.token_get_attr(id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN))) continue;
            const std::string & p = model->vocab.token_to_piece(id);
            sizes[i] = (uint32_t) p.size(); text += p;
        }
        Answer a;
        a.blob.assign((const char *) sizes.data(), n * 4); a.blob += text;
        return a;
    }

    void needs_vocab() const { if (model->vocab.get_type() == LLAMA_VOCAB_TYPE_NONE) throw std::runtime_error("this file has no vocabulary"); }
};

// ------------------------------------------------------------------------------------------------------------- requests

static std::unique_ptr<Model> M;
static int position() { return M ? M->pos : 0; }

static std::vector<std::string> cut(const std::string & blob) {     // at its 0 bytes
    std::vector<std::string> o;
    for (size_t at = 0; at <= blob.size();) { const size_t end = std::min(blob.find('\0', at), blob.size()); o.push_back(blob.substr(at, end - at)); at = end + 1; }
    return o;
}

// Periscope can go while this is busy. (Elsewhere main() watches for that.)
static bool left_alone(void *) {
#ifdef _WIN32
    HANDLE in = (HANDLE) _get_osfhandle(0);
    return GetFileType(in) == FILE_TYPE_PIPE && !PeekNamedPipe(in, nullptr, 0, nullptr, nullptr, nullptr);
#else
    return false;
#endif
}

// A file with its weights in fewer bits. The same call, with the same settings, as in llama.cpp's tools/quantize.
static Answer quantize(const std::string & type, int threads, long mb, bool dry, const std::vector<std::string> & files) {
    static const std::unordered_map<std::string, llama_ftype> TYPES = {
        { "F32",    LLAMA_FTYPE_ALL_F32 },         { "F16",    LLAMA_FTYPE_MOSTLY_F16 },    { "BF16",   LLAMA_FTYPE_MOSTLY_BF16 },
        { "Q8_0",   LLAMA_FTYPE_MOSTLY_Q8_0 },     { "Q6_K",   LLAMA_FTYPE_MOSTLY_Q6_K },   { "Q5_K_M", LLAMA_FTYPE_MOSTLY_Q5_K_M },
        { "Q5_K_S", LLAMA_FTYPE_MOSTLY_Q5_K_S },   { "Q5_1",   LLAMA_FTYPE_MOSTLY_Q5_1 },   { "Q5_0",   LLAMA_FTYPE_MOSTLY_Q5_0 },
        { "Q4_K_M", LLAMA_FTYPE_MOSTLY_Q4_K_M },   { "Q4_K_S", LLAMA_FTYPE_MOSTLY_Q4_K_S }, { "Q4_1",   LLAMA_FTYPE_MOSTLY_Q4_1 },
        { "Q4_0",   LLAMA_FTYPE_MOSTLY_Q4_0 },     { "IQ4_NL", LLAMA_FTYPE_MOSTLY_IQ4_NL }, { "IQ4_XS", LLAMA_FTYPE_MOSTLY_IQ4_XS },
        { "Q3_K_L", LLAMA_FTYPE_MOSTLY_Q3_K_L },   { "Q3_K_M", LLAMA_FTYPE_MOSTLY_Q3_K_M }, { "Q3_K_S", LLAMA_FTYPE_MOSTLY_Q3_K_S },
        { "IQ3_M",  LLAMA_FTYPE_MOSTLY_IQ3_M },    { "IQ3_S",  LLAMA_FTYPE_MOSTLY_IQ3_S },  { "Q2_K",   LLAMA_FTYPE_MOSTLY_Q2_K },
    };
    const auto it = TYPES.find(type);
    if (it == TYPES.end()) throw std::runtime_error("no such size: " + type);
    if (files.size() < 2) throw std::runtime_error("the request quantize is missing something");
    llama_model_quantize_params p = llama_model_quantize_default_params();
    p.ftype = it->second; p.nthread = threads; p.dry_run = dry; p.allow_requantize = true;
    p.max_buf_size = (size_t) std::max(16l, mb) << 20;
    p.abort_callback = left_alone;
    std::vector<std::string> names;                                         // llama.cpp takes them as regular expressions
    for (size_t i = 2; i < files.size(); i++) {
        std::string n = "^";
        for (const char c : files[i]) { if (!isalnum((unsigned char) c) && c != '_') n += '\\'; n += c; }
        names.push_back(n + "$");
    }
    std::vector<llama_model_tensor_override> keep;
    for (const auto & n : names) keep.push_back({ n.c_str(), GGML_TYPE_Q8_0 });
    keep.push_back({ nullptr, GGML_TYPE_COUNT });
    if (!names.empty()) p.tt_overrides = keep.data();
    Answer a;
    struct Listen { Listen(std::string & to) { HEARD = &to; } ~Listen() { HEARD = nullptr; } } listen(a.blob);
    if (llama_model_quantize(files[0].c_str(), files[1].c_str(), &p)) throw std::runtime_error("the smaller file wasn't made");
    return a;
}

static Answer serve(const std::vector<std::string> & w, const std::string & blob) {
    const std::string & command = w[0];
    auto arg = [&](size_t i) -> const std::string & { if (i >= w.size()) throw std::runtime_error("the request " + command + " is missing something"); return w[i]; };
    Answer a;
    if (command == "open") {
        M.reset();
        const std::vector<std::string> files = cut(blob);
        const long n = atol(arg(1).c_str());
        if (n < 1 || n > (1 << 24)) throw std::runtime_error("that is no length for a text");
        auto m = std::make_unique<Model>();
        m->n_ctx = (uint32_t) n; m->real = arg(2) == "real";
        if (m->real) m->load_real(files); else m->load(files, arg(2) == "words");
        m->restart();
        M = std::move(m);
        a.json = M->facts();
        return a;
    }
    if (command == "quantize") return quantize(arg(1), atoi(arg(2).c_str()), atol(arg(3).c_str()), arg(4) == "1", cut(blob));
    if (!M) throw std::runtime_error("no model is open");
    if (command == "vocab")    return M->words();
    if (command == "tokenize") return M->tokenize(blob, arg(1) == "1", arg(2) == "1");
    if (command == "pieces")   return M->pieces(blob, arg(1) == "1");
    if (!M->ctx) throw std::runtime_error("only the vocabulary of this model was opened");
    if (command == "watch")    { if (!M->real) throw std::runtime_error("nothing is computed here"); M->watched.clear(); for (auto & n : cut(blob)) M->watched.insert(n); M->restart(); return a; }
    if (command == "step")     return M->step(blob, arg(1));
    if (command == "skip")     return M->skip(blob);
    if (command == "forget")   { M->forget(atoi(arg(1).c_str())); return a; }
    if (command == "rewind")   { a.json = M->rewind(atoi(arg(1).c_str())) ? "{\"done\":true}" : "{\"done\":false}"; return a; }
    if (command == "clear")    { M->rewind(0); return a; }
    if (command == "lora")     { a.json = M->lora(arg(1) == "1"); return a; }
    if (command == "crash")    { if (arg(1) == "assert") GGML_ASSERT(!"asked to"); if (arg(1) == "memory") *(volatile int *) 8 = 1; }     // (for the tests)
    throw std::runtime_error("unknown request " + command);
}

static bool line(std::string & s) {
    s.clear();
    for (int c; (c = fgetc(stdin)) != EOF;) { if (c == '\n') return true; if (s.size() > 4096) return false; s += (char) c; }
    return false;
}

int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "--version")) {      // which llama.cpp is in it (build.py says)
        puts("llama.cpp " LLAMA_CPP_TAG " " LLAMA_CPP_COMMIT);
        return 0;
    }
#ifdef _WIN32
    _setmode(0, _O_BINARY); _setmode(1, _O_BINARY);
    ANSWERS = _dup(1); _dup2(2, 1);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);     // no window when it crashes
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    AddVectoredExceptionHandler(1, touched);
#else
    ANSWERS = dup(1); dup2(2, 1);             // whatever prints to stdout must not get between the answers
    watch_for_crashes();
    std::thread([parent = getppid()] {        // Periscope can go while this is busy: don't stay behind
        while (getppid() == parent) std::this_thread::sleep_for(std::chrono::milliseconds(500));
        _exit(0);
    }).detach();
#endif
    std::set_terminate(terminated);
    ggml_set_abort_callback(aborted);
    llama_log_set(log_line, nullptr);
    llama_backend_init();

    std::string head;
    while (line(head)) {
        std::vector<std::string> w;
        for (size_t at = 0; at < head.size();) { const size_t end = std::min(head.find(' ', at), head.size()); if (end > at) w.push_back(head.substr(at, end - at)); at = end + 1; }
        SAID.clear();
        if (w.size() < 2) { fail("not a request", true); return 2; }
        std::string blob;
        try { blob.resize((size_t) strtoull(w.back().c_str(), nullptr, 10)); } catch (const std::exception &) { fail("not a request", true); return 2; }
        w.pop_back();
        if (blob.size() && fread(&blob[0], 1, blob.size(), stdin) != blob.size()) break;
        Answer a;
        try { a = serve(w, blob); }
        catch (const std::exception & e) { fail(e.what(), false); continue; }
        answer("ok", a.json, a.blob);
    }
    fflush(stderr);
    _exit(0);                                 // nothing to save, and a big model's bookkeeping takes a while to take apart
}
