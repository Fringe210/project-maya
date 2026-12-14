// src/ds4/ds4_helper.h - the expert helper's C ABI.
//
// The CUDA engine (maya-ds4 on the primary card) drives a second, HIP-built DLL that owns routed experts on another
// vendor's card and computes them per decode round.  The two runtimes coexist in one process (spike-hippeer); every
// expert's blob is uploaded once at load, and a round ships the tokens' hidden states, the slots they routed to, and
// their weights through host memory - the helper answers with its part of every token's output (the caller adds its
// own device part and its CPU lane's).
#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(DS4H_BUILD)
#define DS4H_API __declspec(dllexport)
#else
#define DS4H_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds4h ds4h;

typedef struct ds4h_layer {
    int layer;             // the model's layer (selects the layout given to ds4h_layout)
    int n_tok;             // the round's tokens (a DSpark verify window; at most 16)
    int k;                 // routed experts a token (6 for DeepSeek-V4.1; at most 8)
    float limit;           // the model's clamped SwiGLU limit
    const float* x;        // [n_tok][n_embd] hidden states, F32
    const int32_t* slot;   // [n_tok][k] the helper's slots; -1: not the helper's (its part is skipped)
    const float* w;        // [n_tok][k] the routing weights
    float* out;            // [n_tok][n_embd] the helper's weighted sum (the caller adds its own)
} ds4h_layer;

typedef struct ds4h_stats {
    int64_t rounds;
    int64_t experts;       // expert evaluations computed
    int64_t uploads;
    double last_round_ms;
    double total_round_ms;
} ds4h_stats;

// Opens the helper on HIP device `device`.  0 on success; otherwise `err` holds the message.
DS4H_API int ds4h_open(int device, int n_embd, int n_ff, ds4h** out, char* err, size_t cap);
// The experts' blob layout for one layer: the bytes of a maya::kernels::exl3::ExpertLayout (fmt 2, GGUF) and the
// blob's stride in bytes (each layer may use its own GGUF types).
DS4H_API int ds4h_layout(ds4h* h, int layer, const void* layout_bytes, size_t bytes, size_t stride, char* err, size_t cap);
// Allocates `slots` expert blobs of `stride` bytes each in the helper's VRAM (one arena).
DS4H_API int ds4h_reserve(ds4h* h, int slots, size_t stride, char* err, size_t cap);
// Packed arena extension: exact layer/size binding per slot, 256-byte aligned offsets.
// The original fixed-stride reserve and version-1 entry points remain supported.
typedef struct ds4h_slot { uint64_t bytes; int32_t layer; uint32_t reserved; } ds4h_slot;
typedef struct ds4h_memory {
    uint64_t allocated_bytes, payload_bytes, padding_bytes;
    int32_t slots, packed;
} ds4h_memory;
DS4H_API int ds4h_reserve_packed(ds4h* h, int slots, const ds4h_slot* desc, char* err, size_t cap);
DS4H_API void ds4h_get_memory(ds4h* h, ds4h_memory* out);
// Copies one assembled expert blob (the primary's pinned-pool format) into slot `slot`, laid out as `layer`'s.
DS4H_API int ds4h_upload(ds4h* h, int slot, int layer, const void* blob, size_t bytes, char* err, size_t cap);
// Runs one decode round: every layer in order on the helper's stream, one device sync at the end.
DS4H_API int ds4h_round(ds4h* h, const ds4h_layer* layers, int n_layers, char* err, size_t cap);
// The same, split: submit enqueues the layers (nothing waited for), wait takes the device sync - the caller's own
// work runs between them
DS4H_API int ds4h_submit(ds4h* h, const ds4h_layer* layers, int n_layers, char* err, size_t cap);
DS4H_API int ds4h_wait(ds4h* h, char* err, size_t cap);
DS4H_API void ds4h_get_stats(ds4h* h, ds4h_stats* out);
DS4H_API void ds4h_close(ds4h* h);

// ---- ring mode (optional exports: an engine looks them up one by one, ds4h_version stays 1) ----
// A decode window's layers are queued on the helper's stream before their requests exist: each layer's kernels wait
// on the device for its request in the request ring (host-mapped memory the caller fills, then publishes), compute
// its experts, and write the answer - the token sums, then the answer's sequence - straight into the answer block,
// host-mapped too.  No submit and no device sync a layer: on Windows a submit + sync round costs some 0.25-0.35 ms
// of driver and wake-up latency whatever the work, a window of 40 layers 10-15 ms.
//
// The answer block (ds4h_ring_open allocates it, fine-grained: the host and the device spin on its words):
//   uint32 flags[0 .. slots)          the caller's own (never written here)
//   uint32 flags[slots + s]           answer s's sequence, written by the device last
//   uint32 flags[3 * slots + s]       answer s's status: 0 ok, 1 the request's shape or a slot not the layer's, 2 aborted
//                                     or not published within the wait's limit (MAYA_DS4_HIP_RING_WAIT_MS, 1500)
//   uint32 flags[4 * slots]           abort (ds4h_ring_abort): every queued wait ends at once
//   float  at byte res_off            [slots][max_tok][n_embd] the answers' token sums (a request with skip set: none)
// Requests and answers share the slot index s (the caller's ring position); an answer's rows are read only after its
// sequence is up.  The work of a slot runs in the order ds4h_ring_enqueue was called: requests must be published in it.
typedef struct ds4h_ring_view {
    float* x;         // [max_tok][n_embd] the request's hidden states
    int32_t* slot;    // [max_tok][8] the helper's slots of a token's picks (pick i at [t * 8 + i]), -1 not the helper's
    float* w;         // [max_tok][8] their routing weights
} ds4h_ring_view;
DS4H_API int ds4h_ring_open(ds4h* h, int slots, int max_tok, size_t res_off, void** answers, size_t* bytes, char* err,
                            size_t cap);
DS4H_API int ds4h_ring_request(ds4h* h, int slot, ds4h_ring_view* out);
// The request in slot complete (x, slot and w written): n_tok tokens of k picks (skip: none of them the helper's - the
// queued work ends at once, no answer rows), seq written last.
DS4H_API void ds4h_ring_publish(ds4h* h, int slot, unsigned seq, int n_tok, int k, int skip);
// Queues the work of request seq in slot for `layer`: n_tok and k must be the request's (else status 1).
DS4H_API int ds4h_ring_enqueue(ds4h* h, int layer, int slot, unsigned seq, int n_tok, int k, float limit, char* err,
                               size_t cap);
// Hands what was queued to the device without waiting for it (each enqueue already does: MAYA_DS4_HIP_RING_FLUSH).
DS4H_API int ds4h_ring_flush(ds4h* h);
DS4H_API void ds4h_ring_abort(ds4h* h);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
DS4H_API int ds4h_version(void);
#ifdef __cplusplus
}
#endif
