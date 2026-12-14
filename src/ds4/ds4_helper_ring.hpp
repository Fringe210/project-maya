// src/ds4/ds4_helper_ring.hpp - the helper DLL's ring mode (ds4_helper.h): the kernels that wait for a request on the
// device and answer it into host-mapped memory (ds4_helper_ring.cu, HIP), driven by ds4_helper.cpp.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace maya::ds4::helper_ring {

constexpr int kMaxTok = 16;   // a DSpark verify window's tokens at most (ds4_helper.cpp's kMaxTok)
constexpr int kPlan = 8;      // a token's plan entries (picks at most)

// One request slot in host-mapped memory: the caller writes the rows and the header, seq last; the device reads.
struct ReqHead {
    unsigned seq;
    int n_tok, k, skip;
    int pad[12];                       // (the header 64 bytes)
    int32_t slot[kMaxTok * kPlan];     // [t * 8 + i]: the helper's slot of token t's pick i, -1 none
    float w[kMaxTok * kPlan];
};
constexpr size_t kXOff = 1280;   // the rows' offset in a slot (past the header and its tables, 256-aligned)
static_assert(sizeof(ReqHead) <= kXOff, "ring request header");

inline size_t req_stride(int max_tok, int n_embd) {
    return (kXOff + (size_t) max_tok * (size_t) n_embd * 4 + 255) & ~(size_t) 255;
}

struct TakeArgs {
    const unsigned char* req = nullptr;    // the slot's request (device address of the host-mapped ring)
    unsigned seq = 0;
    int T = 0, K = 0, layer = 0, n_embd = 0, n_slots = 0;
    int window = 0;                        // 1: the window's groups too (T > 1)
    const unsigned long long* slot_addr = nullptr;   // [n_slots] each slot's blob, 0: not uploaded
    const int* slot_layer = nullptr;                 // [n_slots] the layer its blob was uploaded for
    const unsigned* abort = nullptr;       // the abort word (device address of the host-mapped answer block's)
    unsigned long long timeout = 0;        // the wait's limit, wall_clock64 ticks
    unsigned long long* pp = nullptr;      // [T * 8] the plan (0: not computed here)
    float* pw = nullptr;                   // [T * 8]
    unsigned long long* gp = nullptr;      // the window's groups (win_experts' WinArgs)
    int* gs = nullptr;
    int* ge = nullptr;
    int* ng = nullptr;
    float* x = nullptr;                    // [T][n_embd] the rows, on the device
    int* state = nullptr;                  // [0] 1: compute, [1] the status
};
struct AnswerArgs {
    const float* out = nullptr;            // [T][n_embd] the device's sums
    float* res = nullptr;                  // the slot's answer rows (device address of host-mapped memory)
    unsigned* done = nullptr;              // the slot's answer sequence (device address)
    unsigned* status = nullptr;            // the slot's status (device address)
    const int* state = nullptr;
    unsigned seq = 0;
    int T = 0, n_embd = 0;
};
// (launch errors: false)
bool take(const TakeArgs& a, cudaStream_t s);
bool answer(const AnswerArgs& a, cudaStream_t s);

}  // namespace maya::ds4::helper_ring
