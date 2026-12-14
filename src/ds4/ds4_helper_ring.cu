// src/ds4/ds4_helper_ring.cu - the helper DLL's ring mode kernels (ds4_helper_ring.hpp; HIP only).
//
// take: one block.  Its thread 0 waits on the device for the request's sequence in the host-mapped ring (the abort word
// and the wait's limit end it), then the block builds the plan and - a window - the groups, exactly as ds4h_submit
// builds them on the host (entries in t * 8 + i order, a group a distinct slot in the order of its first entry, a
// group's entries ascending), and copies the rows to the device.  A bad slot (out of range, not uploaded, another
// layer's) or a request of another shape: status 1, nothing computed.  The expert kernels then run on the plan as in
// ds4h_submit (an empty plan: every block returns at once).  answer: one block - the sums into the slot's host-mapped
// rows, then the status, then the sequence (each after a system fence).
#include "ds4_helper_ring.hpp"

namespace maya::ds4::helper_ring {
namespace {

constexpr int kThreads = 256;
constexpr int kEnt = kMaxTok * kPlan;

typedef unsigned int u32x4_v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int ld_int(const int* p) { return *(const volatile int*) p; }

__global__ void __launch_bounds__(kThreads) take_kernel(const TakeArgs a) {
    __shared__ int s_live, s_status, s_ngrp, s_nent;
    __shared__ int s_slot[kEnt];     // an entry's helper slot, -1 none
    __shared__ int s_lead[kEnt];     // the first entry of its slot
    __shared__ int s_rank[kEnt];     // its place among its slot's entries
    __shared__ int s_cnt[kEnt];      // (a leader) its slot's entries
    __shared__ int s_grp[kEnt];      // (a leader) its group
    __shared__ int s_start[kEnt + 1];
    const int tid = threadIdx.x;
    const ReqHead* r = reinterpret_cast<const ReqHead*>(a.req);
    if (tid == 0) {
        int status = 0;
        const unsigned long long t0 = wall_clock64();
        for (;;) {
            if (*(const volatile unsigned*) &r->seq == a.seq) break;
            if (*(const volatile unsigned*) a.abort != 0u || wall_clock64() - t0 > a.timeout) {
                status = 2;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        __threadfence_system();
        int live = status == 0;
        if (live) {
            if (ld_int(&r->n_tok) != a.T || ld_int(&r->k) != a.K) {
                status = 1;
                live = 0;
            } else if (ld_int(&r->skip) != 0) {
                live = 0;
            }
        }
        s_live = live;
        s_status = status;
        s_ngrp = 0;
        s_nent = 0;
    }
    __syncthreads();
    const int T = a.T, K = a.K, n = T * kPlan;
    float w = 0.0f;
    unsigned long long p = 0ull;
    if (tid < kEnt) {
        int sl = -1;
        if (s_live && tid < n && tid % kPlan < K) {
            sl = ld_int(&r->slot[tid]);
            if (sl >= 0) {
                if (sl >= a.n_slots || a.slot_addr[sl] == 0ull || a.slot_layer[sl] != a.layer) {
                    atomicExch(&s_status, 1);
                    sl = -1;
                } else {
                    p = a.slot_addr[sl];
                    w = __uint_as_float(*(const volatile unsigned*) &r->w[tid]);
                }
            }
        }
        s_slot[tid] = sl;
    }
    __syncthreads();
    if (tid == 0 && s_status != 0) s_live = 0;
    __syncthreads();
    const int live = s_live;
    if (!live) p = 0ull, w = 0.0f;
    if (tid < n) {
        a.pp[tid] = p;
        a.pw[tid] = w;
    }
    if (a.window) {
        // (the groups: the host's loop in parallel - a leader each slot's first entry, the entries of a group ascending)
        if (tid < n) {
            const int sl = live ? s_slot[tid] : -1;
            int lead = tid, rank = 0, cnt = 0;
            if (sl >= 0) {
                for (int e = 0; e < tid; ++e)
                    if (s_slot[e] == sl) {
                        if (lead == tid) lead = e;
                        ++rank;
                    }
                if (lead == tid)
                    for (int e = tid; e < n; ++e) cnt += s_slot[e] == sl;
            }
            s_lead[tid] = sl >= 0 ? lead : -1;
            s_rank[tid] = rank;
            s_cnt[tid] = cnt;
        }
        __syncthreads();
        if (tid == 0) {
            int ng = 0, ne = 0;
            for (int e = 0; e < n; ++e)
                if (s_lead[e] == e) {
                    s_grp[e] = ng;
                    s_start[ng] = ne;
                    ++ng;
                    ne += s_cnt[e];
                }
            s_start[ng] = ne;
            s_ngrp = ng;
            s_nent = ne;
        }
        __syncthreads();
        if (tid < n && s_lead[tid] >= 0) {
            const int g = s_grp[s_lead[tid]];
            a.ge[s_start[g] + s_rank[tid]] = tid;
            if (s_lead[tid] == tid) {
                a.gp[g] = p;
                a.gs[g] = s_start[g];
            }
        }
        if (tid == 0) {
            a.gs[s_ngrp] = s_nent;
            *a.ng = s_ngrp;
        }
    }
    if (live) {
        const int n4 = a.n_embd / 4;
        const unsigned char* xs = a.req + kXOff;
        for (int t = 0; t < T; ++t) {
            const u32x4_v* src = reinterpret_cast<const u32x4_v*>(xs + (size_t) t * a.n_embd * 4);
            float4* dst = reinterpret_cast<float4*>(a.x + (size_t) t * a.n_embd);
            for (int q = tid; q < n4; q += kThreads) {
                const u32x4_v v = *(const volatile u32x4_v*) (src + q);
                dst[q] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z),
                                     __uint_as_float(v.w));
            }
        }
    }
    if (tid == 0) {
        a.state[0] = live;
        a.state[1] = s_status;
    }
}

__global__ void __launch_bounds__(kThreads) answer_kernel(const AnswerArgs a) {
    __shared__ int s_live;
    if (threadIdx.x == 0) s_live = a.state[0];
    __syncthreads();
    if (s_live) {
        const int n4 = a.T * a.n_embd / 4;
        const float4* src = reinterpret_cast<const float4*>(a.out);
        float4* dst = reinterpret_cast<float4*>(a.res);
        for (int q = threadIdx.x; q < n4; q += kThreads) dst[q] = src[q];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned*) a.status = (unsigned) a.state[1];
        __threadfence_system();
        *(volatile unsigned*) a.done = a.seq;
        __threadfence_system();
    }
}

}  // namespace

bool take(const TakeArgs& a, cudaStream_t s) {
    take_kernel<<<1, kThreads, 0, s>>>(a);
    return cudaGetLastError() == cudaSuccess;
}

bool answer(const AnswerArgs& a, cudaStream_t s) {
    answer_kernel<<<1, kThreads, 0, s>>>(a);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace maya::ds4::helper_ring
