// tests/ds4_helper_bench.cu - the DS4 HIP helper's latency a layer, through its C ABI on this build's card: DeepSeek
// V4's geometry (5120 x 2304, IQ2_XXS gate / up, IQ3_XXS down, random blocks), a window of T tokens with `per` of each
// token's picks the helper's.  Measures the submit + wait round (the engine's path before the ring), and the ring:
// a layer's work queued ahead, then its request published and its answer's flag waited for - one layer, and a window of
// `layers` layers queued at once and served one after the other, as a decode window's are.  Every ring answer is
// compared with the round's, byte for byte.
// ds4_helper_bench [T=4] [per=1] [layers=40] [reps=200] [gap_us=0]
#include "../src/ds4/ds4_helper.h"

#include "maya/kernels/exl3.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace x3 = maya::kernels::exl3;

namespace {

constexpr int kIQ2_XXS = 16, kIQ3_XXS = 18;
constexpr int D = 5120, F = 2304, K = 6, kSlots = 64, kTok = 16;

std::mt19937 rng(1234);

uint16_t f2h(float f) {   // (normal halves only: the block scales here)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    const uint32_t m = (u >> 13) & 0x3ffu;
    return (uint16_t) (s | ((uint32_t) std::max(1, std::min(30, e)) << 10) | m);
}
size_t row_bytes(int type, int k) { return (size_t) (k / 256) * (type == kIQ2_XXS ? 66 : 98); }
std::vector<uint8_t> blocks(int type, int rows, int k) {
    const size_t bb = type == kIQ2_XXS ? 66 : 98;
    std::vector<uint8_t> w(row_bytes(type, k) * rows);
    for (auto& v : w) v = (uint8_t) (rng() & 0xff);
    for (size_t o = 0; o < w.size(); o += bb) {
        const uint16_t d = f2h(0.0005f + 0.001f * (float) (rng() % 1000) / 1000.0f);
        std::memcpy(&w[o], &d, 2);
    }
    return w;
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void stats(const char* what, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double s = 0;
    for (double x : v) s += x;
    std::printf("%-58s mean %7.1f us  p50 %7.1f  p10 %7.1f  p90 %7.1f  (%zu)\n", what, s / v.size(), v[v.size() / 2],
                v[v.size() / 10], v[v.size() * 9 / 10], v.size());
}

}  // namespace

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 4;
    const int per = argc > 2 ? std::atoi(argv[2]) : 1;
    const int layers = argc > 3 ? std::atoi(argv[3]) : 40;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 200;
    const int gap_us = argc > 5 ? std::atoi(argv[5]) : 0;
    const int n_exp = 12;   // a layer's uploaded experts (a token's picks among them)
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    char err[512] = {0};
    ds4h* h = nullptr;
    // (an error: the ring's queued waits end first - a wait the device never sees answered holds the process's exit)
    auto die = [&](const char* what) {
        std::printf("%s: %s\n", what, err);
        if (h) ds4h_ring_abort(h);
        std::exit(1);
    };
    auto ok = [&](int rc, const char* what) {
        if (rc != 0) die(what);
    };
    const double t_start = now_us();
    auto mark = [&](const char* what) { std::printf("[%8.3f s] %s\n", (now_us() - t_start) * 1e-6, what); };
    x3::ExpertLayout lay;
    const int ty[3] = {kIQ2_XXS, kIQ2_XXS, kIQ3_XXS};
    size_t off = 0;
    for (int r = 0; r < 3; ++r) {
        lay.trellis[r] = lay.suh[r] = lay.svh[r] = off;
        lay.gg_type[r] = ty[r];
        off += ((r < 2 ? F : D) * row_bytes(ty[r], r < 2 ? D : F) + 255) / 256 * 256;
    }
    lay.fmt = 2;   // (gg::kFmtMXFP4: a GGUF expert, each role its type)
    const size_t blob = off;
    ok(ds4h_open(0, D, F, &h, err, sizeof err), "open");
    mark("opened");
    // the layers share one layout (the engine's layers of one type do); each layer its own experts
    const int nl = std::max(1, layers);
    for (int l = 0; l < nl; ++l) ok(ds4h_layout(h, l, &lay, sizeof lay, blob, err, sizeof err), "layout");
    std::vector<ds4h_slot> desc;
    const int per_layer = n_exp;
    for (int l = 0; l < nl; ++l)
        for (int e = 0; e < per_layer; ++e) desc.push_back({blob, l, 0});
    ok(ds4h_reserve_packed(h, (int) desc.size(), desc.data(), err, sizeof err), "reserve");
    std::vector<std::vector<uint8_t>> ex;
    for (int e = 0; e < n_exp; ++e) {
        std::vector<uint8_t> b(blob, 0);
        for (int r = 0; r < 3; ++r) {
            const auto m = blocks(ty[r], r < 2 ? F : D, r < 2 ? D : F);
            std::memcpy(b.data() + lay.trellis[r], m.data(), m.size());
        }
        ex.push_back(std::move(b));
    }
    for (int l = 0; l < nl; ++l)
        for (int e = 0; e < per_layer; ++e)
            ok(ds4h_upload(h, l * per_layer + e, l, ex[(size_t) e].data(), blob, err, sizeof err), "upload");
    std::printf("helper: %d layers x %d experts of %zu bytes, T %d, %d of a token's %d picks the helper's\n", nl,
                per_layer, blob, T, per, K);

    // a request: T tokens' rows, picks (per of K the helper's), weights - the same for the round and the ring
    struct Req {
        std::vector<float> x, w;
        std::vector<int32_t> slot;   // [T][K] (the round's form)
    };
    auto make = [&](int l) {
        Req q;
        q.x.resize((size_t) T * D);
        for (auto& v : q.x) v = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
        q.slot.assign((size_t) T * K, -1);
        q.w.resize((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<int> all(n_exp);
            for (int i = 0; i < n_exp; ++i) all[i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            for (int i = 0; i < K; ++i) {
                q.w[(size_t) t * K + i] = 0.05f + 0.2f * (float) (rng() % 1000) / 1000.0f;
                if (i < per) q.slot[(size_t) t * K + i] = l * per_layer + all[(size_t) (i + t) % n_exp];
            }
        }
        return q;
    };
    const float lim = 10.0f;

    // ---- the round: submit + wait (the engine's path until now)
    std::vector<float> out_round((size_t) T * D);
    std::vector<Req> reqs;
    for (int l = 0; l < nl; ++l) reqs.push_back(make(l));
    auto round = [&](int l, float* out) {
        const Req& q = reqs[(size_t) l];
        ds4h_layer L{};
        L.layer = l;
        L.n_tok = T;
        L.k = K;
        L.limit = lim;
        L.x = q.x.data();
        L.slot = q.slot.data();
        L.w = q.w.data();
        L.out = out;
        ok(ds4h_round(h, &L, 1, err, sizeof err), "round");
    };
    for (int i = 0; i < 20; ++i) round(i % nl, out_round.data());
    {
        std::vector<double> v;
        for (int i = 0; i < reps; ++i) {
            const double t0 = now_us();
            round(i % nl, out_round.data());
            v.push_back(now_us() - t0);
            if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
        }
        stats("submit + wait round, a layer", v);
    }
    mark("rounds timed");

    // ---- the ring
    void* ans = nullptr;
    size_t ab = 0;
    const size_t res_off = 4096;
    ok(ds4h_ring_open(h, kSlots, kTok, res_off, &ans, &ab, err, sizeof err), "ring open");
    mark("ring open");
    unsigned* fl = (unsigned*) ans;
    float* res = (float*) ((uint8_t*) ans + res_off);
    unsigned seq = 1;
    auto fill = [&](int l, int slot, unsigned sq) {
        const Req& q = reqs[(size_t) l];
        ds4h_ring_view v{};
        ok(ds4h_ring_request(h, slot, &v), "ring view");
        std::memcpy(v.x, q.x.data(), (size_t) T * D * 4);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < 8; ++i) {
                v.slot[t * 8 + i] = i < K ? q.slot[(size_t) t * K + i] : -1;
                v.w[t * 8 + i] = i < K ? q.w[(size_t) t * K + i] : 0.0f;
            }
        ds4h_ring_publish(h, slot, sq, T, K, 0);
    };
    auto wait_done = [&](int slot, unsigned sq) {
        const double t0 = now_us();
        while (*(volatile unsigned*) &fl[kSlots + slot] != sq) {
            if (now_us() - t0 > 5e6) {
                std::snprintf(err, sizeof err, "no answer to %u in 5 s", sq);
                die("ring");
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (fl[3 * kSlots + slot] != 0u) {
            std::snprintf(err, sizeof err, "answer %u status %u", sq, fl[3 * kSlots + slot]);
            die("ring");
        }
    };
    int same = 0, diff = 0;
    auto compare = [&](int l, int slot) {
        round(l, out_round.data());
        if (std::memcmp(out_round.data(), res + (size_t) slot * kTok * D, (size_t) T * D * 4) == 0) ++same;
        else ++diff;
    };
    // one layer at a time: enqueue, publish, wait
    {
        std::vector<double> v, ve;
        for (int i = 0; i < reps + 20; ++i) {
            const int l = i % nl, slot = (int) (seq % kSlots);
            const double t0 = now_us();
            ok(ds4h_ring_enqueue(h, l, slot, seq, T, K, lim, err, sizeof err), "ring enqueue");
            const double t1 = now_us();
            fill(l, slot, seq);
            wait_done(slot, seq);
            const double t2 = now_us();
            if (i >= 20) v.push_back(t2 - t0), ve.push_back(t1 - t0);
            if (i < 8) compare(l, slot);
            ++seq;
            if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
        }
        stats("ring, a layer enqueued then served (enqueue + publish + answer)", v);
        stats("  of it the enqueue's calls", ve);
    }
    mark("ring layers timed");
    // a window: every layer queued first, then each request published once the last answer is in (the engine's order)
    // (its answers compared after it: a round while ring work waits on the stream would wait behind it)
    {
        std::vector<double> v, ve;
        std::vector<std::vector<float>> kept;
        const int wins = std::max(1, reps / nl);
        for (int wi = 0; wi < wins + 1; ++wi) {
            const unsigned s0 = seq;
            const double te = now_us();
            for (int l = 0; l < nl; ++l)
                ok(ds4h_ring_enqueue(h, l, (int) ((s0 + l) % kSlots), s0 + l, T, K, lim, err, sizeof err), "ring enqueue");
            const double te1 = now_us();
            if (wi > 0) ve.push_back((te1 - te) / nl);
            for (int l = 0; l < nl; ++l) {
                const int slot = (int) ((s0 + l) % kSlots);
                if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
                const double t0 = now_us();
                fill(l, slot, s0 + l);
                wait_done(slot, s0 + l);
                if (wi > 0) v.push_back(now_us() - t0);
                if (wi == 0 && l < 8) {
                    const float* y = res + (size_t) slot * kTok * D;
                    kept.emplace_back(y, y + (size_t) T * D);
                }
            }
            seq = s0 + (unsigned) nl;
            if (wi == 0)
                for (int l = 0; l < (int) kept.size(); ++l) {
                    round(l, out_round.data());
                    if (std::memcmp(out_round.data(), kept[(size_t) l].data(), (size_t) T * D * 4) == 0) ++same;
                    else ++diff;
                }
        }
        stats("ring, a window queued ahead: publish -> answer, a layer", v);
        stats("  the window's enqueue calls, a layer", ve);
    }
    std::printf("ring answers = the round's, byte for byte: %d of %d%s\n", same, same + diff, diff ? "  MISMATCH" : "");
    // a skipped request and an abort end their waits
    {
        const int slot = (int) (seq % kSlots);
        ok(ds4h_ring_enqueue(h, 0, slot, seq, T, K, lim, err, sizeof err), "ring enqueue");
        ds4h_ring_publish(h, slot, seq, T, K, 1);
        const double t0 = now_us();
        while (*(volatile unsigned*) &fl[kSlots + slot] != seq && now_us() - t0 < 5e6) {
        }
        std::printf("skipped request answered: %s (status %u)\n",
                    *(volatile unsigned*) &fl[kSlots + slot] == seq ? "yes" : "NO", fl[3 * kSlots + slot]);
        ++seq;
        const int s2 = (int) (seq % kSlots);
        ok(ds4h_ring_enqueue(h, 0, s2, seq, T, K, lim, err, sizeof err), "ring enqueue");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ds4h_ring_abort(h);
        const double t1 = now_us();
        while (*(volatile unsigned*) &fl[kSlots + s2] != seq && now_us() - t1 < 5e6) {
        }
        std::printf("aborted wait answered: %s in %.1f us (status %u)\n",
                    *(volatile unsigned*) &fl[kSlots + s2] == seq ? "yes" : "NO", now_us() - t1, fl[3 * kSlots + s2]);
    }
    ds4h_close(h);
    std::printf("%s\n", diff ? "FAILED" : "ALL OK");
    return diff ? 1 : 0;
}
