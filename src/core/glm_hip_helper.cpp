// HIP-owned GGUF GLM experts. Only host buffers and key IDs cross this ABI.
#include "maya/core/glm_hip_helper.h"
#include "maya/kernels/glm_fast.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <string>
#ifdef GLMH_PREFILL_MMQ
#include "maya/kernels/glm_batch.hpp"
#include "maya/prefill/moe_mmq.hpp"
#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
namespace mmq = maya::prefill::mmq;
namespace gb = maya::kernels::glmb;

// Independent stream and scratch: prefill can overlap decode's helper readback of other
// immutable experts. Every DMA endpoint is allocated by the HIP runtime.
struct PrefillBatch {
    cudaStream_t stream = nullptr;
    void* arena = nullptr;
    void* pinned = nullptr;
    float* io = nullptr;
    float* gate_up = nullptr;
    void* quantized = nullptr;
    int32_t* ids = nullptr;
    int32_t* bounds = nullptr;
    int32_t* host_bounds = nullptr;
    int capacity = 0;
    std::unique_ptr<mmq::Context> context;
    ~PrefillBatch() {
        if (stream) cudaStreamSynchronize(stream);
        context.reset();
        if (arena) cudaFree(arena);
        if (pinned) cudaFreeHost(pinned);
        if (stream) cudaStreamDestroy(stream);
    }
};
#endif
namespace gf=maya::kernels::glmf;
static const char* glmh_env(const char* name, const char* legacy) {
    if (const char* value = std::getenv(name)) return value;
    return std::getenv(legacy);
}
struct glmh {
#ifdef GLMH_PREFILL_MMQ
 std::mutex prefill_mutex;
 std::unique_ptr<PrefillBatch> batch;
#endif
 int device,dim,ff; cudaStream_t stream=nullptr;
 unsigned char* pool=nullptr; size_t capacity=0,used=0;
 struct Slot {size_t offset=0,bytes=0;};std::vector<Slot> slots;
 void* arena=nullptr; void* pin=nullptr;void* transfer_pin=nullptr;size_t transfer_bytes=0;
 float *x=nullptr,*out=nullptr,*hx=nullptr,*hout=nullptr;void *xq=nullptr,*hq=nullptr;
 struct Graph {int gu,down,n;size_t off;float limit;cudaGraph_t graph;cudaGraphExec_t exec;};
 std::vector<Graph> graphs;
 bool replay=true,zero_copy=false,spin_wait=false;
 unsigned long long* hp=nullptr;float* hw=nullptr;gf::MoeDev plan;
};
static int fail(char* err,size_t cap,const char* text){if(err&&cap)std::snprintf(err,cap,"%s",text);return 1;}
static bool ck(cudaError_t e,char* err,size_t cap){if(e==cudaSuccess)return true;fail(err,cap,cudaGetErrorString(e));return false;}
// HIP owns every host DMA endpoint. A caller may pass CUDA-pinned memory;
// that buffer is accessed by the CPU only, never registered or DMA'd by HIP.
static bool transfer_room(glmh* h,size_t bytes,char* err,size_t cap){
 if(bytes<=h->transfer_bytes)return true;
 if(h->transfer_pin)cudaFreeHost(h->transfer_pin);
 h->transfer_pin=nullptr;h->transfer_bytes=0;
 const size_t n=(bytes+4095)&~size_t(4095);
 if(!ck(cudaHostAlloc(&h->transfer_pin,n,cudaHostAllocDefault),err,cap))return false;
 h->transfer_bytes=n;return true;
}
int glmh_version(){return 1;}
int glmh_open(int device,int dim,int ff,glmh** out,char* err,size_t cap){
 if(!out||dim<=0||dim>4096||dim%32||ff<=0||ff%32)return fail(err,cap,"GLM HIP: unsupported geometry");
 auto* h=new glmh();if(const char* v=glmh_env("MAYA_GLM_HIP_GRAPH", "STRATA_GLM_HIP_GRAPH"))h->replay=std::strcmp(v,"0")!=0;
 if(const char* v=glmh_env("MAYA_GLM_HIP_ZEROCOPY", "STRATA_GLM_HIP_ZEROCOPY"))h->zero_copy=std::strcmp(v,"0")!=0;
 if(const char* v=glmh_env("MAYA_GLM_HIP_SPIN_WAIT", "STRATA_GLM_HIP_SPIN_WAIT"))h->spin_wait=std::strcmp(v,"0")!=0;
 h->device=device;h->dim=dim;h->ff=ff;
 if(!ck(cudaSetDevice(device),err,cap)||!ck(cudaStreamCreateWithFlags(&h->stream,cudaStreamNonBlocking),err,cap)){delete h;return 1;}
 size_t xb=(size_t)dim*4,aq=(size_t)dim/32*36,hq=(size_t)8*ff/32*36;
 if(!ck(cudaMalloc(&h->arena,2*xb+aq+hq+2048),err,cap)||!ck(cudaHostAlloc(&h->pin,2*xb+256,h->zero_copy?cudaHostAllocMapped:cudaHostAllocDefault),err,cap)){glmh_close(h);return 1;}
 auto* at=(unsigned char*)h->arena;
 auto take=[&](size_t n){void* p=at;at+=(n+63)&~size_t(63);return p;};
 h->x=(float*)take(xb);h->out=(float*)take(xb);h->xq=take(aq);h->hq=take(hq);
 h->plan.plan_ptr=(unsigned long long*)take(64);h->plan.plan_w=(float*)take(32);h->plan.cpu_flag=(int*)take(64);
 h->hx=(float*)h->pin;h->hout=h->hx+dim;h->hp=(unsigned long long*)(h->hout+dim);h->hw=(float*)(h->hp+8);
 if(h->zero_copy){
  // Runtime-owned coherent host buffers; no CUDA-owned address is passed to HIP.
  unsigned char* mapped=nullptr;
  if(!ck(cudaHostGetDevicePointer((void**)&mapped,h->pin,0),err,cap)){glmh_close(h);return 1;}
  h->x=(float*)mapped;h->out=(float*)(mapped+xb);
  h->plan.plan_ptr=(unsigned long long*)(mapped+2*xb);h->plan.plan_w=(float*)(mapped+2*xb+64);
 }
 if(!ck(cudaMemset(h->plan.cpu_flag,0,64),err,cap)){glmh_close(h);return 1;}
 *out=h;return 0;
}
int glmh_reserve(glmh* h,int keys,size_t bytes,char* err,size_t cap){
 if(!h||keys<=0||!bytes||h->pool)return fail(err,cap,"GLM HIP: invalid reserve");
 if(!ck(cudaSetDevice(h->device),err,cap)||!ck(cudaMalloc((void**)&h->pool,bytes),err,cap))return 1;
 h->capacity=bytes;h->slots.resize(keys);return 0;
}
int glmh_upload(glmh* h,int key,const void* blob,size_t bytes,size_t stride,char* err,size_t cap){
 if(!h||!h->pool||!blob||key<0||(size_t)key>=h->slots.size()||!bytes||bytes>stride||h->used>h->capacity||stride>h->capacity-h->used||h->slots[key].bytes)return fail(err,cap,"GLM HIP: invalid upload");
 if(!ck(cudaSetDevice(h->device),err,cap)||!transfer_room(h,bytes,err,cap))return 1;
 // Keep a CPU-owned immutable reference while checking: caller-owned staging
 // must not change while a transfer is in progress.
 const bool checking=glmh_env("MAYA_GLM_HELPER_CHECK", "STRATA_GLM_HELPER_CHECK")!=nullptr;
 std::vector<unsigned char> reference;
 if(checking)reference.assign((const unsigned char*)blob,(const unsigned char*)blob+bytes);
 const void* source=checking?reference.data():blob;
 std::memcpy(h->transfer_pin,source,bytes);
 if(!ck(cudaMemcpyAsync(h->pool+h->used,h->transfer_pin,bytes,cudaMemcpyHostToDevice,h->stream),err,cap)||
    !ck(cudaStreamSynchronize(h->stream),err,cap))return 1;
 if(checking){
  if(!ck(cudaMemcpyAsync(h->transfer_pin,h->pool+h->used,bytes,cudaMemcpyDeviceToHost,h->stream),err,cap)||
     !ck(cudaStreamSynchronize(h->stream),err,cap))return 1;
  const auto* back=(const unsigned char*)h->transfer_pin;
  size_t differences=0,at=0,source_changes=0;
  for(size_t i=0;i<bytes;++i){
   if(back[i]!=reference[i]){if(differences==0)at=i;++differences;}
   if(((const unsigned char*)blob)[i]!=reference[i])++source_changes;
  }
  if(differences||source_changes){
   const unsigned first=back[at];
   if(!ck(cudaMemcpyAsync(h->transfer_pin,h->pool+h->used,bytes,cudaMemcpyDeviceToHost,h->stream),err,cap)||
      !ck(cudaStreamSynchronize(h->stream),err,cap))return 1;
   size_t repeated=0;for(size_t i=0;i<bytes;++i)repeated+=back[i]!=reference[i];
   if(const char* dir=glmh_env("MAYA_GLM_HIP_DIAGDIR", "STRATA_GLM_HIP_DIAGDIR")){
    const auto dump=[&](const char* suffix,const void* data){
     const std::string name=std::string(dir)+"/upload-"+std::to_string(key)+suffix;
     if(FILE* f=std::fopen(name.c_str(),"wb")){std::fwrite(data,1,bytes,f);std::fclose(f);}
    };
    dump("-expected.bin",reference.data());dump("-gpu.bin",back);dump("-source.bin",blob);
   }
   if(err&&cap)std::snprintf(err,cap,"GLM HIP: upload check failed key=%d pool_offset=%zu bytes=%zu gpu_differences=%zu repeated=%zu source_changes=%zu first=%zu expected=%u actual=%u reread=%u",
                           key,h->used,bytes,differences,repeated,source_changes,at,(unsigned)reference[at],first,(unsigned)back[at]);
   return 1;
  }
 }
 h->slots[key]={h->used,bytes};h->used+=stride;return 0;
}
int glmh_compute(glmh* h,int gu,int down,size_t down_off,float limit,int n,const int* keys,const float* weights,const float* x,float* out,char* err,size_t cap){
 if(!h||!h->pool||n<1||n>8||!keys||!weights||!x||!out||!gf::moe_supported(gu)||!gf::moe_supported(down))return fail(err,cap,"GLM HIP: invalid route");
 for(int i=0;i<n;++i){if(keys[i]<0||(size_t)keys[i]>=h->slots.size()||!h->slots[keys[i]].bytes||down_off>=h->slots[keys[i]].bytes)return fail(err,cap,"GLM HIP: unowned key");h->hp[i]=(unsigned long long)(h->pool+h->slots[keys[i]].offset);h->hw[i]=weights[i];}
 size_t bytes=(size_t)h->dim*4;std::memcpy(h->hx,x,bytes);
 if(!ck(cudaSetDevice(h->device),err,cap))return 1;
 auto enqueue=[&](){
  if(!h->zero_copy && (!ck(cudaMemcpyAsync(h->x,h->hx,bytes,cudaMemcpyHostToDevice,h->stream),err,cap)||!ck(cudaMemcpyAsync(h->plan.plan_ptr,h->hp,n*8,cudaMemcpyHostToDevice,h->stream),err,cap)||!ck(cudaMemcpyAsync(h->plan.plan_w,h->hw,n*4,cudaMemcpyHostToDevice,h->stream),err,cap)))return false;
  gf::quantize_q8_1(h->x,h->xq,h->dim,h->stream);
  gf::moe_gate_up(gu,h->plan,n,h->dim,h->ff,limit,h->xq,h->hq,nullptr,0,nullptr,0,nullptr,h->stream);
  gf::moe_down(down,h->plan,n,h->dim,h->ff,down_off,h->hq,nullptr,h->out,h->stream);
  return ck(cudaGetLastError(),err,cap)&&(h->zero_copy || ck(cudaMemcpyAsync(h->hout,h->out,bytes,cudaMemcpyDeviceToHost,h->stream),err,cap));
 };
 if(h->replay){
  glmh::Graph* found=nullptr;for(auto& g:h->graphs)if(g.gu==gu&&g.down==down&&g.n==n&&g.off==down_off&&g.limit==limit){found=&g;break;}
  if(!found){
   if(!ck(cudaStreamBeginCapture(h->stream,cudaStreamCaptureModeThreadLocal),err,cap))return 1;
   bool ok=enqueue();cudaGraph_t graph=nullptr;cudaError_t end=cudaStreamEndCapture(h->stream,&graph);
   if(!ok||!ck(end,err,cap)){if(graph)cudaGraphDestroy(graph);return 1;}
   cudaGraphExec_t exec=nullptr;if(!ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),err,cap)){cudaGraphDestroy(graph);return 1;}
   h->graphs.push_back({gu,down,n,down_off,limit,graph,exec});found=&h->graphs.back();
   if(h->graphs.size()==1)std::fprintf(stderr,"glm HIP helper: graph replay enabled (host inputs and routing updated each call)\n");
  }
  if(!ck(cudaGraphLaunch(found->exec,h->stream),err,cap))return 1;
 }else if(!enqueue())return 1;
 if(h->spin_wait){
  cudaError_t state;do{state=cudaStreamQuery(h->stream);}while(state==cudaErrorNotReady);
  if(!ck(state,err,cap))return 1;
 }else if(!ck(cudaStreamSynchronize(h->stream),err,cap))return 1;
 for(int i=0;i<h->dim;++i)if(!std::isfinite(h->hout[i]))return fail(err,cap,"GLM HIP: nonfinite result");
 std::memcpy(out,h->hout,bytes);return 0;
}
int glmh_prefill_supported(glmh* h, int gu, int down) {
#ifdef GLMH_PREFILL_MMQ
    // The quantized MMQ paths cover all their weight types on whole 256-value blocks.
    return h && h->pool && h->dim % 256 == 0 && h->ff % 256 == 0 && h->ff <= h->dim &&
           mmq::supported(gu) && mmq::supported(down);
#else
    return 0;
#endif
}

#ifdef GLMH_PREFILL_MMQ
static bool prefill_room(glmh* h, int rows, char* err, size_t cap) {
    if (h->batch && h->batch->capacity >= rows) return true;
    int n = 64;
    while (n < rows) n *= 2;
    auto next = std::make_unique<PrefillBatch>();
    const size_t io = size_t(n) * h->dim * sizeof(float);
    const size_t gu = size_t(n) * 2 * h->ff * sizeof(float);
    const size_t quantized = std::max(mmq::q8_bytes(n, h->dim), mmq::q8_bytes(n, h->ff));
    const size_t ids = size_t(n + mmq::IDS_PAD) * sizeof(int32_t);
    const size_t bounds = size_t(n + 1) * sizeof(int32_t);
    const auto align = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
    const size_t arena_bytes = align(io) + align(gu) + align(quantized) + align(ids) + bounds;
    if (!ck(cudaStreamCreateWithFlags(&next->stream, cudaStreamNonBlocking), err, cap) ||
        !ck(cudaMalloc(&next->arena, arena_bytes), err, cap) ||
        !ck(cudaHostAlloc(&next->pinned, io + bounds, cudaHostAllocDefault), err, cap)) return false;
    auto* p = static_cast<unsigned char*>(next->arena);
    next->io = reinterpret_cast<float*>(p);
    next->gate_up = reinterpret_cast<float*>(p += align(io));
    next->quantized = p += align(gu);
    next->ids = reinterpret_cast<int32_t*>(p += align(quantized));
    next->bounds = reinterpret_cast<int32_t*>(p += align(ids));
    next->host_bounds = reinterpret_cast<int32_t*>(static_cast<unsigned char*>(next->pinned) + io);
    next->context = std::make_unique<mmq::Context>();
    mmq::iota(next->ids, n + mmq::IDS_PAD, next->stream);
    next->capacity = n;
    h->batch = std::move(next);
    return true;
}
#endif

static int prefill_impl(glmh* h, int gu, int down, size_t down_off, float limit, int groups,
                        const int* keys, const int* bounds, int rows, const void* x, bool input_q8,
                        float* out, char* err, size_t cap) {
#ifdef GLMH_PREFILL_MMQ
    if (!glmh_prefill_supported(h, gu, down) || !keys || !bounds || !x || !out ||
        rows < 1 || rows > GLMH_PREFILL_MAX_ROWS || groups < 1 || groups > rows ||
        bounds[0] != 0 || bounds[groups] != rows || !(limit >= 0.0f))
        return fail(err, cap, "GLM HIP prefill: invalid geometry or batch");
    const size_t gu_bytes = mmq::matrix_bytes(gu, 2 * h->ff, h->dim);
    const size_t down_bytes = mmq::matrix_bytes(down, h->dim, h->ff);
    for (int g = 0; g < groups; ++g) {
        const int k = keys[g];
        if (bounds[g] >= bounds[g + 1] || k < 0 || size_t(k) >= h->slots.size())
            return fail(err, cap, "GLM HIP prefill: invalid group");
        const size_t available = h->slots[k].bytes;
        if (gu_bytes > down_off || down_off > available || down_bytes > available - down_off)
            return fail(err, cap, "GLM HIP prefill: invalid expert weight layout");
    }
    if (!ck(cudaSetDevice(h->device), err, cap)) return 1;
    try {
        std::lock_guard<std::mutex> lock(h->prefill_mutex);
        if (!prefill_room(h, rows, err, cap)) return 1;
        auto& b = *h->batch;
        // On a failed enqueue the GPU may still be using the scratch and mapped host buffers.
        struct Drain {
            cudaStream_t stream;
            ~Drain() { if (stream) cudaStreamSynchronize(stream); }
        } drain{b.stream};
        const size_t io = size_t(rows) * h->dim * sizeof(float);
        const size_t bounds_bytes = size_t(groups + 1) * sizeof(int32_t);
        const size_t input_bytes = input_q8 ? size_t(rows) * (h->dim / 128) * mmq::q8_block_bytes() : io;
        void* input_device = input_q8 ? b.quantized : b.io;
        std::memcpy(b.pinned, x, input_bytes);
        std::memcpy(b.host_bounds, bounds, bounds_bytes);
        if (!ck(cudaMemcpyAsync(input_device, b.pinned, input_bytes, cudaMemcpyHostToDevice, b.stream), err, cap) ||
            !ck(cudaMemcpyAsync(b.bounds, b.host_bounds, bounds_bytes, cudaMemcpyHostToDevice, b.stream),
                err, cap)) return 1;

        const int refused = mmq::launch_errors(), batch_errors = gb::launch_errors();
        auto multiply = [&](bool gate_up) {
            mmq::Product p;
            p.type = gate_up ? gu : down;
            p.w_rows = gate_up ? 2 * h->ff : h->dim;
            p.w_cols = gate_up ? h->dim : h->ff;
            p.ld_dst = p.w_rows;
            p.n = 1;
            p.xq = b.quantized;
            p.total_rows = rows;
            p.ids = b.ids;
            p.dst = gate_up ? b.gate_up : b.io;
            // The pool packs arbitrary expert offsets. One product per key accesses its native
            // weights directly; absolute bounds index the shared activation and output rows.
            p.expert_bytes = gate_up ? gu_bytes : down_bytes;
            for (int g = 0; g < groups; ++g) {
                p.w = h->pool + h->slots[keys[g]].offset + (gate_up ? 0 : down_off);
                p.bounds = b.bounds + g;
                p.max_rows = bounds[g + 1] - bounds[g];
                b.context->run(p, b.stream);
            }
        };
        if (input_q8) {
            // Omitted column padding and the MMQ overread guard follow all live blocks in block-major order.
            auto* padding = static_cast<unsigned char*>(b.quantized) + input_bytes;
            if (!ck(cudaMemsetAsync(padding, 0, mmq::q8_bytes(rows, h->dim) - input_bytes, b.stream), err, cap)) return 1;
        } else {
            mmq::quantize(b.io, nullptr, b.quantized, gu, h->dim, h->dim, rows, b.stream);
        }
        multiply(true);
        gb::swiglu_rows(b.gate_up, b.gate_up, rows, h->ff, limit, b.stream, 2 * h->ff);
        mmq::quantize(b.gate_up, nullptr, b.quantized, down, h->ff, 2 * h->ff, rows, b.stream);
        multiply(false);
        if (mmq::launch_errors() != refused || gb::launch_errors() != batch_errors)
            return fail(err, cap, "GLM HIP prefill: a grouped expert kernel failed");
        if (!ck(cudaGetLastError(), err, cap) ||
            !ck(cudaMemcpyAsync(b.pinned, b.io, io, cudaMemcpyDeviceToHost, b.stream), err, cap) ||
            !ck(cudaStreamSynchronize(b.stream), err, cap)) return 1;
        drain.stream = nullptr;
        const float* result = static_cast<const float*>(b.pinned);
        if (!std::all_of(result, result + size_t(rows) * h->dim, [](float v) { return std::isfinite(v); }))
            return fail(err, cap, "GLM HIP prefill: nonfinite result");
        std::memcpy(out, result, io);
        return 0;
    } catch (const std::exception& e) {
        return fail(err, cap, e.what());
    } catch (...) {
        return fail(err, cap, "GLM HIP prefill: unknown failure");
    }
#else
    return fail(err, cap, "GLM HIP prefill: MMQ unavailable in this build");
#endif
}

int glmh_prefill(glmh* h, int gu, int down, size_t down_off, float limit, int groups,
                 const int* keys, const int* bounds, int rows, const float* x, float* out,
                 char* err, size_t cap) {
    return prefill_impl(h, gu, down, down_off, limit, groups, keys, bounds, rows, x, false, out, err, cap);
}

int glmh_prefill_q8(glmh* h, int gu, int down, size_t down_off, float limit, int groups,
                    const int* keys, const int* bounds, int rows, const void* xq, float* out,
                    char* err, size_t cap) {
    return prefill_impl(h, gu, down, down_off, limit, groups, keys, bounds, rows, xq, true, out, err, cap);
}

int glmh_read_bytes(glmh* h,int key,size_t off,size_t bytes,void* out,char* err,size_t cap){
 if(!h||!out||!bytes||key<0||(size_t)key>=h->slots.size()||!h->slots[key].bytes||off>h->slots[key].bytes||bytes>h->slots[key].bytes-off)return fail(err,cap,"GLM HIP: invalid expert readback");
 if(!ck(cudaSetDevice(h->device),err,cap))return 1;
 // The caller may be CUDA-pinned: HIP owns its DMA endpoint, then copies on the host.
 if(!transfer_room(h,bytes,err,cap))return 1;
 if(!ck(cudaMemcpyAsync(h->transfer_pin,h->pool+h->slots[key].offset+off,bytes,cudaMemcpyDeviceToHost,h->stream),err,cap)||!ck(cudaStreamSynchronize(h->stream),err,cap))return 1;
 std::memcpy(out,h->transfer_pin,bytes);return 0;
}
int glmh_read_q8(glmh* h,int n,void* xq,void* hq,char* err,size_t cap){
 if(!h||n<1||n>8||!xq||!hq)return fail(err,cap,"GLM HIP: invalid diagnostic readback");
 if(!ck(cudaSetDevice(h->device),err,cap)||!ck(cudaStreamSynchronize(h->stream),err,cap)||
    !ck(cudaMemcpy(xq,h->xq,(size_t)h->dim/32*36,cudaMemcpyDeviceToHost),err,cap)||
    !ck(cudaMemcpy(hq,h->hq,(size_t)n*h->ff/32*36,cudaMemcpyDeviceToHost),err,cap))return 1;
 return 0;
}
void glmh_close(glmh* h){if(!h)return;cudaSetDevice(h->device);if(h->stream)cudaStreamSynchronize(h->stream);for(auto& g:h->graphs){cudaGraphExecDestroy(g.exec);cudaGraphDestroy(g.graph);}if(h->pool)cudaFree(h->pool);if(h->arena)cudaFree(h->arena);if(h->pin)cudaFreeHost(h->pin);if(h->transfer_pin)cudaFreeHost(h->transfer_pin);if(h->stream)cudaStreamDestroy(h->stream);delete h;}
