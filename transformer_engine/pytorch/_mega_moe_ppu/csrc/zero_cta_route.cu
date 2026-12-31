#include <cstring>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdlib>
#include <optional>
#include <type_traits>
using BF=at::BFloat16;
__global__ void recv_prefix(const int* count,int* rows,int* tiles,int experts){if(threadIdx.x==0){int a=0,b=0;rows[0]=tiles[0]=0;for(int e=0;e<experts;e++){a+=count[e];b+=(count[e]+255)/256;rows[e+1]=a;tiles[e+1]=b;}}}
__device__ int return_slot(int index,int per_peer,int peers){
 if(index<0||per_peer==0)return index;
 const int packet=index/per_peer;
 return ((packet%peers)*2+packet/peers)*per_peer+index%per_peer;
}
__device__ __forceinline__ uint4 sum_routed_column(
    const uint8_t* in,const int* pos,int topk,int stride,int column,int per_peer,int peers,int header){
 float sum[8]={0.f};
 for(int k=0;k<topk;k++){
  const int slot=return_slot(pos[k],per_peer,peers);
  if(slot>=0){
   const auto* row=reinterpret_cast<const BF*>(in+int64_t(slot)*stride+header);
   const uint4 value=*reinterpret_cast<const uint4*>(row+column);
   const auto* elements=reinterpret_cast<const BF*>(&value);
   #pragma unroll
   for(int j=0;j<8;j++)sum[j]+=float(elements[j]);
  }
 }
 uint4 result;
 auto* elements=reinterpret_cast<BF*>(&result);
 #pragma unroll
 for(int j=0;j<8;j++)elements[j]=BF(sum[j]);
 return result;
}

__global__ void sum_return(const uint8_t* in,const int* pos,BF* out,float* dp,int tokens,int topk,int hidden,int stride,int per_peer,int peers){
 int t=blockIdx.x;
 for(int s=threadIdx.x;dp && s<topk;s+=blockDim.x){int slot=return_slot(pos[t*topk+s],per_peer,peers);dp[t*topk+s]=slot<0?0.f:((const float*)(in+(int64_t)slot*stride))[1];}
 for(int c=threadIdx.x*8;c<hidden;c+=blockDim.x*8)
  *reinterpret_cast<uint4*>(out+int64_t(t)*hidden+c)=sum_routed_column(in,pos+t*topk,topk,stride,c,per_peer,peers,stride-hidden*2);
}

__global__ void sum_return_shared(const uint8_t* in,const int* pos,const BF* shared,
                                  BF* out,int topk,int hidden,int stride){
 const int token=blockIdx.x;
 for(int column=threadIdx.x*8;column<hidden;column+=blockDim.x*8){
  const auto offset=int64_t(token)*hidden+column;
  uint4 routed=sum_routed_column(in,pos+token*topk,topk,stride,column,0,0,stride-hidden*2);
  const uint4 extra=*reinterpret_cast<const uint4*>(shared+offset);
  auto* elements=reinterpret_cast<BF*>(&routed);
  const auto* shared_elements=reinterpret_cast<const BF*>(&extra);
  // Match the two-operation BF16 rounding: routed sum, then shared add.
  #pragma unroll
  for(int j=0;j<8;j++)elements[j]=BF(float(elements[j])+float(shared_elements[j]));
  *reinterpret_cast<uint4*>(out+offset)=routed;
 }
}
// Specialize the Qwen combine for 2048 hidden channels and ordered top-8.
template <bool Shared, int Threads>
__global__ __launch_bounds__(Threads, 4) void sum_return_top8(
    const uint8_t* in, const int* positions, const BF* shared, BF* out, float* dp) {
 const int token = blockIdx.x, lane = threadIdx.x % 32;
 constexpr int stride = 4112;
 const int slot = lane < 8 ? positions[token * 8 + lane] : -1;
 if constexpr (!Shared) {
  if (dp && threadIdx.x < 8)
   dp[token * 8 + lane] = slot < 0 ? 0.f : reinterpret_cast<const float*>(in + int64_t(slot) * stride)[1];
 }
 #pragma unroll
 for (int column = threadIdx.x * 8; column < 2048; column += Threads * 8) {
  float totals[8] = {};
  #pragma unroll
  for (int route = 0; route < 8; ++route) {
   const int source = __shfl_sync(0xffffffffu, slot, route);
   if (source >= 0) {
    const auto* row = in + int64_t(source) * stride + 16 + column * sizeof(BF);
    const uint4 packed = *reinterpret_cast<const uint4*>(row);
    const auto* values = reinterpret_cast<const BF*>(&packed);
    #pragma unroll
    for (int j = 0; j < 8; ++j) totals[j] += float(values[j]);
   }
  }
  const int64_t offset = int64_t(token) * 2048 + column;
  uint4 result;
  auto* values = reinterpret_cast<BF*>(&result);
  if constexpr (Shared) {
   const uint4 extra = *reinterpret_cast<const uint4*>(shared + offset);
   const auto* shared_values = reinterpret_cast<const BF*>(&extra);
   #pragma unroll
   for (int j = 0; j < 8; ++j) values[j] = BF(float(BF(totals[j])) + float(shared_values[j]));
  } else {
   #pragma unroll
   for (int j = 0; j < 8; ++j) values[j] = BF(totals[j]);
  }
  *reinterpret_cast<uint4*>(out + offset) = result;
 }
}

template <bool Shared>
bool launch_combine_top8(const torch::Tensor& input, const torch::Tensor& positions,
    const BF* shared, BF* out, float* dp, int hidden, int per_peer) {
 const char* requested = std::getenv("MEGA_MOE_COMBINE_THREADS");
 if (!requested || hidden != 2048 || input.size(1) != 4112 || positions.size(1) != 8 || per_peer != 0) return false;
 const uint8_t* in = input.data_ptr<uint8_t>();
 const int* pos = positions.data_ptr<int>();
 const auto stream = at::cuda::getCurrentCUDAStream();
 const int tokens = positions.size(0);
 if (std::strcmp(requested, "64") == 0)
  sum_return_top8<Shared, 64><<<tokens, 64, 0, stream>>>(in, pos, shared, out, dp);
 else if (std::strcmp(requested, "128") == 0)
  sum_return_top8<Shared, 128><<<tokens, 128, 0, stream>>>(in, pos, shared, out, dp);
 else if (std::strcmp(requested, "256") == 0)
  sum_return_top8<Shared, 256><<<tokens, 256, 0, stream>>>(in, pos, shared, out, dp);
 else TORCH_CHECK(false, "Expected MEGA_MOE_COMBINE_THREADS=64, 128 or 256");
 return true;
}

__global__ void return_pack_warp(const BF* x,const float* p,const int* mapping,uint8_t* out,int hidden,int stride,int capacity_rows,bool registered_output){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=capacity_rows)return;int s=mapping[r];uint8_t* row=out+(int64_t)r*stride;
 if(lane==0){((int*)row)[0]=s>=0?0:-1;((float*)row)[1]=s>=0?p[s]:0.f;}
 if(registered_output&&s<0)return;
 for(int c=lane*8;c<hidden;c+=256){uint4 v={0,0,0,0};if(s>=0)v=*reinterpret_cast<const uint4*>(x+(int64_t)s*hidden+c);*reinterpret_cast<uint4*>(row+16+c*2)=v;}
}
__global__ void mapped_gather_warp(const BF* x,const int* map,BF* out,int hidden,int topk,int capacity_rows){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=capacity_rows)return;int s=map[r];if(s<0)return;
 for(int c=lane*8;c<hidden;c+=256)*reinterpret_cast<uint4*>(out+(int64_t)s*hidden+c)=*reinterpret_cast<const uint4*>(x+(int64_t)(r/topk)*hidden+c);
}
__global__ void recv_gradient_warp(const BF* input,const int* map,BF* out,int hidden,int capacity_rows){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=capacity_rows)return;int s=map[r];if(s<0)return;
 for(int c=lane*8;c<hidden;c+=256)*reinterpret_cast<uint4*>(out+(int64_t)s*hidden+c)=*reinterpret_cast<const uint4*>(input+(int64_t)r*hidden+c);
}
void tensor(torch::Tensor x,torch::ScalarType dtype){TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==dtype,"Invalid CUDA contiguous tensor dtype");}
torch::Tensor backward_pack(torch::Tensor x,torch::Tensor p,torch::Tensor map,
                                   std::optional<torch::Tensor> output){
 tensor(x,torch::kBFloat16);
 tensor(p,torch::kFloat32);
 tensor(map,torch::kInt32);
 TORCH_CHECK(x.dim()==2 && x.size(1)%8==0 && p.numel()==x.size(0) &&
     map.numel()==x.size(0) && p.device()==x.device() && map.device()==x.device(),"Invalid return tensors");
 c10::cuda::CUDAGuard guard(x.device());
 const auto stride=x.size(1)*2+16;
 auto out=output ? *output : torch::empty({map.numel(),stride},x.options().dtype(torch::kUInt8));
 tensor(out,torch::kUInt8);
 TORCH_CHECK(out.dim()==2 && out.size(0)==map.numel() && out.size(1)==stride &&
     out.device()==x.device(),"Invalid registered return buffer");
 if(map.numel())
     return_pack_warp<<<(map.numel()+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
         x.data_ptr<BF>(),p.data_ptr<float>(),map.data_ptr<int>(),out.data_ptr<uint8_t>(),
         x.size(1),stride,map.numel(),output.has_value());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return out;
}
__global__ void gather_probability_gradients(
    const uint8_t* wire, const int* positions, float* output, int routes, int row_stride) {
 const int route = blockIdx.x * blockDim.x + threadIdx.x;
 if (route >= routes) return;
 const int slot = positions[route];
 output[route] = slot < 0 ? 0.f :
     reinterpret_cast<const float*>(wire + int64_t(slot) * row_stride)[row_stride == 4 ? 0 : 1];
}

torch::Tensor probability_gradients(torch::Tensor input, torch::Tensor pos) {
 tensor(input, torch::kUInt8);
 tensor(pos, torch::kInt32);
 TORCH_CHECK(pos.dim() == 2 && input.dim() == 2 && (input.size(1) == 4 || (input.size(1) >= 16 && input.size(1) % 16 == 0)) &&
             input.device() == pos.device(), "Invalid probability-gradient inputs");
 c10::cuda::CUDAGuard guard(input.device());
 auto out = torch::empty(pos.sizes(), input.options().dtype(torch::kFloat32));
 constexpr int threads = 256;
 const int routes = pos.numel();
 if (routes)
  gather_probability_gradients<<<(routes + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<uint8_t>(), pos.data_ptr<int>(), out.data_ptr<float>(), routes, input.size(1));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return out;
}

std::vector<torch::Tensor> sum(torch::Tensor input, torch::Tensor pos, int64_t hidden,
    int64_t per_peer, int64_t peers, bool with_probability) {
 tensor(input, torch::kUInt8);
 tensor(pos, torch::kInt32);
 TORCH_CHECK(pos.dim() == 2 && input.dim() == 2 && hidden % 8 == 0 &&
             (input.size(1) == hidden * 2 + 16 || (!with_probability && input.size(1) == hidden * 2)) &&
             pos.device() == input.device() &&
             (per_peer == 0 || (per_peer > 0 && peers > 0 && 2 * per_peer * peers == input.size(0))),
             "Invalid sum tensors");
 c10::cuda::CUDAGuard guard(input.device());
 auto out = torch::empty({pos.size(0), hidden}, input.options().dtype(torch::kBFloat16));
 auto dp = with_probability ? torch::empty(pos.sizes(), input.options().dtype(torch::kFloat32)) : torch::Tensor();
 float* probability = with_probability ? dp.data_ptr<float>() : nullptr;
 if (pos.size(0) && !launch_combine_top8<false>(
       input, pos, nullptr, out.data_ptr<BF>(), probability, hidden, per_peer)) {
  sum_return<<<pos.size(0), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<uint8_t>(), pos.data_ptr<int>(), out.data_ptr<BF>(), probability,
      pos.size(0), pos.size(1), hidden, input.size(1), per_peer, peers);
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return {out, dp};
}
torch::Tensor sum_with_shared(torch::Tensor input,torch::Tensor pos,torch::Tensor shared){
 tensor(input,torch::kUInt8);tensor(pos,torch::kInt32);tensor(shared,torch::kBFloat16);
 TORCH_CHECK(pos.dim()==2 && input.dim()==2 && shared.dim()==2 &&
   shared.size(0)==pos.size(0) && shared.size(1)>0 && shared.size(1)%8==0 &&
   (input.size(1)==shared.size(1)*2+16 || input.size(1)==shared.size(1)*2) && pos.device()==input.device() &&
   shared.device()==input.device(),"Invalid shared combine tensors");
 c10::cuda::CUDAGuard guard(input.device());
 auto out=torch::empty_like(shared);
 if(pos.size(0) && !launch_combine_top8<true>(
     input,pos,shared.data_ptr<BF>(),out.data_ptr<BF>(),nullptr,shared.size(1),0))sum_return_shared<<<pos.size(0),128,0,at::cuda::getCurrentCUDAStream()>>>(
   input.data_ptr<uint8_t>(),pos.data_ptr<int>(),shared.data_ptr<BF>(),out.data_ptr<BF>(),
   pos.size(1),shared.size(1),input.size(1));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return out;
}
template <typename Router>
__global__ void sum_return_input_gradients(const uint8_t* wire, const int* pos, const BF* shared,
    const Router* router, BF* out, int topk, int hidden, int stride) {
 const int token = blockIdx.x;
 for (int column = threadIdx.x * 8; column < hidden; column += blockDim.x * 8) {
  const int64_t offset = int64_t(token) * hidden + column;
  uint4 routed = sum_routed_column(wire, pos + token * topk, topk, stride, column, 0, 0, stride-hidden*2);
  const uint4 extra = *reinterpret_cast<const uint4*>(shared + offset);
  auto* values = reinterpret_cast<BF*>(&routed);
  const auto* shared_values = reinterpret_cast<const BF*>(&extra);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
   const BF partial = BF(float(shared_values[i]) + float(values[i]));
   values[i] = BF(float(partial) + float(BF(float(router[offset + i]))));
  }
  *reinterpret_cast<uint4*>(out + offset) = routed;
 }
}

template <int Threads, int Header, bool PairIO = false, bool DirectSelf = false, typename Router>
__global__ __launch_bounds__(Threads, 4) void sum_return_input_top8(
    const uint8_t* wire, const int* positions, const BF* shared, const Router* router, BF* output,
    const uint8_t* self_wire = nullptr, int self_start = 0, int peer_rows = 0, int chunk_rows = 0) {
 const int token = blockIdx.x, lane = threadIdx.x % 32;
 const int slot = lane < 8 ? positions[token * 8 + lane] : -1;
 #pragma unroll
 for (int column = threadIdx.x * 8; column < 2048; column += Threads * 8) {
  float totals[8] = {};
  #pragma unroll
  for (int route = 0; route < 8; ++route) {
   const int source = __shfl_sync(0xffffffffu, slot, route);
   if (source >= 0) {
    const uint8_t* packets = wire;
    if constexpr (DirectSelf) {
     const unsigned relative = source - self_start;
     if (relative < unsigned(peer_rows) || relative - unsigned(chunk_rows) < unsigned(peer_rows))
      packets = self_wire;
    }
    const auto* row = packets + int64_t(source) * (4096 + Header) + Header + column * sizeof(BF);
    if constexpr (PairIO) {
     // PR128 loads each packed BF16 vector through L2 and expands BF16 pairs.
     const float4 packed = __ldcg(reinterpret_cast<const float4*>(row));
     const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
     #pragma unroll
     for (int i = 0; i < 4; ++i) {
      const float2 value = __bfloat1622float2(pairs[i]);
      totals[2 * i] += value.x;
      totals[2 * i + 1] += value.y;
     }
    } else {
     const uint4 packed = *reinterpret_cast<const uint4*>(row);
     const auto* values = reinterpret_cast<const BF*>(&packed);
     #pragma unroll
     for (int i = 0; i < 8; ++i) totals[i] += float(values[i]);
    }
   }
  }
  const int64_t offset = int64_t(token) * 2048 + column;
  const uint4 shared_pack = *reinterpret_cast<const uint4*>(shared + offset);
  const auto* shared_values = reinterpret_cast<const BF*>(&shared_pack);
  uint4 result;
  auto* values = reinterpret_cast<BF*>(&result);
  if constexpr (std::is_same<Router, float>::value) {
   const auto* router_vectors = reinterpret_cast<const float4*>(router + offset);
   const float4 lo = router_vectors[0], hi = router_vectors[1];
   const float router_values[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
   #pragma unroll
   for (int i = 0; i < 8; ++i) {
    const BF partial = BF(float(shared_values[i]) + float(BF(totals[i])));
    values[i] = BF(float(partial) + float(BF(router_values[i])));
   }
  } else if constexpr (PairIO) {
   const uint4 router_pack = *reinterpret_cast<const uint4*>(router + offset);
   const auto* shared_values = reinterpret_cast<const __nv_bfloat162*>(&shared_pack);
   const auto* router_values = reinterpret_cast<const __nv_bfloat162*>(&router_pack);
   auto* pairs = reinterpret_cast<__nv_bfloat162*>(&result);
   #pragma unroll
   for (int i = 0; i < 4; ++i) {
    const float2 routed = __bfloat1622float2(__floats2bfloat162_rn(totals[2 * i], totals[2 * i + 1]));
    const float2 extra = __bfloat1622float2(shared_values[i]);
    const float2 partial = __bfloat1622float2(__floats2bfloat162_rn(extra.x + routed.x, extra.y + routed.y));
    const float2 router_pair = __bfloat1622float2(router_values[i]);
    pairs[i] = __floats2bfloat162_rn(partial.x + router_pair.x, partial.y + router_pair.y);
   }
  } else {
   const uint4 router_pack = *reinterpret_cast<const uint4*>(router + offset);
   const auto* router_values = reinterpret_cast<const BF*>(&router_pack);
   #pragma unroll
   for (int i = 0; i < 8; ++i) {
    const BF partial = BF(float(shared_values[i]) + float(BF(totals[i])));
    values[i] = BF(float(partial) + float(router_values[i]));
   }
  }
  *reinterpret_cast<uint4*>(output + offset) = result;
 }
}

torch::Tensor sum_with_input_gradients(torch::Tensor wire, torch::Tensor pos,
    torch::Tensor shared, torch::Tensor router, std::optional<torch::Tensor> self_wire, int rank, int peers) {
 tensor(wire, torch::kUInt8);
 tensor(pos, torch::kInt32);
 tensor(shared, torch::kBFloat16);
 const bool fp32 = router.scalar_type() == torch::kFloat32;
 tensor(router, fp32 ? torch::kFloat32 : torch::kBFloat16);
 TORCH_CHECK(pos.dim() == 2 && shared.dim() == 2 && shared.size(0) == pos.size(0) &&
             shared.size(1) > 0 && shared.size(1) % 8 == 0 &&
             router.sizes() == shared.sizes() && wire.dim() == 2 &&
             (wire.size(1) == shared.size(1) * 2 + 16 || wire.size(1) == shared.size(1) * 2) &&
             shared.device() == wire.device() && router.device() == wire.device() &&
             pos.device() == wire.device(), "Invalid fused return and input gradients");
 if (self_wire) {
  tensor(*self_wire, torch::kUInt8);
  TORCH_CHECK(self_wire->device() == wire.device() && self_wire->sizes() == wire.sizes() &&
              wire.size(1) == 4096 && pos.size(1) == 8 && peers > 1 && rank >= 0 &&
              rank < peers && wire.size(0) % (2 * peers) == 0,
              "Invalid local dX return alias");
 }

 c10::cuda::CUDAGuard guard(wire.device());
 auto result = torch::empty_like(shared);
 const auto launch = [&](const auto* router_values) {
  sum_return_input_gradients<<<pos.size(0), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      wire.data_ptr<uint8_t>(), pos.data_ptr<int>(), shared.data_ptr<BF>(),
      router_values, result.data_ptr<BF>(), pos.size(1), shared.size(1), wire.size(1));
 };
 if (pos.size(0)) {
  const char* requested = std::getenv("MEGA_MOE_FUSED_INPUT_THREADS");
  const void* router_address = fp32 ? static_cast<const void*>(router.data_ptr<float>())
                                  : static_cast<const void*>(router.data_ptr<BF>());
  const bool vectorized = requested && pos.size(1) == 8 && shared.size(1) == 2048 &&
      reinterpret_cast<uintptr_t>(router_address) % 16 == 0;
  TORCH_CHECK(!self_wire || vectorized, "Local dX alias requires vectorized return combine");
  if (vectorized) {
   const auto stream = at::cuda::getCurrentCUDAStream();
   const auto* packet = wire.data_ptr<uint8_t>();
   const auto* positions = pos.data_ptr<int>();
   const auto* shared_values = shared.data_ptr<BF>();
   auto* output = result.data_ptr<BF>();
   const auto launch_vector = [&](const auto* router_values, auto packet_header) {
    constexpr int header = decltype(packet_header)::value;
    if (std::strcmp(requested, "64") == 0)
     sum_return_input_top8<64, header><<<pos.size(0), 64, 0, stream>>>(packet, positions, shared_values, router_values, output);
    else if (std::strcmp(requested, "128") == 0)
     sum_return_input_top8<128, header><<<pos.size(0), 128, 0, stream>>>(packet, positions, shared_values, router_values, output);
    else if (std::strcmp(requested, "256") == 0)
     sum_return_input_top8<256, header><<<pos.size(0), 256, 0, stream>>>(packet, positions, shared_values, router_values, output);
    else TORCH_CHECK(false, "Expected MEGA_MOE_FUSED_INPUT_THREADS=64, 128 or 256");
   };
   const auto dispatch = [&](const auto* router_values) {
    if (wire.size(1) == 4096) launch_vector(router_values, std::integral_constant<int, 0>{});
    else launch_vector(router_values, std::integral_constant<int, 16>{});
   };
   const char* pr128_io = std::getenv("MEGA_MOE_DENSE_DX_PR128_IO");
   if (self_wire) {
    const int chunk_rows = wire.size(0) / 2, peer_rows = chunk_rows / peers;
    const auto* local = self_wire->data_ptr<uint8_t>();
    const auto launch_local = [&](const auto* router_values, auto paired) {
     constexpr bool pair_io = decltype(paired)::value;
     sum_return_input_top8<128, 0, pair_io, true><<<pos.size(0), 128, 0, stream>>>(
         packet, positions, shared_values, router_values, output, local, rank * peer_rows, peer_rows, chunk_rows);
    };
    if (fp32) launch_local(router.data_ptr<float>(), std::false_type{});
    else if (pr128_io && std::strcmp(pr128_io, "1") == 0) launch_local(router.data_ptr<BF>(), std::true_type{});
    else launch_local(router.data_ptr<BF>(), std::false_type{});
   } else if (!fp32 && wire.size(1) == 4096 && std::strcmp(requested, "128") == 0 &&
              pr128_io && std::strcmp(pr128_io, "1") == 0) {
    sum_return_input_top8<128, 0, true><<<pos.size(0), 128, 0, stream>>>(
        packet, positions, shared_values, router.data_ptr<BF>(), output);
   } else if (fp32) dispatch(router.data_ptr<float>());
   else dispatch(router.data_ptr<BF>());
  } else if (fp32) {
   launch(router.data_ptr<float>());
  } else {
   launch(router.data_ptr<BF>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
 }
 return result;
}

torch::Tensor gather(torch::Tensor dy,torch::Tensor pos,int64_t capacity){
 tensor(dy,torch::kBFloat16);tensor(pos,torch::kInt32);TORCH_CHECK(dy.dim()==2 && pos.dim()==2 && pos.size(0)==dy.size(0) && pos.device()==dy.device() && dy.size(1)%8==0 && capacity>0,"Invalid gather");c10::cuda::CUDAGuard guard(dy.device());auto out=torch::empty({capacity,dy.size(1)},dy.options());if(pos.numel())mapped_gather_warp<<<(pos.numel()+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(dy.data_ptr<BF>(),pos.data_ptr<int>(),out.data_ptr<BF>(),dy.size(1),pos.size(1),pos.numel());C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
torch::Tensor compact(torch::Tensor dy,torch::Tensor map){
 tensor(dy,torch::kBFloat16);tensor(map,torch::kInt32);TORCH_CHECK(dy.dim()==2 && map.dim()==1 && map.numel()==dy.size(0) && map.device()==dy.device() && dy.size(1)%8==0,"Invalid gradient compact");c10::cuda::CUDAGuard guard(dy.device());auto out=torch::empty_like(dy);recv_gradient_warp<<<(map.numel()+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(dy.data_ptr<BF>(),map.data_ptr<int>(),out.data_ptr<BF>(),dy.size(1),map.numel());C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
#include "compact_token_dispatch.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.def("pack_compact", &pack_compact, py::arg("x"), py::arg("ids"), py::arg("p"),
          py::arg("experts"), py::arg("peers"), py::arg("routes_per_peer"), py::arg("tokens_per_peer"),
          py::arg("output"), py::arg("save_dy_offsets"), py::arg("chunks"), py::arg("coalesced_dy"),
          py::arg("live_only"), py::arg("plan_only"), py::arg("fused_host"), py::arg("contiguous"),
          py::arg("block_plan"), py::arg("host_counts") = std::nullopt, py::arg("count_stream") = 0,
          py::arg("plan_ready") = 0, py::arg("count_ready") = 0, py::arg("fp8_lanes") = 0);
    m.def("pack_live_tokens", &pack_live_tokens, py::arg("x"), py::arg("offsets"), py::arg("counts"),
          py::arg("wire"), py::arg("tokens_per_peer"), py::arg("staged_routes") = std::nullopt,
          py::arg("fp8_lanes") = 0);
    m.def("unpack_compact", &unpack_compact);
    m.def("pack_compact_dy", &pack_compact_dy, py::arg("dy"), py::arg("offsets"), py::arg("wire"),
          py::arg("activation") = std::nullopt, py::arg("converted") = std::nullopt, py::arg("chunk") = -1);
    m.def("unpack_compact_dy", &unpack_compact_dy);
    m.def("unpack_compact_dy_fp8", &unpack_compact_dy_impl);
    m.def("backward_pack", &backward_pack, py::arg("x"), py::arg("p"), py::arg("map"),
          py::arg("output") = std::nullopt);
    m.def("sum_with_shared", &sum_with_shared);
    m.def("sum", &sum, py::arg("input"), py::arg("pos"), py::arg("hidden"), py::arg("per_peer") = 0,
          py::arg("peers") = 0, py::arg("with_probability") = true);
    m.def("probability_gradients", &probability_gradients);
    m.def("sum_with_input_gradients", &sum_with_input_gradients, py::arg("wire"), py::arg("positions"),
          py::arg("shared"), py::arg("router"), py::arg("self_wire") = std::nullopt,
          py::arg("rank") = 0, py::arg("peers") = 0);
    m.def("gather", &gather);
    m.def("compact", &compact);
}
