#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "model.hpp"
// GGML's MIT-licensed constant IQ codebooks only. No GGML runtime or engine.
#define GGML_COMMON_IMPL_CPP
#include "../strata/engine/third_party/strata-ggml/ggml/src/ggml-common.h"
namespace hyper {
inline void cu(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>T* gpu(size_t count){
 T* p;cu(cudaMalloc(&p,count*sizeof(T)));return p;
}
template<class T>T* upload(const T* p,size_t n){
 T* dst=gpu<T>(n);cu(cudaMemcpy(dst,p,sizeof(T)*n,cudaMemcpyHostToDevice));return dst;
}
#define DEVICE __device__ __forceinline__
DEVICE float warp(float v){
 #pragma unroll
 for(int i=16;i;i>>=1)v+=__shfl_xor_sync(0xffffffff,v,i);
 return v;
}
DEVICE float sum(float x){
 __shared__ float scratch[32];
 int i=threadIdx.x,lane=i&31;
 x=warp(x);
 if(!lane)scratch[i>>5]=x;
 __syncthreads();
 float v=warp(lane<blockDim.x/32?scratch[lane]:0.f);
 __syncthreads();
 return v;
}
DEVICE float sigmoid(float v){return 1.f/(1.f+__expf(-v));}
DEVICE float silu(float v){return v*sigmoid(v);}
DEVICE unsigned word(const u8* p){return p[0]|(p[1]<<8);}
DEVICE unsigned dword(const u8* p){return word(p)|(word(p+2)<<16);}
DEVICE float fp(const u8* p){return __half2float(__ushort_as_half(word(p)));}
DEVICE int nib(int x,int i){return (x>>(4*(i&1)))&15;}
__device__ __constant__ int8_t nl[16];
__global__ void unpack(const u8* p,half* dst,int n,int type){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 float x=0;
 if(type==0)x=((const float*)p)[i];
 else if(type==30)x=__uint_as_float(unsigned(((const unsigned short*)p)[i])<<16);
 else if(type==8){
  p+=34*(i/32);x=fp(p)*((const signed char*)p)[2+(i&31)];
 }else{
  int j=i&255,g=j/32,k=j%32;
  if(type==12||type==13){
   p+=(i>>8)*(type==12?144:176);
   const u8* s=p+4;
   int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
   int bias=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
   int q=nib(p[16+(type==13?32:0)+(g/2)*32+k],g);
   if(type==13)q|=((p[16+k]>>g)&1)<<4;
   x=fp(p)*scale*q-fp(p+2)*bias;
  }else if(type==14){
   p+=(i>>8)*210;
   int h=j>>7,v=g&3;
   int lo=nib(p[h*64+(v&1)*32+k],v>>1);
   int hi=(p[128+h*32+k]>>(2*v))&3;
   x=fp(p+208)*int(((const signed char*)p)[192+(j>>4)])*(lo+16*hi-32);
  }else if(type==23){
   p+=(i>>8)*136;
   int sc=nib(p[4+g/2],g)+16*((word(p+2)>>(2*g))&3)-32;
   x=fp(p)*sc*nl[nib(p[8+16*g+(k&15)],k>>4)];
  }
 }
 dst[i]=__float2half(x);
}
inline half* expand(const Tensor& t){
 const u64 count=t.x*t.y;
 check(t.z==1&&count<INT_MAX,"dense size");
 int size=0;
 switch(t.type){
 case 0:size=1024;break;case 30:size=512;break;case 8:size=272;break;
 case 12:size=144;break;case 13:size=176;break;case 14:size=210;break;case 23:size=136;break;
 default:throw std::runtime_error("dense type "+std::to_string(t.type));
 }
 check(count*size/256<=t.span,"dense bounds");
 auto raw=upload(t.data,count*size/256);
 auto result=gpu<half>(count);
 unpack<<<(count+255)/256,256>>>(raw,result,int(count),t.type);
 cu(cudaFree(raw));return result;
}
// One lane expands a codebook entry for eight weights. The signed dot products
// stay in integer registers until the local scale is applied.
struct Tables{
 const u64 *a,*b,*c,*one;
 const u32 *d,*e;
};
inline Tables codebooks(){
 cu(cudaMemcpyToSymbol(nl,kvalues_iq4nl,16));
 return {upload(iq2xxs_grid,256),upload(iq2xs_grid,512),upload(iq2s_grid,1024),
         upload(iq1s_grid,2048),upload(iq3xxs_grid,256),upload(iq3s_grid,512)};
}
DEVICE int dot4(int a,int b,int acc){
 asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(acc):"r"(a),"r"(b),"r"(acc));
 return acc;
}
DEVICE int signs(int q,int mask){
 unsigned m=__byte_perm(0,0xffffffffu,((mask&1)*4)|((mask&2)*32)|((mask&4)*256)|((mask&8)*2048));
 return __vsub4(q^m,m);
}
DEVICE int parity(int code){return code|((__popc(code)&1)<<7);}
struct Vector8{int lo,hi;float scale;};
DEVICE Vector8 decode(const u8* p,int type,int i,const Tables& table){
 const int g=i/4,l=i&3;
 u64 grid; int sign;float scale;
 if(type==29){
  int flags=p[32+i/2]>>(4*(i&1));
  grid=table.one[p[i]+((flags&7)<<8)];
  unsigned d=0;
  #pragma unroll
  for(int k=0;k<4;k++)d|=unsigned(p[49+2*k]>>4)<<(4*k);
  int s=(word(p+48+2*(g/2))>>(6*(g&1)+3*(l>>1)))&7;
  int delta=flags&8?0xffffffffu:0x01010101;
  return {int(__vadd4((u32(grid)&0x1f1f1f1f)*8,delta)),int(__vadd4((u32(grid>>32)&0x1f1f1f1f)*8,delta)),__half2float(__ushort_as_half(d))*(2*s+1)*.125f};
 }
 scale=fp(p);p+=2;
 if(type==16||type==18){
  unsigned aux=dword(p+(type==16?8*g+4:64+4*g));
  sign=parity((aux>>(7*l))&127);
  scale*=((aux>>28)+.5f)*(type==16?.25f:.5f);
  if(type==16)grid=table.a[p[8*g+l]];
  else grid=u64(table.d[p[2*i]])|(u64(table.d[p[2*i+1]])<<32);
 }else if(type==17){
  int q=word(p+2*i);
  grid=table.b[q&511];sign=parity(q>>9);
  scale*=(.5f+nib(p[64+g],l/2))*.25f;
 }else if(type==22){
  int q=p[i]|(((p[64+g]>>(2*l))&3)<<8);
  grid=table.c[q];sign=p[32+i];
  scale*=(.5f+nib(p[72+g],l/2))*.25f;
 }else{
  int bits=p[64+g]>>(2*l);
  grid=u64(table.e[p[2*i]+((bits&1)<<8)])|(u64(table.e[p[2*i+1]+((bits&2)<<7)])<<32);
  sign=p[72+i];scale*=1+2*nib(p[104+g/2],g);
 }
 return {signs(int(grid),sign),signs(int(grid>>32),sign>>4),scale};
}
inline int stride(int type){
 switch(type){case 16:return 66;case 17:return 74;case 18:return 98;
 case 21:return 110;case 22:return 82;case 29:return 56;default:throw std::runtime_error("expert format");}
}
}
