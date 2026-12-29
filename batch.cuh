#pragma once
#include "kernels.cuh"
namespace hyper {
__global__ void batchConv(const float* raw,const float* weight,float* dst,const float* past){
 const int t=blockIdx.y,i=blockIdx.x*128+threadIdx.x;
 float x=0;
 #pragma unroll
 for(int k=0;k<4;k++)x=fmaf(t+k>=3?raw[(t+k-3)*8192+i]:past[3*i+t+k],weight[4*i+k],x);
 x=silu(x);
 if(blockIdx.x<32)x*=rsqrtf(sum(x*x)+1e-6f);
 dst[t*8192+i]=x;
}
// Each lane retains four rows of a recurrent column across the entire prompt.
// This avoids round trips to VRAM for all intermediate delta-rule states.
__global__ void scan(const float* x,const float* alpha,const float* beta,const float* bias,
 const float* a,float* dst,int tokens,float* memory){
 int h=blockIdx.y,j=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
 float state[4]={};
 for(int r=0;r<4;r++)state[r]=memory[16384*h+(32*r+lane)*128+j];
 for(int t=0;t<tokens;t++){
  auto q=x+t*8192+128*(h%16);
  float u=alpha[32*t+h]+bias[h];
  float decay=__expf(a[h]*(u>20?u:log1pf(__expf(u))));
  float pred=0,kk[4];
  #pragma unroll
  for(int r=0;r<4;r++){kk[r]=q[2048+32*r+lane];pred=fmaf(kk[r],state[r],pred);}
  float step=(x[8192*t+4096+128*h+j]-decay*warp(pred))*sigmoid(beta[32*t+h]);
  float y=0;
  #pragma unroll
  for(int r=0;r<4;r++){
   state[r]=state[r]*decay+kk[r]*step;
   y=fmaf(q[32*r+lane],state[r],y);
  }
  y=warp(y);
  if(!lane)dst[t*4096+128*h+j]=y*.08838834765f;
 }
 for(int r=0;r<4;r++)memory[16384*h+(32*r+lane)*128+j]=state[r];
}
// Writing works on a window of a known token and drafts. The recurrent state
// cannot go back, so it always stays one window behind: each window first
// applies the inputs of the last one that turned out right.
struct __align__(16) Pending{float raw[W*8192],x[W*8192],alpha[W*32],beta[W*32];};
__global__ void windowConv(float* past,const float* weight,const float* raw,float* dst,Pending* old,int n,const Step* step){
 const int i=blockIdx.x*128+threadIdx.x,keep=step->keep;float h[3+W];past+=3*i;
 for(int k=0;k<3;k++)h[k]=keep+k>=3?old->raw[8192*(keep+k-3)+i]:past[keep+k];
 if(keep)for(int k=0;k<3;k++)past[k]=h[k];
 for(int t=0;t<n;t++)old->raw[8192*t+i]=h[3+t]=raw[8192*t+i];
 for(int t=0;t<n;t++){
  float x=0;
  #pragma unroll
  for(int k=0;k<4;k++)x=fmaf(h[t+k],weight[4*i+k],x);
  x=silu(x);if(blockIdx.x<32)x*=rsqrtf(sum(x*x)+1e-6f);
  dst[t*8192+i]=x;
 }
}
__global__ void windowScan(const Pending* old,const float* x,const float* alpha,const float* beta,const float* bias,
 const float* a,float* dst,int n,float* memory,const Step* step){
 const int h=blockIdx.y,j=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31,keep=step->keep;float state[4];
 #pragma unroll
 for(int r=0;r<4;r++)state[r]=memory[16384*h+(32*r+lane)*128+j];
 auto feed=[&](const float* x,float alpha,float beta,bool answer){
  auto q=x+128*(h%16);float u=alpha+bias[h],decay=__expf(a[h]*(u>20?u:log1pf(__expf(u)))),pred=0,kk[4];
  #pragma unroll
  for(int r=0;r<4;r++){kk[r]=q[2048+32*r+lane];pred=fmaf(kk[r],state[r],pred);}
  float step=(x[4096+128*h+j]-decay*warp(pred))*sigmoid(beta),y=0;
  #pragma unroll
  for(int r=0;r<4;r++){state[r]=state[r]*decay+kk[r]*step;if(answer)y=fmaf(q[32*r+lane],state[r],y);}
  return answer?warp(y):0;
 };
 for(int t=0;t<keep;t++)feed(old->x+t*8192,old->alpha[32*t+h],old->beta[32*t+h],false);
 if(keep)
  #pragma unroll
  for(int r=0;r<4;r++)memory[16384*h+(32*r+lane)*128+j]=state[r];
 for(int t=0;t<n;t++){float y=feed(x+t*8192,alpha[32*t+h],beta[32*t+h],true);if(!lane)dst[t*4096+128*h+j]=y*.08838834765f;}
}
__global__ void remember(Pending* p,const float* x,const float* alpha,const float* beta){
 const int t=blockIdx.y,k=blockIdx.x*256+threadIdx.x;p->x[t*8192+k]=x[t*8192+k];
 if(k<32){p->alpha[32*t+k]=alpha[32*t+k];p->beta[32*t+k]=beta[32*t+k];}
}
__global__ void saveConv(float* past,const float* raw,int n){
 int i=blockIdx.x*256+threadIdx.x;
 for(int k=0;k<3;k++)past[3*i+k]=n+k>=3?raw[8192*(n+k-3)+i]:past[3*i+n+k];
}
__global__ void postScan(float* x,const float* z,const float* gamma){
 int i=blockIdx.x*128+threadIdx.x;
 float y=x[i];x[i]=y*rsqrtf(sum(y*y)/128+1e-6f)*gamma[threadIdx.x]*sigmoid(z[i]);
}
__global__ void batchPle(float* r,const float* normalized,const float* gated,const half* weight,const float* past,int pos){
 int t=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
 float s=0;
 for(int k=0;k<4;k++)s=fmaf(t>=3*(3-k)?normalized[(t-3*(3-k))*8192+i]:past[((pos+t-9+3*k+PleRing)%PleRing)*8192+i],__half2float(weight[4*i+k]),s);
 r[8192*t+i]+=gated[8192*t+i]+silu(s);
}
__global__ void finiteScan(const float* x,size_t n,int* first,float* top){
 int at=INT_MAX;float m=0;for(size_t k=blockIdx.x*size_t(256)+threadIdx.x;k<n;k+=gridDim.x*size_t(256)){const float v=fabsf(x[k]);if(!(v<=3.4e38f))at=min(at,int(k));else m=fmaxf(m,v);}
 atomicMin(first,at);atomicMax((unsigned*)top,__float_as_uint(m));
}
}
