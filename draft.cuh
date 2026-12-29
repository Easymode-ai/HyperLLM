#pragma once
#include "batch.cuh"
namespace hyper {
// The model's own draft layer (MTP). It takes the residual streams behind the
// last layer at position p and the token at p+1, and guesses the token at p+2;
// its own streams and the guess then give the next one.
// It looks back over the last 512 positions, which keeps it small in any chat.
constexpr int Look=512,DraftRing=1024,ExpertBlocks=12288;
struct Draft{ // on the card
 float r[W*8192];half key[DraftRing*512],value[DraftRing*512];Step step;int guess;float sure;
};
__global__ void embed(const uint16_t* from,float* out){
 const int i=blockIdx.x*256+threadIdx.x;out[i]=__uint_as_float(unsigned(from[i])<<16);
}
__global__ void blend(const float* hidden,const float* token,float* r){
 const int i=blockIdx.x*256+threadIdx.x,t=blockIdx.y;r[t*8192+i]=hidden[t*8192+i]+token[t*2048+i%2048];
}
__global__ void draftStore(const float* key,const float* value,Draft* d){
 const int t=blockIdx.x,i=threadIdx.x,at=((d->step.pos+t)&(DraftRing-1))*512+i;
 d->key[at]=__float2half(key[t*512+i]);d->value[at]=__float2half(value[t*512+i]);
}
__global__ void draftAttend(const float* q,const Draft* d,float* y){
 const int h=blockIdx.x,row=d->step.keep-1,kv=h/8,me=threadIdx.x/32,i=threadIdx.x&31,pos=d->step.pos+row;
 q+=row*8192+512*h;const float4 a=((const float4*)q)[2*i],b=((const float4*)q)[2*i+1];
 float top=-INFINITY,den=0,out[8]={};
 for(int p=max(d->step.floor,pos-Look+1)+me;p<=pos;p+=8){
  const int at=((p&(DraftRing-1))*512+kv*256)/4+2*i;const half4 k0=((const half4*)d->key)[at],k1=((const half4*)d->key)[at+1];
  float s=a.x*__half2float(k0.x)+a.y*__half2float(k0.y)+a.z*__half2float(k0.z)+a.w*__half2float(k0.w)+b.x*__half2float(k1.x)+b.y*__half2float(k1.y)+b.z*__half2float(k1.z)+b.w*__half2float(k1.w);
  s=warp(s)*.0625f;const half4 v0=((const half4*)d->value)[at],v1=((const half4*)d->value)[at+1];
  const float m=fmaxf(top,s),f=__expf(top-m),w=__expf(s-m);top=m;den=den*f+w;
  const float v[8]={__half2float(v0.x),__half2float(v0.y),__half2float(v0.z),__half2float(v0.w),__half2float(v1.x),__half2float(v1.y),__half2float(v1.z),__half2float(v1.w)};
  #pragma unroll
  for(int j=0;j<8;j++)out[j]=out[j]*f+w*v[j];
 }
 __shared__ float tops[8],dens[8],outs[8][256];
 if(!i){tops[me]=top;dens[me]=den;}
 #pragma unroll
 for(int j=0;j<8;j++)outs[me][8*i+j]=out[j];
 __syncthreads();
 const int j=threadIdx.x;float m=-INFINITY,total=0,sum=0;for(int k=0;k<8;k++)m=fmaxf(m,tops[k]);
 for(int k=0;k<8;k++){const float f=__expf(tops[k]-m);total+=f*dens[k];sum+=f*outs[k][j];}
 y[256*h+j]=sum/total*sigmoid(q[256+j]);
}
template<bool Down> __global__ void draftDot(const u8* w,const Selection* sel,const float* x,float* out,float mul){
 const int e=blockIdx.y,row=blockIdx.x*4+threadIdx.x/32,i=threadIdx.x&31;constexpr int n=Down?2:8;
 w+=(size_t(sel[e/8].id[e&7])*ExpertBlocks+(Down?8192:0)+size_t(row)*n)*packed(Q4);x+=Down?e*512:e/8*2048;
 float a[1];dotRow<Q4,1>(w,x,0,n,i,a);a[0]=warp(a[0]);if(!i)out[e*(Down?2048:1024)+row]=a[0]*mul;
}
// How likely the guess is among the logits it was chosen from.
__global__ void chancePart(const float* x,const int* guess,float* part,int n,int plain,int jump){
 const int id=*guess;if(id<0)return;const float top=x[id<plain?id:id-jump];float a=0;
 for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=gridDim.x*blockDim.x)a+=__expf(x[k]-top);
 a=warp(a);if(!(threadIdx.x&31))part[blockIdx.x*(blockDim.x/32)+threadIdx.x/32]=a;
}
__global__ void chance(const float* part,int n,float* out){float a=0;for(int k=threadIdx.x;k<n;k+=32)a+=part[k];a=warp(a);if(!threadIdx.x)*out=1/a;}
__global__ void pick(float* r,float* inj,int row){
 const int k=blockIdx.x*256+threadIdx.x;
 r[k]=r[row*8192+k];
 if(k<4)inj[k]=inj[row*4+k];
}
}
