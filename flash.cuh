#pragma once
#include "draft.cuh"
#include "sweep.cuh"
namespace hyper {
// DMTP (arXiv 2611.37561): the model's draft layer guesses the first token T1,
// then five small layers guess its successors in one pass. Their
// input is [last token, T1, one mask per successor]; they look back at what five layers of
// the model made of the last 2048 tokens. A selector then walks through the 16
// best candidates of each place, each choice depending on the one before.
constexpr int FlashLayers=5,FlashRing=4096,FlashLook=2048,FlashMask=248280,Block=8,Free=Block-2,Tail=1024,Cands=16;
constexpr int FlashFrom[FlashLayers]={1,11,21,31,40}; // the read of this layer (40: the last one) is the input
struct Flash{ // on the card
 float feature[W*FlashLayers*2048],r[Block*8192],dyn[Block*512],hidden[2048],extra[2048];
 half key[FlashLayers][FlashRing*512],value[FlashLayers][FlashRing*512];
 Best cand[Free*64*Cands],top[Free*Cands];Step step;
};
struct Guess{int id;float sure;};
__global__ void keepFeature(const float* x,float* feature){ // rows of 5 x 2048
 const int t=blockIdx.x,i=threadIdx.x;for(int k=i;k<2048;k+=256)feature[size_t(t)*FlashLayers*2048+k]=x[t*2048+k];
}
__global__ void tailFeature(const half* x,float* feature){
 const int t=blockIdx.x,i=threadIdx.x;for(int k=i;k<2048;k+=256)feature[size_t(t)*FlashLayers*2048+k]=__half2float(x[t*2048+k]);
}
__global__ void flashRope(float* q,float* key,int heads,const Step* step,int after,Spots spots){ // rows of heads x 256
 const int t=blockIdx.y,h=blockIdx.x*4+threadIdx.x/32,i=threadIdx.x&31,pos=step->pos+(after?step->keep+step->epoch:0)+t;
 float* x;if(h<heads)x=q+t*4096+256*h;else if(h<heads+2)x=key+t*512+256*(h-heads);else return;
 float c,s;__sincosf(spotOf(spots,pos,i)*__expf(-.503690489f*i),&s,&c);const float a=x[i],b=x[i+32];x[i]=a*c-b*s;x[i+32]=a*s+b*c;
}
__global__ void flashStore(const float* key,const float* value,half* k,half* v,const Step* step,int after){
 const int t=blockIdx.x,i=threadIdx.x,at=((step->pos+(after?step->keep:0)+t)&(FlashRing-1))*512+i;k[at]=__float2half(key[t*512+i]);v[at]=__float2half(value[t*512+i]);
}
// Two taps per channel: this token and the one before it in the block.
__global__ void flashConv(const float* x,const float* base,const float* dyn,float* y,int phase){
 const int t=blockIdx.x,c=threadIdx.x;base+=phase*4096;dyn+=t*512+phase*256;
 #pragma unroll
 for(int j=c;j<2048;j+=512){const int g=j/16;const float d0=dyn[g],d1=dyn[128+g];float v=(base[j]+d0)*x[t*2048+j];if(t)v=fmaf(base[2048+j]+d1,x[(t-1)*2048+j],v);y[t*2048+j]=v;}
}
__global__ void flashClip(float* y,float top){const int k=blockIdx.x*256+threadIdx.x;y[k]=fminf(fmaxf(y[k],-top),top);}
// Block tokens see the past and the whole block.
__global__ void flashAttend(const float* q,const float* gate,const half* key,const half* value,const Step* step,float* y){
 const int h=blockIdx.x,row=blockIdx.y,kv=h/8,me=threadIdx.x/32,i=threadIdx.x&31,live=step->pos+step->keep;
 q+=row*4096+256*h;const float4 a=((const float4*)q)[2*i],b=((const float4*)q)[2*i+1];float top=-INFINITY,den=0,out[8]={};
 for(int p=max(step->floor,live+row-FlashLook+1)+me;p<live+int(gridDim.y);p+=8){
  const int at=((p&(FlashRing-1))*512+kv*256)/4+2*i;const half4 k0=((const half4*)key)[at],k1=((const half4*)key)[at+1];
  float s=a.x*__half2float(k0.x)+a.y*__half2float(k0.y)+a.z*__half2float(k0.z)+a.w*__half2float(k0.w)+b.x*__half2float(k1.x)+b.y*__half2float(k1.y)+b.z*__half2float(k1.z)+b.w*__half2float(k1.w);
  s=warp(s)*.0625f;const half4 v0=((const half4*)value)[at],v1=((const half4*)value)[at+1];
  const float m=fmaxf(top,s),f=__expf(top-m),w=__expf(s-m);top=m;den=den*f+w;
  const float v[8]={__half2float(v0.x),__half2float(v0.y),__half2float(v0.z),__half2float(v0.w),__half2float(v1.x),__half2float(v1.y),__half2float(v1.z),__half2float(v1.w)};
  #pragma unroll
  for(int j=0;j<8;j++)out[j]=out[j]*f+w*v[j];
 }
 __shared__ float tops[8],dens[8],outs[8][256];if(!i){tops[me]=top;dens[me]=den;}
 #pragma unroll
 for(int j=0;j<8;j++)outs[me][8*i+j]=out[j];
 __syncthreads();
 const int j=threadIdx.x;float m=-INFINITY,total=0,sum=0;for(int k=0;k<8;k++)m=fmaxf(m,tops[k]);
 for(int k=0;k<8;k++){const float f=__expf(tops[k]-m);total+=f*dens[k];sum+=f*outs[k][j];}
 y[row*4096+256*h+j]=sum/total*sigmoid(gate[row*4096+256*h+j]);
}
__global__ void flashExtra(float* r,const float* extra){ // T1 also carries what the draft layer thought
 const int c=blockIdx.x,k=threadIdx.x;r+=8192+c*2048;for(int j=k;j<2048;j+=256)r[j]+=extra[j];
}
// The 16 best of a row, best first. Blocks reduce their part, then one block the rest.
DEVICE void sixteen(float v,int id,Best* out){
 __shared__ Best lead[32];const int me=threadIdx.x/32,lane=threadIdx.x&31,warps=blockDim.x/32;
 for(int k=0;k<Cands;k++){
  float m=v;for(int j=16;j;j/=2)m=fmaxf(m,__shfl_xor_sync(~0u,m,j));
  const unsigned who=__ballot_sync(~0u,v==m);const int win=__ffs(who)-1,wid=__shfl_sync(~0u,id,win<0?0:win);if(!lane)lead[me]={m,wid};
  __syncthreads();Best b=lead[0];int from=0;for(int w=1;w<warps;w++)if(lead[w].v>b.v){b=lead[w];from=w;}
  if(!threadIdx.x)out[k]=b;if(from==me&&lane==win)v=-INFINITY;__syncthreads();
 }
}
__global__ void candPart(const float* x,Best* out,int n,int plain,int jump){
 const int b=blockIdx.x,t=blockIdx.y;x+=size_t(t)*n;float v=-INFINITY;int id=-1;
 for(int k=b*256+threadIdx.x;k<n;k+=gridDim.x*256)if(x[k]>v){v=x[k];id=k<plain?k:k+jump;}
 sixteen(v,id,out+(t*64+b)*Cands);
}
__global__ void candAll(const Best* in,Best* out){
 const int t=blockIdx.x;in+=t*64*Cands;Best b=in[threadIdx.x];sixteen(b.v,b.id,out+t*Cands);
}
__global__ void flashWalk(const Best* top,const float* hidden,const u8* before,float mulA,const u8* after,float mulB,const int* first,Guess* out,int rows){
 const int lane=threadIdx.x&31,c=threadIdx.x/32;__shared__ float score[Cands];int prev=*first;
 for(int t=0;t<rows;t++){
  float a[8],b[8],s=0;const Best me=top[t*Cands+c];const int id=max(me.id,0);
  weights<Q8>(before+size_t(prev)*packed(Q8),lane,a);weights<Q8>(after+size_t(id)*packed(Q8),lane,b);
  #pragma unroll
  for(int k=0;k<8;k++)s=fmaf(a[k]*b[k],hidden[t*256+8*lane+k],s);
  s=warp(s)*mulA*mulB+me.v;if(!lane)score[c]=s;__syncthreads();
  int best=0;for(int k=1;k<Cands;k++)if(score[k]>score[best])best=k;
  float sum=0;for(int k=0;k<Cands;k++)sum+=__expf(score[k]-score[best]);prev=max(top[t*Cands+best].id,0);if(!threadIdx.x)out[t]={prev,1/sum};__syncthreads();
 }
}
}
