#pragma once
#include "dense.cuh"
namespace hyper {

// ---- prompts: experts are unpacked once per chunk and multiplied with all
// tokens that chose them, so an expert outside VRAM crosses PCIe only once.
constexpr int Group=16,Entries=16384,WSize=3<<20;
struct Job{const u8* part[3];int type[3];};
struct Jobs{Job job[Group];int n;};
__global__ void unpackExperts(Jobs jobs,half* out,Tables table){
 const int unit=blockIdx.x*4+threadIdx.x/32,part=unit>>12,i=threadIdx.x&31;
 const Job& j=jobs.job[blockIdx.y];const int type=j.type[part];
 int bytes=0;switch(type){case 16:bytes=66;break;case 17:bytes=74;break;case 18:bytes=98;break;case 21:bytes=110;break;case 22:bytes=82;break;default:bytes=56;}
 auto v=decode(j.part[part]+(unit&4095)*bytes,type,i,table);
 uint4 raw;auto h=(half*)&raw;
 #pragma unroll
 for(int k=0;k<4;k++){h[k]=__float2half((int(unsigned(v.lo)<<(24-8*k))>>24)*v.scale);h[4+k]=__float2half((int(unsigned(v.hi)<<(24-8*k))>>24)*v.scale);}
 ((uint4*)(out+size_t(blockIdx.y)*WSize))[unit*32+i]=raw;
}
// A run is up to 128 tokens of one expert: its weights are read once for all.
// Blocks have 8 warps: a warp owns 32 outputs of 32 tokens. Each value fetched
// serves 64 or 128 products. Every sum has one owner and one order.
struct Run{int slot,tile,n;};
constexpr int RunTiles=8;
// 32 columns of 256 rows, up to three sources. Every 16 x 16 tile lies in one
// piece: rows of a tile 64 bytes apart would wait for the same memory banks.
typedef half Rows[2][256][16];
DEVICE uint4* place(Rows& p,int e){return (uint4*)p[(e>>1)&1][e>>2]+(e&1);} // of 1024 words, 4 per row
// N products of 32 rows at w, w+step.. and N or 1 inputs of 32 tokens
template<int N,bool OneInput> DEVICE void multiply(Sums (&c)[N][2][2],const Rows& p,int w,int x,int used){
 #pragma unroll
 for(int q=0;q<2;q++){
  wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a[2];wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b[2];
  #pragma unroll
  for(int h=0;h<N;h++){
   #pragma unroll
   for(int m=0;m<2;m++){
    if(OneInput||!h)wm::load_matrix_sync(a[m],p[q][w+64*h+16*m],16);
    if(!OneInput||!h)wm::load_matrix_sync(b[m],p[q][x+32*h+16*m],16);}
   if(!OneInput&&32*h>=used)continue;
   #pragma unroll
   for(int m=0;m<4;m++)wm::mma_sync(c[h][m>>1][m&1],a[m>>1],b[m&1],c[h][m>>1][m&1]);
  }
 }
}
__global__ void expertIn(const half* w,const half* x,const int* token,const Run* runs,half* out){
 const Run r=runs[blockIdx.y];const int row=blockIdx.x*64,t=r.tile*16,i=threadIdx.x&31,me=threadIdx.x/32,xr=16*r.n,wm0=me&1,z0=32*(me>>1);
 w+=size_t(r.slot)*WSize+size_t(row)*2048;token+=t;const bool busy=z0<xr;
 __shared__ __align__(16) Rows P[3];Sums gu[2][2][2];clear(gu[0]);clear(gu[1]);auto &g=gu[0],&u=gu[1];
 const uint4* from[4]; // a thread fetches the same rows in every step, the inputs straight from the chunk
 #pragma unroll
 for(int q=0;q<4;q++){const int e=(threadIdx.x^((threadIdx.x&2)<<2))+256*q,y=e>>2;const half* p=nullptr;
  if(y<64)p=w+y*2048;else if(y<128)p=w+(512+y-64)*2048;else if(y<128+xr&&token[y-128]>=0)p=x+size_t(token[y-128])*2048;
  from[q]=p?(const uint4*)p+(e&3):nullptr;}
 #pragma unroll 3
 for(int k=0;k<66;k++){
  if(k>=2){const int now=(k-2)%3;__pipeline_wait_prior(1);__syncthreads();
   if(busy)multiply<2,true>(gu,P[now],32*wm0,128+z0,32);}
  if(k<64)
   #pragma unroll
   for(int q=0;q<4;q++)if(from[q])__pipeline_memcpy_async(place(P[k%3],(threadIdx.x^((threadIdx.x&2)<<2))+256*q),from[q]+4*k,16);
  __pipeline_commit();
 }
 __syncthreads();if(!busy)return;float* s=(float*)P+me*256;
 #pragma unroll
 for(int a=0;a<2;a++)
  #pragma unroll
  for(int j=0;j<2;j++){
   const int y=row+32*wm0+16*a,z=z0+16*j;if(z>=xr)continue;
   #pragma unroll
   for(int k=0;k<8;k++)g[a][j].x[k]=silu(g[a][j].x[k])*u[a][j].x[k];
   __syncwarp();wm::store_matrix_sync(s,g[a][j],16,wm::mem_col_major);__syncwarp();
   #pragma unroll
   for(int k=0;k<8;k+=4){half4 h;const int e=8*i+k;h.x=__float2half(s[e]);h.y=__float2half(s[e+1]);h.z=__float2half(s[e+2]);h.w=__float2half(s[e+3]);*(half4*)(out+size_t(t+z+e/16)*512+y+(e&15))=h;}
   __syncwarp();
  }
}
// Up to 8 experts add to one token in any order. Fixed point makes that exact:
// the same prompt gives the same reply every time.
// Two neighbours share a 64-bit word, so one atomic serves both. The largest
// value seen is 40: 255 for one expert leaves room for all eight.
constexpr float Fixed=1048576.f;
DEVICE int fixedOf(float v){return __float2int_rn(fminf(fmaxf(v,-255.f),255.f)*Fixed);}
__global__ void expertOut(const half* w,const half* x,const Run* runs,const int* token,const float* scale,long long* sum){
 const Run r=runs[blockIdx.y];const int row=blockIdx.x*128,t=r.tile*16,i=threadIdx.x&31,me=threadIdx.x/32,xr=16*r.n,y0=32*(me&3),x0=64*(me>>2);
 w+=size_t(r.slot)*WSize+(2<<20)+size_t(row)*512;x+=size_t(t)*512;
 __shared__ __align__(16) Rows P[3];Sums c[2][2][2];clear(c[0]);clear(c[1]);
 #pragma unroll 3
 for(int k=0;k<18;k++){
  if(k>=2){const int now=(k-2)%3;__pipeline_wait_prior(1);__syncthreads();
   multiply<2,false>(c,P[now],y0,128+x0,xr-x0);}
  if(k<16)
   #pragma unroll
   for(int q=0;q<4;q++){const int e=(threadIdx.x^((threadIdx.x&2)<<2))+256*q,y=e>>2;if(y>=128+xr)continue;
    __pipeline_memcpy_async(place(P[k%3],e),(const uint4*)((y<128?w+y*512:x+(y-128)*512)+32*k)+(e&3),16);}
  __pipeline_commit();
 }
 // An instruction adds to whole 128-byte lines, 32 outputs of two tokens: with
 // half lines of four tokens the additions took nearly twice as long.
 __syncthreads();float* s=(float*)P+me*512;
 #pragma unroll
 for(int m=0;m<4;m++){
  const int j=m&1,h=m>>1,y=row+y0,z=x0+32*h+16*j;if(z>=xr)continue;
  wm::store_matrix_sync(s,c[h][0][j],32,wm::mem_col_major);wm::store_matrix_sync(s+16,c[h][1][j],32,wm::mem_col_major);__syncwarp();
  #pragma unroll
  for(int k=0;k<8;k++){const int e=64*k+2*i,at=t+z+e/32,q=token[at];if(q>=0)atomicAdd((unsigned long long*)sum+size_t(q)*1024+(y+(e&31))/2,(unsigned long long)(((long long)fixedOf(s[e+1]*scale[at])<<32)+fixedOf(s[e]*scale[at])));}
  __syncwarp();
 }
}
__global__ void addSums(float* y,const long long* sum){
 const size_t k=size_t(blockIdx.x)*256+threadIdx.x;const long long both=sum[k/2];const int low=int(both);y[k]+=(k&1?int((both-low)>>32):low)/Fixed;
}
__global__ void shareGate(float* y,const float* gate){
 y[size_t(blockIdx.y)*2048+blockIdx.x*256+threadIdx.x]*=sigmoid(gate[blockIdx.y]);
}
}
