#pragma once
#include "quant.cuh"
#include <mma.h>
#include <cuda_pipeline.h>
namespace hyper {
namespace wm=nvcuda::wmma;
// Dense matrices stay packed in VRAM. Every 256 weights form one block whose
// planes line up with the 32 lanes of a warp: lane i owns weights 8i..8i+7.
//  Nl  4-bit IQ4 codes + 8 scales                 144 bytes
//  Q4  4-bit codes + 8 (scale,bias)               160
//  Q5  Q4 + a plane of fifth bits                 192
//  Q6  8 signed 6-bit codes per lane + 16 scales  224
//  Q8  int8 + 8 scales                            272
// Scales are divided by a per-matrix factor so they never become fp16 denormals.
enum Kind{Half,Nl,Q4,Q5,Q6,Q8};
__host__ __device__ constexpr int packed(int k){return k==Half?512:k==Nl?144:k==Q4?160:k==Q5?192:k==Q6?224:272;}
struct Mat{const u8* p=nullptr;int cols=0,rows=0;Kind kind=Half;float mul=1;half* wide=nullptr;};
struct __align__(8) half4{half x,y,z,w;};
// Four IQ4_NL values at once from 16 bits of codes. The table fits in four
// registers: a lookup in constant memory with a different index in every lane
// is carried out lane by lane and made these matrices three times slower.
DEVICE unsigned nlFour(unsigned c){
 const unsigned lo=__byte_perm(0xbfad9881u,0xf6eaddcfu,c&0x7777),hi=__byte_perm(0x26190d01u,0x71594535u,c&0x7777);
 unsigned m=c&0x8888;m=(m|m<<8)&0x00ff00ffu;m=(m|m<<4)&0x0f0f0f0fu; // bit 3 of each byte
 m=(m>>3&0x01010101u)*255u;return (lo&~m)|(hi&m);
}
template<int K> DEVICE void weights(const u8* b,int i,float (&v)[8]){
 if constexpr(K==Half){
  uint4 raw=((const uint4*)b)[i];auto h=(const half*)&raw;
  #pragma unroll
  for(int j=0;j<8;j++)v[j]=__half2float(h[j]);
 }else if constexpr(K==Q8){
  uint2 raw=((const uint2*)b)[i];float s=__half2float(((const half*)(b+256))[i>>2]);
  #pragma unroll
  for(int j=0;j<4;j++){v[j]=s*(int(raw.x<<(24-8*j))>>24);v[4+j]=s*(int(raw.y<<(24-8*j))>>24);}
 }else{
  unsigned w=((const unsigned*)b)[i];
  if constexpr(K==Nl){
   float s=__half2float(((const half*)(b+128))[i>>2]);const unsigned a=nlFour(w&65535),c=nlFour(w>>16);
   #pragma unroll
   for(int j=0;j<4;j++){v[j]=s*(int(a<<(24-8*j))>>24);v[4+j]=s*(int(c<<(24-8*j))>>24);}
  }else if constexpr(K==Q6){
   unsigned h=((const unsigned short*)(b+160))[i];float s=__half2float(((const half*)(b+128))[i>>1]);
   // The low word contains five complete codes. Join the two remaining
   // bits to the high word once, then sign-extend each six-bit field.
   const unsigned tail=(h<<2)|(w>>30);
   #pragma unroll
   for(int j=0;j<5;j++)v[j]=s*(int(w<<(26-6*j))>>26);
   #pragma unroll
   for(int j=0;j<3;j++)v[j+5]=s*(int(tail<<(26-6*j))>>26);
  }else{
   unsigned sb=((const unsigned*)(b+128))[i>>2],five=0;
   float s=__half2float(__ushort_as_half(sb&65535)),o=__half2float(__ushort_as_half(sb>>16));
   if constexpr(K==Q5)five=b[160+i];
   #pragma unroll
   for(int j=0;j<8;j++)v[j]=fmaf(s,float(((w>>(4*j))&15)|(((five>>j)&1)<<4)),-o);
  }
 }
}
// One warp turns one 256-weight GGUF block into the packed form.
__global__ void repack(const u8* src,u8* dst,int blocks,int type,int kind,float inv){
 int b=blockIdx.x*4+threadIdx.x/32,i=threadIdx.x&31,g=i>>2;
 if(b>=blocks)return;
 u8* out=dst+size_t(b)*packed(kind);
 if(type==8){
  const u8* p=src+size_t(b)*272+34*g;
  uint2 w;auto q=(u8*)&w;for(int j=0;j<8;j++)q[j]=p[2+8*(i&3)+j];
  ((uint2*)out)[i]=w;
  if(!(i&3))((half*)(out+256))[g]=__float2half(fp(p)*inv);
  return;
 }
 unsigned w=0;
 if(type==23){
  const u8* p=src+size_t(b)*136;
  for(int j=0;j<8;j++){int k=8*(i&3)+j;w|=unsigned(nib(p[8+16*g+(k&15)],k>>4))<<(4*j);}
  int sc=nib(p[4+g/2],g)+16*((word(p+2)>>(2*g))&3)-32;
  if(!(i&3))((half*)(out+128))[g]=__float2half(fp(p)*sc*inv);
 }else if(type==14){
  const u8* p=src+size_t(b)*210;unsigned tail=0;
  for(int j=0;j<8;j++){
   int e=8*i+j,h=e>>7,k=e&31,v=(e>>5)&3;
   const unsigned lo=nib(p[h*64+(v&1)*32+k],v>>1);
   const unsigned hi=(p[128+h*32+k]>>(2*v))&3;
   const unsigned code=(lo|(hi<<4))^32u;
   if(j<5)w|=code<<(6*j);else tail|=code<<(6*(j-5));
  }
  w|=tail<<30;
  ((unsigned short*)(out+160))[i]=tail>>2;
  if(!(i&1))((half*)(out+128))[i>>1]=__float2half(fp(p+208)*int(((const signed char*)p)[192+(i>>1)])*inv);
 }else{
  bool five=type==13;const u8* p=src+size_t(b)*(five?176:144);const u8* s=p+4;unsigned top=0;
  int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
  int bias=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
  for(int j=0;j<8;j++){
   int k=8*(i&3)+j;
   w|=unsigned(nib(p[16+(five?32:0)+(g/2)*32+k],g))<<(4*j);
   if(five)top|=unsigned((p[16+k]>>g)&1)<<j;
  }
  if(five)out[160+i]=top;
  if(!(i&3)){half* o=(half*)(out+128)+2*g;o[0]=__float2half(fp(p)*scale*inv);o[1]=__float2half(fp(p+2)*bias*inv);}
 }
 ((unsigned*)out)[i]=w;
}
template<int K> __global__ void gemv(const u8* w,const float* x,float* y,int cols,int rows,float mul){
 const int row=blockIdx.x*4+threadIdx.x/32,i=threadIdx.x&31;
 if(row>=rows)return;
 const int n=cols/256;w+=size_t(row)*n*packed(K);
 float acc=0;
 for(int b=0;b<n;b++,w+=packed(K)){
  float v[8];weights<K>(w,i,v);
  const float4 a=((const float4*)x)[64*b+2*i],c=((const float4*)x)[64*b+2*i+1];
  acc=fmaf(v[0],a.x,fmaf(v[1],a.y,fmaf(v[2],a.z,fmaf(v[3],a.w,acc))));
  acc=fmaf(v[4],c.x,fmaf(v[5],c.y,fmaf(v[6],c.z,fmaf(v[7],c.w,acc))));
 }
 acc=warp(acc);if(!i)y[row]=acc*mul;
}
template<int K> __global__ void expandMat(const u8* w,half* out,int blocks){
 int b=blockIdx.x*4+threadIdx.x/32,i=threadIdx.x&31;if(b>=blocks)return;
 float v[8];weights<K>(w+size_t(b)*packed(K),i,v);
 uint4 raw;auto h=(half*)&raw;
 #pragma unroll
 for(int j=0;j<8;j++)h[j]=__float2half(v[j]);
 ((uint4*)out)[size_t(b)*32+i]=raw;
}
// cols not a multiple of 256 (indexer keys and similar) and fp16 matrices
__global__ void gemvAny(const half* w,const float* x,float* y,int cols,int rows,int tokens){
 const int row=threadIdx.x/32+blockIdx.x*(blockDim.x/32),i=threadIdx.x&31;
 if(row>=rows)return;
 x+=size_t(blockIdx.y)*cols;w+=size_t(row)*cols;
 float acc=0;for(int k=i;k<cols;k+=32)acc=fmaf(__half2float(w[k]),x[k],acc);
 acc=warp(acc);if(!i)y[size_t(blockIdx.y)*rows+row]=acc;
}
// Several matrices in one launch: small ones ride along with a large one and
// the card stays full. `low` applies the hyper-connection's silu(x/4).
struct Dot{const u8* p;const float* x;float* y;float mul;int rows,step;short cols;u8 kind,low;};
struct Dots{Dot d[6];int n;};
constexpr int W=8; // tokens of a writing window: the next one and up to seven drafts
// One warp's part of a row, for T tokens at once: the weights are read and
// unpacked once. The sums of a token do not depend on T.
template<int K,int T> DEVICE void dotRow(const u8* w,const float* x,int stride,int n,int i,float (&acc)[T]){
 #pragma unroll
 for(int t=0;t<T;t++)acc[t]=0;
#ifndef AHEAD
#define AHEAD 8 // blocks whose loads are under way together
#endif
 #pragma unroll AHEAD
 for(int b=0;b<n;b++){
  float v[8];weights<K>(w+b*packed(K),i,v);
  #pragma unroll
  for(int t=0;t<T;t++){
   const float4* p=(const float4*)(x+size_t(t)*stride)+64*b+2*i;const float4 a=p[0],c=p[1];
   acc[t]=fmaf(v[0],a.x,fmaf(v[1],a.y,fmaf(v[2],a.z,fmaf(v[3],a.w,acc[t]))));
   acc[t]=fmaf(v[4],c.x,fmaf(v[5],c.y,fmaf(v[6],c.z,fmaf(v[7],c.w,acc[t]))));
  }
 }
}
// Rows of one warp share the reads of the input, measured best per window length (tests/dense.cu).
__host__ __device__ constexpr int rowsFor(int tokens){return tokens>4?4:2;}
template<int K,int T> DEVICE void dotRows(const Dot& d,int row,int i){
 constexpr int ROWS=rowsFor(T);const int n=d.cols/256;const u8* w[ROWS];float acc[ROWS][T];
 #pragma unroll
 for(int r=0;r<ROWS;r++){w[r]=d.p+size_t(min(row+r,d.rows-1))*n*packed(K);
  #pragma unroll
  for(int t=0;t<T;t++)acc[r][t]=0;}
 #pragma unroll 4
 for(int b=0;b<n;b++){
  float v[ROWS][8];
  #pragma unroll
  for(int r=0;r<ROWS;r++)weights<K>(w[r]+b*packed(K),i,v[r]);
  #pragma unroll
  for(int t=0;t<T;t++){
   const float4* p=(const float4*)(d.x+size_t(t)*d.cols)+64*b+2*i;const float4 a=p[0],c=p[1];
   #pragma unroll
   for(int r=0;r<ROWS;r++){float& s=acc[r][t];
    s=fmaf(v[r][0],a.x,fmaf(v[r][1],a.y,fmaf(v[r][2],a.z,fmaf(v[r][3],a.w,s))));
    s=fmaf(v[r][4],c.x,fmaf(v[r][5],c.y,fmaf(v[r][6],c.z,fmaf(v[r][7],c.w,s))));}
  }
 }
 #pragma unroll
 for(int r=0;r<ROWS;r++)
  #pragma unroll
  for(int t=0;t<T;t++){float x=warp(acc[r][t])*d.mul;if(d.low)x=silu(x*.25f);if(!i&&row+r<d.rows)d.y[t*d.step+row+r]=x;}
}
template<int T> __global__ void dots(const Dots s){
 constexpr int ROWS=rowsFor(T);
 int at=blockIdx.x*4+threadIdx.x/32,k=0;const int i=threadIdx.x&31;
 while(k<s.n&&at>=(s.d[k].rows+ROWS-1)/ROWS)at-=(s.d[k++].rows+ROWS-1)/ROWS;
 if(k==s.n)return;
 const Dot& d=s.d[k];at*=ROWS;
 switch(d.kind){
 case Half:dotRows<Half,T>(d,at,i);break;case Nl:dotRows<Nl,T>(d,at,i);break;case Q4:dotRows<Q4,T>(d,at,i);break;
 case Q5:dotRows<Q5,T>(d,at,i);break;case Q6:dotRows<Q6,T>(d,at,i);break;default:dotRows<Q8,T>(d,at,i);
 }
}
#define TOKENS(n,F) switch(n){case 1:F(1);break;case 2:F(2);break;case 3:F(3);break;case 4:F(4);break;case 5:F(5);break;case 6:F(6);break;case 7:F(7);break;case 8:F(8);break;default:throw std::logic_error("window");}
inline void launchDots(const Dots& s,int n,cudaStream_t st){
 const int each=rowsFor(n);int rows=0;for(int k=0;k<s.n;k++)rows+=(s.d[k].rows+each-1)/each;
 #define F(T) dots<T><<<(rows+3)/4,128,0,st>>>(s)
 TOKENS(n,F)
 #undef F
}
// First half of a hyper-connection read: 8192 columns, shared by the four warps
// of a block. Rows past the first matrix belong to the injection weights.
template<int K,int T> __global__ void squeeze(const u8* w,const u8* w2,const float* xn,float* lo,float* inj,int rows,float mul,float mul2){
 int row=blockIdx.x;const int me=threadIdx.x/32,i=threadIdx.x&31;const bool second=row>=rows;
 if(second){row-=rows;w=w2;mul=mul2;}
 __shared__ float part[4][T];float a[T];
 dotRow<K,T>(w+(size_t(row)*32+me*8)*packed(K),xn+me*2048,8192,8,i,a);
 #pragma unroll
 for(int t=0;t<T;t++){float v=warp(a[t]);if(!i)part[me][t]=v;}
 __syncthreads();
 if(threadIdx.x<T){const int t=threadIdx.x;float v=(part[0][t]+part[1][t]+part[2][t]+part[3][t])*mul;if(second)inj[4*t+row]=v;else lo[256*t+row]=silu(v*.25f);}
}
// Hyper-connection read, second half: gate = up * lo, output = mean of the four
// gated streams. One warp owns one output channel.
template<int K,int T> __global__ void raise(const u8* w,const float* lo,const float* xn,float* out,float mul){
 const int o=blockIdx.x*4+threadIdx.x/32,i=threadIdx.x&31;float g[4][T];
 #pragma unroll
 for(int c=0;c<4;c++)dotRow<K,T>(w+size_t(c*2048+o)*packed(K),lo,256,1,i,g[c]);
 #pragma unroll
 for(int t=0;t<T;t++){
  // gather four sums with one shuffle tree
  bool u=i&2;float a=(u?g[2][t]:g[0][t])+__shfl_xor_sync(~0u,u?g[0][t]:g[2][t],2),b=(u?g[3][t]:g[1][t])+__shfl_xor_sync(~0u,u?g[1][t]:g[3][t],2);
  u=i&1;float v=(u?b:a)+__shfl_xor_sync(~0u,u?a:b,1);
  v+=__shfl_xor_sync(~0u,v,4);v+=__shfl_xor_sync(~0u,v,8);v+=__shfl_xor_sync(~0u,v,16);
  v=xn[t*8192+(i&3)*2048+o]*sigmoid(v*mul);v+=__shfl_xor_sync(~0u,v,1);v+=__shfl_xor_sync(~0u,v,2);
  if(!i)out[t*2048+o]=v*.25f;
 }
}
inline void launchSqueeze(const Mat& m,const Mat* n,const float* xn,float* lo,float* inj,int tokens,cudaStream_t st){
 check(m.cols==8192&&(!n||n->cols==8192),"hyper-connection shape");
 // a type of its own for the small matrix is possible: then it gets a launch of its own
 if(n&&n->kind!=m.kind){Dots s{};s.n=1;s.d[0]={n->p,xn,inj,n->mul,n->rows,n->rows,short(8192),u8(n->kind),0};launchDots(s,tokens,st);n=nullptr;}
 const int rows=m.rows+(n?n->rows:0);const u8* p=n?n->p:nullptr;const float q=n?n->mul:1;check(m.kind==Q8||m.kind==Half,"hyper-connection type");
 #define F(T) if(m.kind==Q8)squeeze<Q8,T><<<rows,128,0,st>>>(m.p,p,xn,lo,inj,m.rows,m.mul,q);else squeeze<Half,T><<<rows,128,0,st>>>(m.p,p,xn,lo,inj,m.rows,m.mul,q)
 TOKENS(tokens,F)
 #undef F
}
inline void launchRaise(const Mat& m,const float* lo,const float* xn,float* out,int tokens,cudaStream_t st){
 check(m.cols==256&&m.rows==8192&&(m.kind==Q8||m.kind==Half),"hyper-connection shape");
 #define F(T) if(m.kind==Q8)raise<Q8,T><<<512,128,0,st>>>(m.p,lo,xn,out,m.mul);else raise<Half,T><<<512,128,0,st>>>(m.p,lo,xn,out,m.mul)
 TOKENS(tokens,F)
 #undef F
}
inline void launchGemv(const Mat& m,const float* x,float* y,cudaStream_t st){
 dim3 g((m.rows+3)/4);
 switch(m.kind){
 case Half:if(m.cols%256)gemvAny<<<g,128,0,st>>>((const half*)m.p,x,y,m.cols,m.rows,1);
  else gemv<Half><<<g,128,0,st>>>(m.p,x,y,m.cols,m.rows,m.mul);break;
 case Nl:gemv<Nl><<<g,128,0,st>>>(m.p,x,y,m.cols,m.rows,m.mul);break;
 case Q4:gemv<Q4><<<g,128,0,st>>>(m.p,x,y,m.cols,m.rows,m.mul);break;
 case Q5:gemv<Q5><<<g,128,0,st>>>(m.p,x,y,m.cols,m.rows,m.mul);break;
 case Q6:gemv<Q6><<<g,128,0,st>>>(m.p,x,y,m.cols,m.rows,m.mul);break;
 case Q8:gemv<Q8><<<g,128,0,st>>>(m.p,x,y,m.cols,m.rows,m.mul);break;
 }
}
inline void launchExpand(const Mat& m,half* out,cudaStream_t st){
 int n=int(size_t(m.cols)*m.rows/256);dim3 g((n+3)/4);
 switch(m.kind){
 case Nl:expandMat<Nl><<<g,128,0,st>>>(m.p,out,n);break;
 case Q4:expandMat<Q4><<<g,128,0,st>>>(m.p,out,n);break;
 case Q5:expandMat<Q5><<<g,128,0,st>>>(m.p,out,n);break;
 case Q6:expandMat<Q6><<<g,128,0,st>>>(m.p,out,n);break;
 case Q8:expandMat<Q8><<<g,128,0,st>>>(m.p,out,n);break;
 default:break;
 }
}
// Uploads a GGUF matrix. The raw copy is freed again.
inline Mat pack(const Tensor& t){
 Mat m;m.cols=int(t.x);m.rows=int(t.y);
 const u64 n=t.x*t.y;check(t.z==1&&n<INT_MAX,"dense size");
 int raw=0;
 switch(t.type){
 case 8:m.kind=Q8;raw=272;break;case 12:m.kind=Q4;raw=144;break;case 13:m.kind=Q5;raw=176;break;
 case 14:m.kind=Q6;raw=210;break;case 23:m.kind=Nl;raw=136;break;
 case 0:case 30:m.p=(const u8*)expand(t);return m;
 default:throw std::runtime_error("dense type "+std::to_string(t.type));
 }
 if(t.x%256){m.p=(const u8*)expand(t);m.kind=Half;return m;}
 const u64 blocks=n/256;check(blocks*raw<=t.span,"dense bounds");
 auto f16=[](const u8* p){uint16_t h;memcpy(&h,p,2);return fabsf(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))));};
 float top=0;
 for(u64 b=0;b<blocks;b++){
  auto p=t.data+b*raw;
  if(t.type==8)for(int g=0;g<8;g++)top=std::max(top,f16(p+34*g));
  else if(t.type==14)top=std::max(top,128*f16(p+208));
  else{top=std::max(top,64*f16(p));if(t.type!=23)top=std::max(top,64*f16(p+2));}
 }
 m.mul=top>0?top:1;
 auto src=upload(t.data,blocks*raw);auto dst=gpu<u8>(blocks*packed(m.kind));
 repack<<<unsigned((blocks+3)/4),128>>>(src,dst,int(blocks),t.type,m.kind,1/m.mul);
 cu(cudaGetLastError());cu(cudaFree(src));m.p=dst;return m;
}
// ---- prompt batches: tensor cores on fp16 copies
__global__ void toHalf(const float* src,half* dst,int n){
 int i=blockIdx.x*256+threadIdx.x;if(4*i>=n)return;
 float4 a=((const float4*)src)[i];
 half4 h;h.x=__float2half(a.x);h.y=__float2half(a.y);h.z=__float2half(a.z);h.w=__float2half(a.w);((half4*)dst)[i]=h;
}
// Weights and tokens meet in 64x64 blocks. Each block streams 32 columns at a
// time into shared memory while it multiplies the columns that came before, so
// a value fetched from VRAM or L2 serves 64 products. Every sum has one owner
// and one order: results do not depend on scheduling.
typedef wm::fragment<wm::accumulator,16,16,16,float> Sums;
constexpr int Stages=3;
struct Panel{half v[Stages][2][64][16];}; // 12 KiB
// 256 aligned 16-byte words, two per thread; rows past `used` repeat the last
DEVICE void fill(half (*to)[64][16],const half* from,int cols,int used){
 #pragma unroll
 for(int q=0;q<2;q++){const int e=threadIdx.x+128*q,r=e>>2;__pipeline_memcpy_async((uint4*)to[(e>>1)&1][r]+(e&1),(const uint4*)(from+size_t(min(r,used-1))*cols)+(e&3),16);}
}
DEVICE void product(Sums (&c)[2][2],const half (*w)[64][16],const half (*x)[64][16],int rows,int tokens){
 const int me=threadIdx.x/32;const int wr=32*(me&1),xt=32*(me>>1);
 wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a[2];
 wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b[2];
 #pragma unroll
 for(int k=0;k<2;k++){
  #pragma unroll
  for(int j=0;j<2;j++){wm::load_matrix_sync(a[j],w[k][wr+16*j],16);wm::load_matrix_sync(b[j],x[k][xt+16*j],16);}
  #pragma unroll
  for(int j=0;j<2;j++)if(32*(me>>1)+16*j<tokens){
   #pragma unroll
   for(int r=0;r<2;r++)wm::mma_sync(c[r][j],a[r],b[j],c[r][j]);
  }
 }
}
DEVICE void clear(Sums (&c)[2][2]){
 #pragma unroll
 for(int j=0;j<4;j++)wm::fill_fragment(c[j>>1][j&1],0.f);
}
// Matrices that read the same input run as one launch, their rows joined end
// to end: alone, a matrix of 64 rows leaves most of the card empty. A block owns
// 128 rows and T tokens; it may reach from one matrix into the next. Blocks of the
// same rows run side by side, so the weights leave the card memory once for all tokens.
struct Joined{struct Piece{const half* w;float* out;float mul;int from,rows;}piece[5];int n,rows;};
template<int T,int K=0> __global__ void tileMany(Joined all,const half* x,int width,int n){
 const int cols=K?K:width;
 constexpr int Half=T/32,Rows=128+T;const int row=blockIdx.y*128,t=blockIdx.x*T,me=threadIdx.x/32,xr=min(T,n-t),steps=cols/32,wm0=32*(me&3),xm=T/2*(me>>2);
 __shared__ __align__(16) half P[3][2][Rows][16];Sums c[2][Half];
 #pragma unroll
 for(int k=0;k<2*Half;k++)wm::fill_fragment(c[k/Half][k%Half],0.f);
 auto of=[&](int r)->const Joined::Piece&{int k=0;while(k+1<all.n&&r>=all.piece[k+1].from)k++;return all.piece[k];};
 const uint4* from[Rows/64]; // a thread fetches the same rows in every step
 #pragma unroll
 for(int q=0;q<Rows/64;q++){const int e=threadIdx.x+256*q,r=e>>2;from[q]=nullptr;
  if(r<128){if(row+r<all.rows){const auto& p=of(row+r);from[q]=(const uint4*)(p.w+size_t(row+r-p.from)*cols)+(e&3);}}
  else if(r-128<xr)from[q]=(const uint4*)(x+size_t(t+r-128)*cols)+(e&3);}
 #pragma unroll 3
 for(int k=0;k<steps+2;k++){
  if(k>=2){const int now=(k-2)%3;__pipeline_wait_prior(1);__syncthreads();
   #pragma unroll
   for(int q=0;q<2;q++){
    wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a[2];
    #pragma unroll
    for(int r=0;r<2;r++)wm::load_matrix_sync(a[r],P[now][q][wm0+16*r],16);
    #pragma unroll
    for(int m=0;m<Half;m++){wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b;wm::load_matrix_sync(b,P[now][q][128+xm+16*m],16);
     #pragma unroll
     for(int r=0;r<2;r++)wm::mma_sync(c[r][m],a[r],b,c[r][m]);}
   }}
  if(k<steps)
   #pragma unroll
   for(int q=0;q<Rows/64;q++)if(from[q]){const int e=threadIdx.x+256*q;__pipeline_memcpy_async((uint4*)P[k%3][(e>>1)&1][e>>2]+(e&1),from[q]+4*k,16);}
  __pipeline_commit();
 }
 #pragma unroll
 for(int r=0;r<2;r++){const int y=row+wm0+16*r;if(y>=all.rows)continue;const auto& p=of(y);
  #pragma unroll
  for(int m=0;m<Half;m++){const int z=xm+16*m;if(z>=xr)continue;
   #pragma unroll
   for(int k=0;k<8;k++)c[r][m].x[k]*=p.mul;
   wm::store_matrix_sync(p.out+size_t(t+z)*p.rows+y-p.from,c[r][m],p.rows,wm::mem_col_major);}}
}
inline void launchTiles(const Joined& all,const half* x,int cols,int n,cudaStream_t st,bool experimental){
 static const int full=getenv("HYPER_TALL")?atoi(getenv("HYPER_TALL")):2048; // fewer rows do not fill the card with large blocks
 if(all.rows>=full){
  const dim3 grid((n+127)/128,(all.rows+127)/128);
  // The joined QKV and attention projections share a fixed inner dimension.
  if(experimental&&cols==2048)tileMany<128,2048><<<grid,256,0,st>>>(all,x,cols,n);
  else tileMany<128><<<grid,256,0,st>>>(all,x,cols,n);
 }else tileMany<64><<<dim3((n+63)/64,(all.rows+127)/128),256,0,st>>>(all,x,cols,n);
}
}
