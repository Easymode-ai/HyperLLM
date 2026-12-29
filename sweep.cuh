#pragma once
#include <cstring>
#include "qsa.cuh"
namespace hyper {
// The delta rule for a prompt, 32 tokens at a time. With S the state,
//   step(t) = (v(t) - d(t) k(t)S) b(t),  S <- d(t) S + k(t) step(t),  y(t) = q(t)S
// all products with S and among keys and queries are matrix products over the
// block; what is left in order is a small solve on kS and qS (32 x 32 each).
// One block of threads owns 32 value channels of one head for all tokens.
template<int Pad=0> __global__ void sweep(const float* x,const float* alpha,const float* beta,const float* bias,const float* a,float* dst,int tokens,float* memory){
 constexpr int T=32;const int h=blockIdx.y,c0=blockIdx.x*32,me=threadIdx.x/32,i=threadIdx.x&31;
 // Offset successive tiles by one half row to spread accesses across banks.
 __shared__ __align__(16) half KQ[8][2*T+Pad][16];__shared__ __align__(16) half H[2][128+Pad][16];__shared__ __align__(16) float R[64][64];
 __shared__ __align__(16) half E[2][T+Pad][16];__shared__ float d[T],b[T];
 float S[32];memory+=16384*size_t(h)+c0+i;
 #pragma unroll
 for(int r=0;r<32;r++)S[r]=memory[(32*me+r)*128];
 for(int t0=0;t0<tokens;t0+=T){
  const int n=min(T,tokens-t0);const float* p=x+size_t(t0)*8192;float v[8];
  #pragma unroll 4
  for(int k=0;k<16;k++){ // rows 0..31 keys, 32..63 queries
   const int e=threadIdx.x+128*k,row=e>>5,t=row&31;half4 o={};
   if(t<n){const float4 f=((const float4*)(p+size_t(t)*8192+(row<T?2048:0)+128*(h&15)))[e&31];o.x=__float2half(f.x);o.y=__float2half(f.y);o.z=__float2half(f.z);o.w=__float2half(f.w);}
   ((half4*)KQ[(e&31)>>2][row])[e&3]=o;
  }
  #pragma unroll
  for(int r=0;r<8;r++){const int t=4*r+me;v[r]=t<n?p[size_t(t)*8192+4096+128*h+c0+i]:0;}
  #pragma unroll
  for(int r=0;r<32;r++)H[i>>4][32*me+r][i&15]=__float2half(S[r]);
  if(!me){const int t=t0+i;if(i<n){const float u=alpha[32*t+h]+bias[h];d[i]=__expf(a[h]*(u>20?u:log1pf(__expf(u))));b[i]=sigmoid(beta[32*t+h]);}else{d[i]=1;b[i]=0;}}
  __syncthreads();
  {
   wm::fragment<wm::accumulator,16,16,16,float> c[2][2];
   #pragma unroll
   for(int k=0;k<4;k++)wm::fill_fragment(c[k>>1][k&1],0.f);
   #pragma unroll 2
   for(int k=0;k<128;k+=16){
    wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> A[2];
    #pragma unroll
    for(int r=0;r<2;r++)wm::load_matrix_sync(A[r],KQ[k>>4][32*(me&1)+16*r],16);
    if(me<2){wm::fragment<wm::matrix_b,16,16,16,half,wm::row_major> B[2];
     #pragma unroll
     for(int q=0;q<2;q++)wm::load_matrix_sync(B[q],H[q][k],16);
     #pragma unroll
     for(int m=0;m<4;m++)wm::mma_sync(c[m>>1][m&1],A[m>>1],B[m&1],c[m>>1][m&1]);
    }else{wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> B[2];
     #pragma unroll
     for(int q=0;q<2;q++)wm::load_matrix_sync(B[q],KQ[k>>4][16*q],16);
     #pragma unroll
     for(int m=0;m<4;m++)wm::mma_sync(c[m>>1][m&1],A[m>>1],B[m&1],c[m>>1][m&1]);
    }
   }
   #pragma unroll
   for(int m=0;m<4;m++)wm::store_matrix_sync(R[32*(me&1)+16*(m>>1)]+32*(me>>1)+16*(m&1),c[m>>1][m&1],64,wm::mem_row_major);
  }
  __syncthreads();
  // R: [kS | k k'] over [qS | q k']. A lane is a channel, a warp every fourth token.
  // Four tokens at a time: every warp solves them alone from the rows all have
  // put into `W`, then brings its own rows up to date. Waiting for the other
  // warps after each token took half of the kernel's time.
  float A[8],B[8];constexpr int Win=4;float (*W)[32]=(float(*)[32])H;
  #pragma unroll
  for(int r=0;r<8;r++){A[r]=R[4*r+me][i];B[r]=R[T+4*r+me][i];}
  #pragma unroll
  for(int t1=0;t1<T;t1+=Win){
   #pragma unroll
   for(int r=t1/4;r<(t1+Win)/4;r++){W[4*r+me-t1][i]=A[r];W[Win+4*r+me-t1][i]=v[r];}
   __syncthreads();float z[Win],o[Win];
   #pragma unroll
   for(int k=0;k<Win;k++)z[k]=W[k][i];
   #pragma unroll
   for(int k=0;k<Win;k++){const int t=t1+k;const float keep=d[t];o[k]=(W[Win+k][i]-keep*z[k])*b[t];
    #pragma unroll
    for(int u=k+1;u<Win;u++)z[u]=fmaf(R[t1+u][T+t],o[k],keep*z[u]);
    if((k&3)==me)E[i>>4][t][i&15]=__float2half(o[k]);
    #pragma unroll
    for(int r=t1/4;r<8;r++){const int u=4*r+me;if(r>=(t1+Win)/4)A[r]=fmaf(R[u][T+t],o[k],keep*A[r]);if(u>=t)B[r]=fmaf(R[T+u][T+t],o[k],keep*B[r]);}
   }
   __syncthreads();
  }
  #pragma unroll
  for(int r=0;r<8;r++){const int t=4*r+me;if(t<n)dst[size_t(t0+t)*4096+128*h+c0+i]=B[r]*.08838834765f;}
  // S <- product of all d * S + sum of what each step left
  float w[T],all=1;
  #pragma unroll
  for(int t=T-1;t>=0;t--){w[t]=all;all*=d[t];}
  #pragma unroll
  for(int r=0;r<8;r++){const int t=4*r+me;if(t>=n)E[i>>4][t][i&15]=__float2half(0);
   half4& o=((half4*)KQ[i>>2][t])[i&3];float f=w[0];
   #pragma unroll
   for(int k=0;k<4;k++)if(me==k)f=w[4*r+k];
   o.x=__float2half(__half2float(o.x)*f);o.y=__float2half(__half2float(o.y)*f);o.z=__float2half(__half2float(o.z)*f);o.w=__float2half(__half2float(o.w)*f);}
  __syncthreads();
  float (*G)[32]=(float(*)[32])R;
  {
   wm::fragment<wm::accumulator,16,16,16,float> c[2][2];
   #pragma unroll
   for(int k=0;k<4;k++)wm::fill_fragment(c[k>>1][k&1],0.f);
   #pragma unroll
   for(int s=0;s<T;s+=16){
    wm::fragment<wm::matrix_a,16,16,16,half,wm::col_major> A[2];wm::fragment<wm::matrix_b,16,16,16,half,wm::row_major> B[2];
    #pragma unroll
    for(int r=0;r<2;r++){wm::load_matrix_sync(A[r],KQ[2*me+r][s],16);wm::load_matrix_sync(B[r],E[r][s],16);}
    #pragma unroll
    for(int m=0;m<4;m++)wm::mma_sync(c[m>>1][m&1],A[m>>1],B[m&1],c[m>>1][m&1]);
   }
   #pragma unroll
   for(int m=0;m<4;m++)wm::store_matrix_sync(G[32*me+16*(m>>1)]+16*(m&1),c[m>>1][m&1],32,wm::mem_row_major);
  }
  __syncthreads();
  #pragma unroll
  for(int r=0;r<32;r++)S[r]=fmaf(all,S[r],G[32*me+r][i]);
 }
 #pragma unroll
 for(int r=0;r<32;r++)memory[(32*me+r)*128]=S[r];
}
// ---- attention for a prompt: a block takes four neighbouring tokens and the
// eight heads that share keys and values, so 32 queries go through one list of
// groups, each with a bit per token that chose it. (32 tokens of one head need
// lists four times as long: far back, a group is chosen by 7 tokens of 32.)
struct Seen{int group;unsigned who;};
constexpr int Few=4,Union=Few*Ids;
__global__ void gatherIds(const int* ids,const int* counts,unsigned* who,int groups,int rows){
 const int row=blockIdx.x;if(row>=rows)return;who+=size_t(row/32)*groups;ids+=size_t(row)*Ids;const int n=counts[row];
 for(int k=threadIdx.x;k<n;k+=blockDim.x)atomicOr(who+ids[k],1u<<(row&31));
}
__global__ void unite(const unsigned* who,int groups,int used,Seen* out,int* n,int lists){ // ascending; one block per list
 const int list=blockIdx.x,shift=list%(32/Few)*Few;if(list>=lists)return;const unsigned mask=(1u<<Few)-1;
 const int T=512,i=threadIdx.x,per=(used+T-1)/T,a=min(used,i*per),b=min(used,a+per);who+=size_t(list/(32/Few))*groups;out+=size_t(list)*Union;
 __shared__ int sums[T/32];int c=0;for(int g=a;g<b;g++)c+=((who[g]>>shift)&mask)!=0;
 int before=c;for(int k=1;k<32;k*=2){int o=__shfl_up_sync(~0u,before,k);if((i&31)>=k)before+=o;}
 if((i&31)==31)sums[i/32]=before;__syncthreads();
 if(!i){int s=0;for(int k=0;k<T/32;k++){int x=sums[k];sums[k]=s;s+=x;}n[list]=s;}__syncthreads();
 int o=sums[i/32]+before-c;for(int g=a;g<b;g++)if(const unsigned w=(who[g]>>shift)&mask)out[o++]={g,w};
}
// Four int8 times an fp16 factor, rounded once, without the card's slow number
// conversions: between 1024 and 2048 an fp16 steps by 1, so the bits of 1536
// plus an integer are that sum.
DEVICE void bytesToHalf(unsigned b,half2 f,half2* out){
 b^=0x80808080u;const unsigned v[2]={__byte_perm(b,0,0x4140)+0x65806580u,__byte_perm(b,0,0x4342)+0x65806580u};
 #pragma unroll
 for(int k=0;k<2;k++){half2 h;memcpy(&h,v+k,4);out[k]=__hmul2(__hsub2(h,__floats2half2_rn(1536.f,1536.f)),f);}
}
__global__ __launch_bounds__(128,3) void attendMany(const float* q,const Seen* list,const int* counts,const u8* flat,float* y,int from,int rows){
 // query r of the 32: token r>>3, head r&7 of this key/value head
 const int kv=blockIdx.x,first=blockIdx.y*Few,me=threadIdx.x/32,i=threadIdx.x&31,n=counts[blockIdx.y];
 list+=size_t(blockIdx.y)*Union;q+=size_t(first)*8192+4096*kv;y+=size_t(first)*4096+2048*kv;
 // Every 16 x 16 tile lies in one piece: rows 512 bytes apart would all wait for the same memory bank.
 // Cells come in two halves of 128 numbers: below 34 KB of shared memory a core takes three blocks, not two.
 __shared__ __align__(16) half Q[16][32][16],C[8][33][16];__shared__ __align__(16) float s[32][36];auto P=(half(*)[32][16])s; /* scores are read before weights are written */__shared__ float peak[4][32],fac[32];
 #pragma unroll 4
 for(int k=0;k<16;k++){const int e=threadIdx.x+128*k,row=e>>6;half4 o={};
  if(first+(row>>3)<rows){const float4 f=((const float4*)(q+size_t(row>>3)*8192+(row&7)*512))[e&63];o.x=__float2half(f.x);o.y=__float2half(f.y);o.z=__float2half(f.z);o.w=__float2half(f.w);}
  ((half4*)Q[(e&63)>>2][row])[e&3]=o;}
 typedef wm::fragment<wm::accumulator,16,16,16,float> Acc;Acc c[2][4];float den=0,ref=-INFINITY;
 #pragma unroll
 for(int k=0;k<8;k++)wm::fill_fragment(c[k>>2][k&3],0.f);
 // cells of eight groups as fp16, keys or values
 const u8* src[2];
 auto cells=[&](int part,int h){
  #pragma unroll
  for(int k=0;k<2;k++){const int u=threadIdx.x+128*k,cell=u>>3,w=u&7;uint4 z[2]={};
   if(const u8* r=src[k]){const uint4 raw=((const uint4*)(r+part*2048+kv*1024+(cell&3)*256))[8*h+w];
    const half one=((const half*)(r+4096))[part*32+kv*16+(cell&3)*4+2*h+(w>>2)];const half2 f=__halves2half2(one,one);const unsigned* p=(const unsigned*)&raw;
    #pragma unroll
    for(int j=0;j<4;j++)bytesToHalf(p[j],f,(half2*)z+2*j);}
   ((uint4*)C[w][cell])[0]=z[0];((uint4*)C[w][cell])[1]=z[1];}
 };
 // the sums so far, times a factor per query; `s` is free between the scores of two steps
 auto rescale=[&]{float* tmp=s[8*me];
  #pragma unroll
  for(int k=0;k<8;k++){
   wm::store_matrix_sync(tmp,c[k>>2][k&3],16,wm::mem_row_major);__syncwarp();
   #pragma unroll
   for(int j=0;j<8;j++){const int e=8*i+j;tmp[e]*=fac[16*(me&1)+(e>>4)];}
   __syncwarp();wm::load_matrix_sync(c[k>>2][k&3],tmp,16,wm::mem_row_major);__syncwarp();
  }
 };
 for(int e=0;e<n;e+=8){
  // A lane reads four parts of the same record. Validate the tail once.
  #pragma unroll
  for(int k=0;k<2;k++){
   int cell=(threadIdx.x>>3)+16*k,at=e+(cell>>2);
   src[k]=at<n&&4*list[at].group+(cell&3)<from+rows?flat+size_t(list[at].group)*Rec:nullptr;
  }
  {Acc a;wm::fill_fragment(a,0.f);
   #pragma unroll
   for(int h=0;h<2;h++){
   cells(0,h);__syncthreads();
   #pragma unroll
   for(int k=0;k<8;k++){wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> A;wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> B;
    wm::load_matrix_sync(A,Q[8*h+k][16*(me&1)],16);wm::load_matrix_sync(B,C[k][16*(me>>1)],16);wm::mma_sync(a,A,B,a);}
   __syncthreads();}
   // Lanes read consecutive queries for one cell during softmax.
   wm::store_matrix_sync(s[16*(me>>1)]+16*(me&1),a,36,wm::mem_col_major);}
  __syncthreads();
  float v[8],m=-INFINITY; // lane = query, warp = two of the eight groups
  #pragma unroll
  for(int k=0;k<8;k++){const int cell=8*me+k,at=e+(cell>>2);v[k]=-INFINITY;
   if(at<n){const Seen g=list[at];if((g.who>>(i>>3))&1&&4*g.group+(cell&3)<=from+first+(i>>3))v[k]=s[cell][i]*.0625f;}
   m=fmaxf(m,v[k]);}
  peak[me][i]=m;cells(1,0);__syncthreads();
  m=fmaxf(fmaxf(peak[0][i],peak[1][i]),fmaxf(peak[2][i],peak[3][i]));
  // e^x stays inside fp16 while the peak is less than 10 above the reference
  float f=1;const bool up=m>ref+10||(ref==-INFINITY&&m>ref);if(up){f=ref==-INFINITY?1:__expf(ref-m);ref=m;den*=f;}
  if(!me)fac[i]=f;const int turn=__syncthreads_or(up&&f!=1);
  if(turn){rescale();__syncthreads();} // the weights go to the same scratch memory
  uint4 probs;
  #pragma unroll
  for(int k=0;k<8;k++){const float z=v[k]==-INFINITY?0:__expf(v[k]-ref);const half o=__float2half(z);((half*)&probs)[k]=o;den+=__half2float(o);}
  ((uint4*)P[me>>1][i])[me&1]=probs;
  __syncthreads();
  #pragma unroll
  for(int h=0;h<2;h++){
  if(h){cells(1,1);__syncthreads();}
  #pragma unroll
  for(int k=0;k<32;k+=16){wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> A;wm::load_matrix_sync(A,P[k>>4][16*(me&1)],16);
   #pragma unroll
   for(int j=0;j<4;j++){wm::fragment<wm::matrix_b,16,16,16,half,wm::row_major> B;wm::load_matrix_sync(B,C[4*(me>>1)+j][k],16);wm::mma_sync(c[h][j],A,B,c[h][j]);}
  }
  __syncthreads();}
 }
 peak[me][i]=den;__syncthreads();
 if(!me)fac[i]=1/(peak[0][i]+peak[1][i]+peak[2][i]+peak[3][i]);__syncthreads();
 float* tmp=s[8*me];
 #pragma unroll
 for(int k=0;k<8;k++){
  wm::store_matrix_sync(tmp,c[k>>2][k&3],16,wm::mem_row_major);__syncwarp();
  #pragma unroll
  for(int j=0;j<8;j++){const int e=8*i+j,row=16*(me&1)+(e>>4),ch=128*(k>>2)+64*(me>>1)+16*(k&3)+(e&15);if(first+(row>>3)<rows)y[size_t(row>>3)*4096+(row&7)*256+ch]=tmp[e]*fac[row]*sigmoid(q[size_t(row>>3)*8192+(row&7)*512+256+ch]);}
  __syncwarp();
 }
}
// ---- hyper-connection reads for a prompt
// Adds the block before (y != null) and writes the normalized streams as fp16.
__global__ void turnMany(float* r,const float* y,const float* inj,const float* gamma,half* out){
 const int c=blockIdx.x,t=blockIdx.y,i=threadIdx.x;r+=size_t(t)*8192+c*2048;gamma+=c*2048;out+=size_t(t)*8192+c*2048;
 const float w=y?2*sigmoid(inj[4*t+c]*.25f):0;float v[8],acc=0;if(y)y+=size_t(t)*2048;
 #pragma unroll
 for(int k=0;k<2;k++){float4 a=((const float4*)r)[256*k+i];if(y){const float4 b=((const float4*)y)[256*k+i];a.x=fmaf(b.x,w,a.x);a.y=fmaf(b.y,w,a.y);a.z=fmaf(b.z,w,a.z);a.w=fmaf(b.w,w,a.w);((float4*)r)[256*k+i]=a;}
  v[4*k]=a.x;v[4*k+1]=a.y;v[4*k+2]=a.z;v[4*k+3]=a.w;}
 #pragma unroll
 for(int k=0;k<8;k++)acc=fmaf(v[k],v[k],acc);
 const float f=rsqrtf(sum(acc)/2048+1e-6f);
 #pragma unroll
 for(int k=0;k<2;k++){const float4 g=((const float4*)gamma)[256*k+i];half4 o;o.x=__float2half(v[4*k]*f*g.x);o.y=__float2half(v[4*k+1]*f*g.y);o.z=__float2half(v[4*k+2]*f*g.z);o.w=__float2half(v[4*k+3]*f*g.w);((half4*)out)[256*k+i]=o;}
}
__global__ void injectMany(const half* w,const half* x,float* y){ // 4 rows of 8192, one block per token
 const int row=threadIdx.x/32,i=threadIdx.x&31;w+=row*8192;x+=size_t(blockIdx.x)*8192;float a=0;
 for(int k=i;k<1024;k+=32){const uint4 p=((const uint4*)w)[k],q=((const uint4*)x)[k];const half *b=(const half*)&p,*c=(const half*)&q;
  #pragma unroll
  for(int j=0;j<8;j++)a=fmaf(__half2float(b[j]),__half2float(c[j]),a);}
 a=warp(a);if(!i)y[4*blockIdx.x+row]=a;
}
// The first matrix has 256 long rows: a quarter of the columns per block keeps the card full.
constexpr int Quarter=2048;
__global__ void downMany(const half* w,const half* x,float* part,float mul,int n){
 const int row=blockIdx.x*64,t=blockIdx.y*64,z=blockIdx.z,me=threadIdx.x/32,xr=min(64,n-t);
 __shared__ __align__(16) Panel W,X;Sums c[2][2];clear(c);w+=size_t(row)*8192+z*Quarter;x+=size_t(t)*8192+z*Quarter;part+=size_t(z)*((n+15)&~15)*256; // stores are 16 tokens wide: a quarter ends on a full 16
 #pragma unroll 3
 for(int k=0;k<Quarter/32+Stages-1;k++){
  if(k>=Stages-1){const int now=(k-(Stages-1))%Stages;__pipeline_wait_prior(Stages-2);__syncthreads();product(c,W.v[now],X.v[now],64,xr);}
  if(k<Quarter/32){fill(W.v[k%Stages],w+32*k,8192,64);fill(X.v[k%Stages],x+32*k,8192,xr);}
  __pipeline_commit();
 }
 #pragma unroll
 for(int r=0;r<2;r++)
  #pragma unroll
  for(int j=0;j<2;j++){const int y=32*(me&1)+16*r,q=32*(me>>1)+16*j;if(q>=xr)continue;
   #pragma unroll
   for(int k=0;k<8;k++)c[r][j].x[k]*=mul;
   wm::store_matrix_sync(part+size_t(t+q)*256+row+y,c[r][j],256,wm::mem_col_major);}
}
__global__ void lowMany(const float* part,half* lo,int n){
 const size_t k=size_t(blockIdx.x)*256+threadIdx.x,m=size_t((n+15)&~15)*256;lo[k]=__float2half(silu((part[k]+part[m+k]+part[2*m+k]+part[3*m+k])*.25f));
}
// Second matrix and the mean of the gated streams in one go: a block owns 16
// outputs with all four streams of 64 tokens.
template<int Pad=0> __global__ void upMany(const half* w,const half* lo,const half* xn,float* x,half* hx,float mul,int n){
 const int o0=blockIdx.x*16,t=blockIdx.y*64,me=threadIdx.x/32,i=threadIdx.x,xr=min(64,n-t);
 __shared__ __align__(16) float g[64][68];auto A=(half(*)[64+Pad][16])g,B=A+4;
 static_assert(8*(64+Pad)*16*sizeof(half)<=sizeof(g),"input tiles must fit product scratch");
 Sums c[2][2];clear(c);lo+=size_t(t)*256;
 for(int k=0;k<256;k+=64){
  #pragma unroll
  for(int q=0;q<4;q++){const int e=i+128*q,r=e>>3;((uint4*)A[(e&7)>>1][r])[e&1]=((const uint4*)(w+size_t((r>>4)*2048+o0+(r&15))*256+k))[e&7];((uint4*)B[(e&7)>>1][r])[e&1]=((const uint4*)(lo+size_t(min(r,xr-1))*256+k))[e&7];}
  __syncthreads();
  #pragma unroll
  for(int s=0;s<4;s++){wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a[2];wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b[2];
   #pragma unroll
   for(int j=0;j<2;j++){wm::load_matrix_sync(a[j],A[s][32*(me&1)+16*j],16);wm::load_matrix_sync(b[j],B[s][32*(me>>1)+16*j],16);}
   #pragma unroll
   for(int m=0;m<4;m++)wm::mma_sync(c[m>>1][m&1],a[m>>1],b[m&1],c[m>>1][m&1]);}
  __syncthreads();
 }
 #pragma unroll
 for(int m=0;m<4;m++)wm::store_matrix_sync(g[32*(me&1)+16*(m>>1)]+32*(me>>1)+16*(m&1),c[m>>1][m&1],68,wm::mem_row_major);
 __syncthreads();
 #pragma unroll
 for(int q=0;q<2;q++){const int e=i+128*q,z=e>>2,o=(e&3)*4;if(z>=xr)continue;float v[4]={};
  #pragma unroll
  for(int s=0;s<4;s++){const half4 p=*(const half4*)(xn+size_t(t+z)*8192+s*2048+o0+o);const float f[4]={__half2float(p.x),__half2float(p.y),__half2float(p.z),__half2float(p.w)};
   #pragma unroll
   for(int j=0;j<4;j++)v[j]=fmaf(f[j],sigmoid(g[16*s+o+j][z]*mul),v[j]);}
  *(float4*)(x+size_t(t+z)*2048+o0+o)=make_float4(v[0]*.25f,v[1]*.25f,v[2]*.25f,v[3]*.25f);
  half4 h;h.x=__float2half(v[0]*.25f);h.y=__float2half(v[1]*.25f);h.z=__float2half(v[2]*.25f);h.w=__float2half(v[3]*.25f);*(half4*)(hx+size_t(t+z)*2048+o0+o)=h;}
}
}
