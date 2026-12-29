#pragma once
#include "qsa.cuh"
namespace hyper {
__global__ void norm(const float* x,const float* gamma,float* y,int cols,int stride,int repeat){
 int row=blockIdx.x; x+=row*stride;y+=row*stride;
 float acc=0;
 for(int i=threadIdx.x;i<cols;i+=blockDim.x)acc=fmaf(x[i],x[i],acc);
 float inv=rsqrtf(sum(acc)/cols+1e-6f);
 for(int i=threadIdx.x;i<cols;i+=blockDim.x)y[i]=x[i]*inv*gamma[i+(row%repeat)*cols];
}
__global__ void start(float* r,const uint16_t* embedding){
 int i=blockIdx.x*256+threadIdx.x;
 r[i]=__uint_as_float(unsigned(embedding[i/8192*2048+i%2048])<<16);
}
__global__ void look(float* r,const float* rows){ // a picture's rows take the place of words
 const int i=blockIdx.x*256+threadIdx.x;r[i]=rows[i/8192*2048+i%2048];
}
__global__ void pleRows(const u8* raw,float* out){
 const int i=blockIdx.x*256+threadIdx.x,b=i/32;const u8* p=raw+b*34;
 out[i]=fp(p)*((const signed char*)p)[2+(i&31)];
}
__global__ void low(float* x){int i=blockIdx.x*256+threadIdx.x;x[i]=silu(x[i]*.25f);}
__global__ void mix(float* x,const float* gate,float* out){
 x+=blockIdx.y*8192;gate+=blockIdx.y*8192;out+=blockIdx.y*2048;
 int i=blockIdx.x*256+threadIdx.x;float acc=0;
 #pragma unroll
 for(int c=0;c<4;c++){int j=c*2048+i;acc+=x[j]*sigmoid(gate[j]);}
 out[i]=acc*.25f;
}
__global__ void inject(float* r,const float* x,const float* weight){
 int i=blockIdx.x*256+threadIdx.x;
 r[i]+=x[i/8192*2048+i%2048]*2*sigmoid(weight[i/2048]*.25f);
}
// Adds a block's output to the four streams and normalizes them for the next
// read in the same pass.
__global__ void turn(float* r,const float* y,const float* weight,const float* gamma,float* xn){
 const int c=blockIdx.x,i=threadIdx.x;const float w=2*sigmoid(weight[4*blockIdx.y+c]*.25f);float v[8],acc=0;
 const int t=blockIdx.y;r+=t*8192+c*2048;gamma+=c*2048;xn+=t*8192+c*2048;y+=t*2048;
 #pragma unroll
 for(int k=0;k<8;k++){int j=k*256+i;v[k]=fmaf(y[j],w,r[j]);r[j]=v[k];acc=fmaf(v[k],v[k],acc);}
 const float inv=rsqrtf(sum(acc)/2048+1e-6f);
 #pragma unroll
 for(int k=0;k<8;k++){int j=k*256+i;xn[j]=v[k]*inv*gamma[j];}
}
__global__ void pleApply(const float* key,const float* query,const float* value,float* gated){
 key+=blockIdx.y*8192;query+=blockIdx.y*8192;value+=blockIdx.y*2048;gated+=blockIdx.y*8192;
 int h=blockIdx.x;float acc=0;
 for(int j=threadIdx.x;j<2048;j+=256){
  int i=h*2048+j;acc=fmaf(key[i],query[i],acc);
 }
 float s=sum(acc)*.0220970869f;
 float weight=sigmoid(copysignf(sqrtf(fmaxf(fabsf(s),1e-6f)),s));
 for(int j=threadIdx.x;j<2048;j+=256)gated[h*2048+j]=value[j]*weight;
}
constexpr int PleRing=32; // rows of history; a window may overwrite only what no later one reads
__global__ void windowPle(float* r,float* history,const float* normalized,const float* gated,const half* w,const Step* step){
 const int t=blockIdx.y,pos=step->pos+t,i=blockIdx.x*256+threadIdx.x;float s=0;
 #pragma unroll
 for(int k=0;k<4;k++)s=fmaf(t>=3*(3-k)?normalized[(t-3*(3-k))*8192+i]:history[((pos-9+3*k+PleRing)%PleRing)*8192+i],__half2float(w[4*i+k]),s);
 history[(pos%PleRing)*8192+i]=normalized[t*8192+i];r[8192*t+i]+=gated[8192*t+i]+silu(s);
}
struct Selection{int id[8];float scale[8];};
__global__ void topEight(const float* logits,Selection* out,int* host){
 logits+=blockIdx.x*256;out+=blockIdx.x;if(host)host+=blockIdx.x*8;
 int i=threadIdx.x;float v=logits[i];
 __shared__ u64 winners[8];
 for(int k=0;k<8;k++){
  unsigned key=__float_as_uint(v);key^=(key&0x80000000)?0xffffffffu:0x80000000u;
  unsigned long long a=(static_cast<unsigned long long>(key)<<32)|(255-i);
  for(int j=16;j;j/=2)a=max(a,__shfl_xor_sync(0xffffffff,a,j));
  if(!(i&31))winners[i/32]=a;
  __syncthreads();
  if(i==0){
   u64 best=0;for(int j=0;j<8;j++)if(winners[j]>best)best=winners[j];
   out->id[k]=255-int(u32(best));
  }
  __syncthreads();
  if(i==out->id[k])v=-INFINITY;
 }
 if(i<8){
  float val=__expf(logits[out->id[i]]-logits[out->id[0]]);
  for(int j=4;j;j/=2)val+=__shfl_xor_sync(255,val,j);
  out->scale[i]=__expf(logits[out->id[i]]-logits[out->id[0]])/val;
  if(host)host[i]=out->id[i];
 }
}
struct __align__(8) QRow{int words[64];float scale;};
__global__ void quantize(const float* x,QRow* out){
 int b=blockIdx.x,i=threadIdx.x;
 float4 a=((const float4*)x)[64*b+i];
 float m=fmaxf(fmaxf(fabsf(a.x),fabsf(a.y)),fmaxf(fabsf(a.z),fabsf(a.w)));
 for(int j=16;j;j/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
 __shared__ float halves[2];if(!(i&31))halves[i>>5]=m;__syncthreads();
 m=fmaxf(halves[0],halves[1]);float mult=m>0?127.f/m:0;
 unsigned packed=0;
 #pragma unroll
 for(int j=0;j<4;j++)packed|=unsigned(__float2int_rn(((float*)&a)[j]*mult)&255)<<(8*j);
 out[b].words[i]=packed;if(!i)out[b].scale=m/127.f;
}
struct Expert{const u8 *gate,*up,*down;};
// Chosen experts that live in RAM cross PCIe first. `place` gives each one that
// no earlier token of the window brings a slot of the stage: the first Own of a
// layer get slots of their own, which stay untouched until the window after the
// next, so that they can move in from there. The rest share the slots at the end.
constexpr int Own=2;
DEVICE __host__ int stageSlot(int half,int layer,int k){return k<Own?(half*40+layer)*Own+k:80*Own+k;}
constexpr int StageSlots=80*Own+8*W;
struct __align__(16) Late{int n,list[8*W];u8 is[8*W];}; // places whose expert is on its way from RAM
__global__ void place(const Expert* list,const Selection* sel,Expert* where,int* slot,Late* late,u8* stage,int bytes,int gu,int layer,int n,const Step* step){
 const int e=threadIdx.x;__shared__ int fresh[8*W],away[8*W];int first=-1,x=0;Expert a{};
 fresh[e]=0;
 if(e<n){
  const int id=sel[e/8].id[e&7];a=list[id];
  if(size_t(a.gate)&1){first=e;for(int k=e/8*8-1;k>=0;k--)if(sel[k/8].id[k&7]==id)first=k;fresh[e]=first==e;}
 }
 away[e]=first>=0;__syncthreads();
 int before=0;for(int k=0;k<e;k++)before+=away[k];
 if(first>=0)late->list[before]=e;if(e==8*W-1)late->n=before+away[e];
 if(e>=n)return;late->is[e]=first>=0;
 if(first>=0){for(int k=0;k<first;k++)x+=fresh[k];x=stageSlot(step->floor,layer,x);u8* to=stage+size_t(x)*bytes;where[e]={to,to+gu,to+2*gu};}else where[e]=a;
 slot[e]=first==e?x:-1;
}
// All blocks take one expert after the other: with more reads under way at once
// PCIe drops from 24 to 11 GB/s (tests/pcie.cu). Few blocks: more reads than PCIe
// needs hold up the kernels that run beside this one.
__global__ void pull(const Expert* list,const Selection* sel,const int* slot,u8* stage,int bytes,int count,int n){
 for(int e=0;e<n;e++)if(slot[e]>=0){
  const uint4* a=(const uint4*)(list[sel[e/8].id[e&7]].gate-1);uint4* b=(uint4*)(stage+size_t(slot[e])*bytes);
  for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<count;k+=gridDim.x*blockDim.x)b[k]=a[k];
 }
}
// An expert from the stage and one from its layer's place on the card change places.
struct Swap{u8 *a,*b;};struct Entry{int at;Expert e;};
__global__ void exchange(const Swap* list,const int* count){
 const Swap s=list[blockIdx.x];const int n=count[blockIdx.x];uint4 *a=(uint4*)s.a,*b=(uint4*)s.b;
 for(int k=blockIdx.y*blockDim.x+threadIdx.x;k<n;k+=gridDim.y*blockDim.x){uint4 x=a[k];a[k]=b[k];b[k]=x;}
}
__global__ void retable(Expert* table,const Entry* list,int n){for(int k=blockIdx.x*32+threadIdx.x;k<n;k+=gridDim.x*32)table[list[k].at]=list[k].e;}
// The card is held up by integer arithmetic here, not by its memory: `decode`
// takes about 100 instructions per eight weights. So one kernel per format, and
// signs without changing the pattern bytes: with m = -1 where a sign is set,
// (g ^ m) - m is g with its sign, and its sum with x is two dot products.
DEVICE unsigned pair(const u8* p){return *(const unsigned short*)p;} // units of weights have even sizes and places
DEVICE unsigned pair2(const u8* p){return pair(p)|(pair(p+2)<<16);}
struct Coded{unsigned lo,hi;int sign;float scale;};
template<int Type> DEVICE Coded coded(const u8* p,int i,const Tables& table){
 const int g=i>>2,l=i&3;float scale=__half2float(__ushort_as_half(pair(p)));p+=2;
 if constexpr(Type==16||Type==18){
  const unsigned aux=pair2(p+(Type==16?8*g+4:64+4*g));const int sign=parity((aux>>(7*l))&127);scale*=((aux>>28)+.5f)*(Type==16?.25f:.5f);
  if constexpr(Type==16){const uint2 q=((const uint2*)table.a)[p[8*g+l]];return {q.x,q.y,sign,scale};}
  else{const int q=pair(p+2*i);return {table.d[q&255],table.d[q>>8],sign,scale};}
 }else if constexpr(Type==17){
  const int q=pair(p+2*i);const uint2 v=((const uint2*)table.b)[q&511];return {v.x,v.y,parity(q>>9),scale*((.5f+nib(p[64+g],l/2))*.25f)};
 }else if constexpr(Type==22){
  const uint2 v=((const uint2*)table.c)[p[i]|(((p[64+g]>>(2*l))&3)<<8)];return {v.x,v.y,p[32+i],scale*((.5f+nib(p[72+g],l/2))*.25f)};
 }else{
  const int q=pair(p+2*i),bits=p[64+g]>>(2*l);return {table.e[(q&255)|((bits&1)<<8)],table.e[(q>>8)|((bits&2)<<7)],p[72+i],scale*(1+2*nib(p[104+g/2],g))};
 }
}
DEVICE unsigned spread(unsigned bits){return ((bits*0x204081u)&0x01010101u)*255u;} // four bits -> four bytes of 0 or -1
template<bool Down,int Type> DEVICE void iqRow(int e,const Expert* where,const QRow* x,float* out,const Tables& table){
 constexpr int bytes=Type==16?66:Type==17?74:Type==18?98:Type==21?110:Type==22?82:56,blocks=Down?2:8;
 const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;const Expert expert=where[e];
 const u8* w=(Down?expert.down:row<512?expert.gate:expert.up)+(Down?row:row&511)*blocks*bytes;x+=Down?2*e:e/8*8;float val=0;
 for(int k=0;k<blocks;k++){
  const int2 v=((const int2*)x[k].words)[lane];int sum;float scale;
  if constexpr(Type==29){const auto a=decode(w+k*bytes,Type,lane,table);sum=dot4(a.hi,v.y,dot4(a.lo,v.x,0));scale=a.scale;}
  else{const Coded a=coded<Type>(w+k*bytes,lane,table);const unsigned m=spread(a.sign&15),n=spread((a.sign>>4)&15);
   sum=dot4(a.hi^n,v.y,dot4(a.lo^m,v.x,0))-dot4(n,v.y,dot4(m,v.x,0));scale=a.scale;}
  val+=float(sum)*(scale*x[k].scale);
 }
 val=warp(val);
 if(!lane)out[e*(Down?2048:1024)+row]=val;
}
// All experts, those already on the card, or those that had to come from RAM.
enum Which{All,Here,Fetched};constexpr int LateGrid=4;
template<bool Down,int Type,int P> __global__ void iqDot(const Expert* where,const QRow* x,float* out,Tables table,const Late* late){
 if constexpr(P==Fetched){for(int k=blockIdx.y;k<late->n;k+=LateGrid)iqRow<Down,Type>(late->list[k],where,x,out,table);}
 else{if constexpr(P==Here)if(late->is[blockIdx.y])return;iqRow<Down,Type>(blockIdx.y,where,x,out,table);}
}
template<bool Down,int P=All> void launchIq(const Expert* where,const QRow* x,float* out,const Tables& t,int type,int n,cudaStream_t st,const Late* late=nullptr){
 const dim3 grid(Down?512:256,P==Fetched?LateGrid:n);
 switch(type){
 case 16:iqDot<Down,16,P><<<grid,128,0,st>>>(where,x,out,t,late);break;case 17:iqDot<Down,17,P><<<grid,128,0,st>>>(where,x,out,t,late);break;
 case 18:iqDot<Down,18,P><<<grid,128,0,st>>>(where,x,out,t,late);break;case 21:iqDot<Down,21,P><<<grid,128,0,st>>>(where,x,out,t,late);break;
 case 22:iqDot<Down,22,P><<<grid,128,0,st>>>(where,x,out,t,late);break;default:iqDot<Down,29,P><<<grid,128,0,st>>>(where,x,out,t,late);
 }
}
__global__ void activate(float* dst,const float* gate,const float* up){
 int i=blockIdx.x*256+threadIdx.x;dst[i]=silu(gate[i])*up[i];
}
__global__ void expertAct(const float* in,float* dst){
 int i=blockIdx.x*256+threadIdx.x;int j=(i/512)*1024+(i&511);
 dst[i]=silu(in[j])*in[j+512];
}
__global__ void combine(const float* routed,const Selection* sel,float* shared,const float* scale){
 routed+=blockIdx.y*16384;sel+=blockIdx.y;shared+=blockIdx.y*2048;scale+=blockIdx.y;
 int i=blockIdx.x*256+threadIdx.x;float x=shared[i]*sigmoid(*scale);
 #pragma unroll
 for(int k=0;k<8;k++)x=fmaf(sel->scale[k],routed[2048*k+i],x);
 shared[i]=x;
}

// Largest logit, lowest id on a tie, and a flag for NaN or infinity.
struct Best{float v;int id;};
__global__ void bestPart(const float* x,Best* out,int n,int plain,int jump){ // ids from `plain` on are `jump` higher
 x+=size_t(blockIdx.y)*n;out+=blockIdx.y*256;
 const int i=threadIdx.x;float best=-INFINITY;int at=INT_MAX,bad=0;
 for(int k=blockIdx.x*blockDim.x+i;k<n;k+=gridDim.x*blockDim.x){float v=x[k];bad|=!isfinite(v);if(v>best){best=v;at=k<plain?k:k+jump;}}
 for(int s=16;s;s/=2){float v=__shfl_xor_sync(~0u,best,s);int a=__shfl_xor_sync(~0u,at,s);bad|=__shfl_xor_sync(~0u,bad,s);if(v>best||(v==best&&a<at)){best=v;at=a;}}
 if(!(i&31))out[blockIdx.x*(blockDim.x/32)+i/32]={best,bad?-1:at};
}
__global__ void bestAll(const Best* part,int n,int* out){
 part+=blockIdx.x*256;out+=blockIdx.x;
 const int i=threadIdx.x;float best=-INFINITY;int at=INT_MAX,bad=0;
 for(int k=i;k<n;k+=32){Best b=part[k];bad|=b.id<0;if(b.v>best||(b.v==best&&b.id<at)){best=b.v;at=b.id;}}
 for(int s=16;s;s/=2){float v=__shfl_xor_sync(~0u,best,s);int a=__shfl_xor_sync(~0u,at,s);bad|=__shfl_xor_sync(~0u,bad,s);if(v>best||(v==best&&a<at)){best=v;at=a;}}
 if(!i)*out=bad?-1:at;
}
}
