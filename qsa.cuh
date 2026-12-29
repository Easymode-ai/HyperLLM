#pragma once
#include "dense.cuh"
namespace hyper {
// Sparse attention for long contexts.
// Keys and values are int8 and live in records of four positions ("groups"):
//   K [kv head 2][cell 4][256] | V, same | fp16 scales [K,V][2][4][4]
// The complete history stays in pinned RAM. VRAM holds either a flat copy
// (prompts) or a cache of 4096 records per layer (writing).
// Up to 4096 positions every one is attended. Beyond that a query reads
//   - the model's own choice: its indexer's best 512 groups and the open one
//   - Quest: the first page, the two pages of 256 positions whose per-channel
//     key range allows the largest logit, and the most recent 768 positions.
constexpr int Rec=4224,Dense=4096,Page=256,Pick=512,Ids=1024,Slots=4096,Seg=1024,Recent=768;
// Reserve enough slots even if every query picks a different set. A batch
// remains pinned at a single epoch until attend has consumed all its rows.
constexpr int CacheRows=Slots/Ids;
static_assert(CacheRows>0 && Dense/4<=Ids && Pick+3*(Page/4)+Recent/4+1<=Ids);
constexpr int Raw=512; // ring of raw indexer keys
struct Host{u8* const* seg;int layer;};
DEVICE u8* hostRec(const Host& h,int g){return h.seg[g>>10]+(size_t(h.layer)*Seg+(g&1023))*Rec;}
struct Step{int pos,epoch,keep,floor;}; // keep: tokens of the last window that turned out right
struct Cache{int* map;int* owner;int* stamp;u8* data;int* miss;}; // miss[0]=count, then (group,slot)
DEVICE const u8* record(const u8* flat,const int* map,int g){return flat+size_t(map?map[g]:g)*Rec;}

// Where a token stands for the rotation. Text counts on; the tokens of a picture
// share one time and have a row and a column, and the text behind it goes on after
// the longer side. Channel i of 32 turns by time, row or column in turn (11/11/10).
struct Spot{int t,h,w;};struct Bend{int end,shift;};struct Spots{const Bend* bend;const Spot* spot;}; // spots are listed up to the end of the last picture
DEVICE float spotOf(const Spots& s,int pos,int i){
 if(pos>=s.bend->end)return float(pos-s.bend->shift);const Spot p=s.spot[pos];return float(i%3==1?p.h:i%3==2&&i<30?p.w:p.t);
}
__global__ void rope(float* q,float* key,float* idx,const Step* step,int from,Spots spots){
 const int pos=(step?step->pos:from)+blockIdx.y,h=blockIdx.x*4+threadIdx.x/32,i=threadIdx.x&31;
 if(h>=22)return;
 float* x=h<16?q+blockIdx.y*8192+512*h:h<18?key+blockIdx.y*512+256*(h-16):idx+blockIdx.y*512+128*(h-18);
 float c,s;__sincosf(spotOf(spots,pos,i)*__expf(-.503690489f*i),&s,&c);
 float a=x[i],b=x[i+32];x[i]=a*c-b*s;x[i+32]=a*s+b*c;
}
// Quantize one position. In flat mode the VRAM copy is written as well.
__global__ void store(const float* key,const float* value,Host host,const Step* step,int from,u8* flat,const int* map){
 const int pos=(step?step->pos:from)+blockIdx.y,g=pos>>2,c=pos&3,kv=blockIdx.x&1,isv=blockIdx.x>>1,t=threadIdx.x;
 const float* x=(isv?value:key)+blockIdx.y*512+256*kv;
 float4 v=((const float4*)x)[t];
 float m=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
 // 64 threads, 4 values each: a scale belongs to 16 neighbouring threads
 for(int j=8;j;j/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
 half scale=__float2half(m/127.f);float s=__half2float(scale);
 if(s*127.f<m){scale=__ushort_as_half(__half_as_ushort(scale)+1);s=__half2float(scale);}
 float inv=s>0?1.f/s:0;unsigned w=0;
 #pragma unroll
 for(int j=0;j<4;j++)w|=unsigned(max(-127,min(127,__float2int_rn(((float*)&v)[j]*inv)))&255)<<(8*j);
 auto put=[&](u8* r){
  ((unsigned*)(r+isv*2048+kv*1024+c*256))[t]=w;
  if(!(t&15))((half*)(r+4096))[isv*32+kv*16+c*4+t/16]=scale;
 };
 put(hostRec(host,g));
 if(flat){int s=map?map[g]:g;if(s>=0)put(flat+size_t(s)*Rec);}
}
// Raw indexer keys go through a small ring. A completed group is averaged,
// normalized and rotated at its first position.
__global__ void keepRaw(const float* x,float* ring,const Step* step,int from){
 const int pos=(step?step->pos:from)+blockIdx.x;
 ring[(pos&(Raw-1))*128+threadIdx.x]=x[blockIdx.x*128+threadIdx.x];
}
__global__ void pool_(const float* ring,const float* gamma,half* out,const Step* step,int first,int n,Spots spots){
 int g=first+blockIdx.x;
 if(step){g=(step->pos+n)/4-1-blockIdx.x;if(g<step->pos/4)return;}
 const int i=threadIdx.x;float x=0;
 for(int k=0;k<4;k++)x+=ring[((4*g+k)&(Raw-1))*128+i];
 x*=.25f;x*=rsqrtf(sum(x*x)/128+1e-6f)*gamma[i];
 __shared__ float y[128];y[i]=x;__syncthreads();
 if(i<64){
  int j=i&31;float c,s;__sincosf(spotOf(spots,4*g,j)*__expf(-.503690489f*j),&s,&c);
  x=i<32?y[j]*c-y[j+32]*s:y[j]*s+y[j+32]*c;
 }
 out[size_t(g)*128+i]=__float2half(x);
}
// Per-channel key range of a finished page, read back from the stored int8
// keys so it always describes exactly what attention will multiply.
__global__ void bounds(Host host,const u8* flat,half* lo,half* hi,const Step* step,int first,int n=1){
 int page=first+blockIdx.x;
 if(step){page=(step->pos+n)/Page-1;if(page<step->pos/Page)return;}
 const int kv=blockIdx.y,i=threadIdx.x;float a=INFINITY,b=-INFINITY;
 for(int g=page*(Page/4);g<(page+1)*(Page/4);g++){
  const u8* r=flat?flat+size_t(g)*Rec:hostRec(host,g);
  #pragma unroll
  for(int c=0;c<4;c++){
   float v=((const signed char*)r)[kv*1024+c*256+i]*__half2float(((const half*)(r+4096))[kv*16+c*4+i/64]);
   a=fminf(a,v);b=fmaxf(b,v);
  }
 }
 // round outwards so that the bound stays a bound
 half l=__float2half_rd(a),h=__float2half_ru(b);
 lo[size_t(page)*512+kv*256+i]=l;hi[size_t(page)*512+kv*256+i]=h;
}
DEVICE int live(const Step* step,int from,int t){return (step?step->pos:from)+t+1;}
// Indexer score of every finished group: one warp per group for one query ...
__global__ void scoreOne(const float* q,const half* keys,float* out,const Step* step,int stride){
 const int L=step->pos+1+blockIdx.y,n=L/4,i=threadIdx.x&31;
 if(L<=Dense)return;
 q+=blockIdx.y*512;out+=size_t(blockIdx.y)*stride;
 float Q[16];
 #pragma unroll
 for(int h=0;h<4;h++)for(int j=0;j<4;j++)Q[4*h+j]=q[128*h+4*i+j];
 for(int g=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;g<n;g+=gridDim.x*(blockDim.x/32)){
  half4 k=((const half4*)(keys+size_t(g)*128))[i];
  float a=__half2float(k.x),b=__half2float(k.y),c=__half2float(k.z),d=__half2float(k.w),v[4];
  #pragma unroll
  for(int h=0;h<4;h++)v[h]=Q[4*h]*a+Q[4*h+1]*b+Q[4*h+2]*c+Q[4*h+3]*d;
  // reduce-scatter over the heads first, then across the rest of the warp
  bool u=i&2;float x0=(u?v[2]:v[0])+__shfl_xor_sync(~0u,u?v[0]:v[2],2),x1=(u?v[3]:v[1])+__shfl_xor_sync(~0u,u?v[1]:v[3],2);
  u=i&1;float x=(u?x1:x0)+__shfl_xor_sync(~0u,u?x0:x1,1);
  x+=__shfl_xor_sync(~0u,x,4);x+=__shfl_xor_sync(~0u,x,8);x+=__shfl_xor_sync(~0u,x,16);
  x=fmaxf(x,0);x+=__shfl_xor_sync(~0u,x,1);x+=__shfl_xor_sync(~0u,x,2);
  if(!i)out[g]=x;
 }
}
// ... and tensor cores for a prompt: 4 queries x 4 heads against 16 groups.
__global__ void scoreMany(const half* q,const half* keys,float* out,int stride){
 const int g=(blockIdx.x*4+threadIdx.x/32)*16,t=blockIdx.y*4,i=threadIdx.x&31;
 if(g>=stride)return;
 wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a;
 wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b;
 wm::fragment<wm::accumulator,16,16,16,float> c;wm::fill_fragment(c,0.f);
 #pragma unroll
 for(int k=0;k<128;k+=16){
  wm::load_matrix_sync(a,q+t*512+k,128);wm::load_matrix_sync(b,keys+size_t(g)*128+k,128);wm::mma_sync(c,a,b,c);
 }
 __shared__ float m[4][256];float* s=m[threadIdx.x/32];
 wm::store_matrix_sync(s,c,16,wm::mem_row_major);__syncwarp();
 for(int j=0;j<2;j++){
  int e=2*i+j,row=e/16,col=e&15;float x=0;
  for(int h=0;h<4;h++)x+=fmaxf(s[(4*row+h)*16+col],0);
  out[size_t(t+row)*stride+g+col]=x;
 }
}
// Quest: the largest logit any of the 16 heads could reach inside a page.
__global__ void pageScore(const float* q,const half* lo,const half* hi,float* out,const Step* step,int from,int stride){
 const int t=blockIdx.y,L=live(step,from,t),end=(L-Recent)/Page,i=threadIdx.x&31;
 if(L<=Dense)return;
 q+=t*8192;out+=size_t(t)*stride;
 for(int p=1+blockIdx.x*(blockDim.x/32)+threadIdx.x/32;p<end;p+=gridDim.x*(blockDim.x/32)){
  float best=-INFINITY;
  for(int kv=0;kv<2;kv++){
   float v[8]={};
   #pragma unroll 2
   for(int d=0;d<256;d+=128){
    half4 l=((const half4*)(lo+size_t(p)*512+kv*256+d))[i],u=((const half4*)(hi+size_t(p)*512+kv*256+d))[i];
    float a[4]={__half2float(l.x),__half2float(l.y),__half2float(l.z),__half2float(l.w)},b[4]={__half2float(u.x),__half2float(u.y),__half2float(u.z),__half2float(u.w)};
    #pragma unroll
    for(int h=0;h<8;h++){
     float4 x=((const float4*)(q+(kv*8+h)*512+d))[i];
     v[h]=fmaf(x.x,x.x<0?a[0]:b[0],fmaf(x.y,x.y<0?a[1]:b[1],fmaf(x.z,x.z<0?a[2]:b[2],fmaf(x.w,x.w<0?a[3]:b[3],v[h]))));
    }
   }
   #pragma unroll
   for(int n=4;n;n/=2){bool top=i&n;
    #pragma unroll
    for(int k=0;k<n;k++){float x=top?v[k+n]:v[k],y=top?v[k]:v[k+n];v[k]=x+__shfl_xor_sync(~0u,y,n);}
   }
   v[0]+=__shfl_xor_sync(~0u,v[0],8);v[0]+=__shfl_xor_sync(~0u,v[0],16);
   best=fmaxf(best,v[0]);
  }
  for(int n=4;n;n/=2)best=fmaxf(best,__shfl_xor_sync(~0u,best,n));
  if(!i)out[p]=best;
 }
}
// Union of both choices as an ascending list of groups. One block per query.
// Shared memory: histogram, then a bitmap over all groups.
__global__ void choose(const float* score,int stride,const float* pages,int pstride,const Step* step,int from,int* ids,int* counts){
 const int row=blockIdx.x,L=live(step,from,row),T=blockDim.x,i=threadIdx.x,all=(L+3)/4;
 ids+=size_t(row)*Ids;
 if(L<=Dense){for(int g=i;g<all;g+=T)ids[g]=g;if(!i)counts[row]=all;return;}
 score+=size_t(row)*stride;pages+=size_t(row)*pstride;
 extern __shared__ unsigned mem[];
 unsigned* hist=mem;unsigned* bits=mem+256;
 __shared__ unsigned low;__shared__ int need,tie,bin;
 const int n=L/4,words=(all+31)/32;
 for(int k=i;k<words;k+=T)bits[k]=0;
 if(!i){low=0;need=Pick;}
 // radix select of the 512th largest score
 #pragma unroll 1
 for(int pass=0;pass<4;pass++){
  const int shift=pass==0?23:pass==1?15:pass==2?7:0,mask=pass==3?127:255,above=pass==0?31:pass==1?23:pass==2?15:7;
  for(int k=i;k<256;k+=T)hist[k]=0;
  __syncthreads();
  const unsigned want=low;
  for(int g=i;g<n;g+=4*T){
   unsigned key[4];
   #pragma unroll
   for(int k=0;k<4;k++)key[k]=g+k*T<n?__float_as_uint(score[g+k*T]):~0u;
   #pragma unroll
   for(int k=0;k<4;k++)if(key[k]!=~0u&&(key[k]>>above)==(want>>above))atomicAdd(hist+((key[k]>>shift)&mask),1);
  }
  __syncthreads();
  if(!i){int b=mask,left=need;while(b>0&&int(hist[b])<left)left-=hist[b--];need=left;tie=hist[b];low|=unsigned(b)<<shift;}
  __syncthreads();
 }
 const unsigned cut=low;const int take=need;int limit=n;
 if(tie>take){ // equal scores: the lowest groups win
  int lo=0,hi=n;
  while(lo<hi){
   int mid=(lo+hi)/2;if(!i)bin=0;__syncthreads();
   int c=0;for(int g=i;g<=mid;g+=T)c+=__float_as_uint(score[g])==cut;
   if(c)atomicAdd(&bin,c);__syncthreads();
   int m=bin;__syncthreads();
   if(m>=take)hi=mid;else lo=mid+1;
  }
  limit=lo+1;
 }
 for(int g=i;g<n;g+=4*T){
  unsigned key[4];
  #pragma unroll
  for(int k=0;k<4;k++)key[k]=g+k*T<n?__float_as_uint(score[g+k*T]):0;
  #pragma unroll
  for(int k=0;k<4;k++){int e=g+k*T;if(e<n&&(key[k]>cut||(key[k]==cut&&e<limit)))atomicOr(bits+e/32,1u<<(e&31));}
 }
 // two best pages; the lower page wins a tie
 const int end=(L-Recent)/Page;int first=-1,second=-1;
 for(int r=0;r<2;r++){
  float best=-INFINITY;int at=INT_MAX;
  for(int p=1+i;p<end;p+=T)if(p!=first&&(pages[p]>best)){best=pages[p];at=p;}
  float peak=best;for(int k=16;k;k/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,k));
  if(!(i&31))((float*)hist)[i/32]=peak;__syncthreads();
  peak=i/32==0&&(i&31)<T/32?((float*)hist)[i&31]:-INFINITY;for(int k=16;k;k/=2)peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,k));
  __syncthreads();if(!i){((float*)hist)[0]=peak;tie=INT_MAX;}__syncthreads();
  if(at!=INT_MAX&&best==((float*)hist)[0])atomicMin(&tie,at);__syncthreads();
  if(r)second=tie;else first=tie;__syncthreads();
 }
 auto span=[&](int a,int b){for(int w=a/32+i;w*32<b;w+=T){
  int s=max(a-w*32,0),e=min(b-w*32,32);atomicOr(bits+w,(e==32?~0u:(1u<<e)-1)&~((1u<<s)-1));}};
 span(0,Page/4);span((L-Recent)/4,all);
 if(first!=INT_MAX)span(first*(Page/4),(first+1)*(Page/4));
 if(second!=INT_MAX)span(second*(Page/4),(second+1)*(Page/4));
 __syncthreads();
 const int per=(words+T-1)/T,w0=min(words,i*per),w1=min(words,w0+per);
 int c=0;for(int w=w0;w<w1;w++)c+=__popc(bits[w]);
 // prefix over at most 512 threads through the histogram area
 int before=c;for(int k=1;k<32;k*=2){int o=__shfl_up_sync(~0u,before,k);if((i&31)>=k)before+=o;}
 if((i&31)==31)hist[i/32]=before;__syncthreads();
 if(!i){int a=0;for(int k=0;k<T/32;k++){int x=hist[k];hist[k]=a;a+=x;}counts[row]=a;}__syncthreads();
 int o=hist[i/32]+before-c;
 for(int w=w0;w<w1;w++)for(unsigned b=bits[w];b;b&=b-1)ids[o++]=w*32+__ffs(b)-1;
}
// Give every chosen group a VRAM record. Records untouched for longest go first.
__global__ void resolve(const int* ids,const int* counts,Cache c,const Step* step,int batch){
 const int n=counts[0],i=threadIdx.x,now=step->epoch+batch;
 __shared__ int miss[Ids],room[Ids],missing,found;
 if(!i)missing=found=0;__syncthreads();
 for(int k=i;k<n;k+=256){int g=ids[k],s=c.map[g];if(s>=0)c.stamp[s]=now;else miss[atomicAdd(&missing,1)]=g;}
 __syncthreads();
 const int need=missing;if(!i)c.miss[0]=need;
 if(!need)return;
 int young=INT_MAX;
 for(int age=256;;age/=4){ // age 0 accepts everything not used by this very step
  for(int k=i;k<Slots;k+=256){
   int a=now-c.stamp[k];
   if(a>age&&a<=young){int at=atomicAdd(&found,1);if(at<need)room[at]=k;}
  }
  __syncthreads();bool enough=found>=need;__syncthreads();
  if(enough||!age)break;young=age;
 }
 for(int k=i;k<need;k+=256){
  int s=room[k],g=miss[k],old=c.owner[s];
  if(old>=0)c.map[old]=-1;
  c.owner[s]=g;c.map[g]=s;c.stamp[s]=now;c.miss[1+2*k]=g;c.miss[2+2*k]=s;
 }
}
__global__ void fetch(Cache c,Host host){
 for(int k=blockIdx.x;k<c.miss[0];k+=gridDim.x){
  const uint4* a=(const uint4*)hostRec(host,c.miss[1+2*k]);uint4* b=(uint4*)(c.data+size_t(c.miss[2+2*k])*Rec);
  for(int t=threadIdx.x;t<Rec/16;t+=blockDim.x)b[t]=a[t];
 }
}
// Softmax over a share of the chosen groups for eight heads at once. A lane
// owns 8 of the 256 channels. The 32 scores of a group (4 cells x 8 heads) are
// reduce-scattered over the warp and gathered again, which halves the shuffles.
struct Part{float top[8],den[8];float out[2048];};
__global__ void attend(const float* q,const int* ids,const int* counts,const u8* flat,const int* map,Part* part,const Step* step,int from,int warps){
 const int row=blockIdx.y,w=blockIdx.x*4+threadIdx.x/32,kv=w/warps,share=w%warps,i=threadIdx.x&31;
 if(kv>1)return;
 const int pos=(step?step->pos:0)+from+row,n=counts[row];
 q+=row*8192+kv*4096;ids+=size_t(row)*Ids;part+=size_t(row)*2*warps+w;
 float Q[64],out[64],top[8],den[8];
 #pragma unroll
 for(int h=0;h<8;h++){
  float4 a=((const float4*)(q+512*h))[2*i],b=((const float4*)(q+512*h))[2*i+1];
  Q[8*h]=a.x;Q[8*h+1]=a.y;Q[8*h+2]=a.z;Q[8*h+3]=a.w;Q[8*h+4]=b.x;Q[8*h+5]=b.y;Q[8*h+6]=b.z;Q[8*h+7]=b.w;
  top[h]=-INFINITY;den[h]=0;
 }
 #pragma unroll
 for(int k=0;k<64;k++)out[k]=0;
 for(int e=share;e<n;e+=warps){
  const int g=ids[e],valid=pos-4*g; // cells 0..valid exist for this query
  const u8* r=record(flat,map,g);const half* sc=(const half*)(r+4096)+kv*16+i/8;
  float v[32];
  #pragma unroll
  for(int c=0;c<4;c++){
   uint2 k=((const uint2*)(r+kv*1024+c*256))[i];float s=__half2float(sc[c*4])*.0625f,x[8];
   #pragma unroll
   for(int j=0;j<4;j++){x[j]=int(k.x<<(24-8*j))>>24;x[4+j]=int(k.y<<(24-8*j))>>24;}
   #pragma unroll
   for(int h=0;h<8;h++){
    float a=0;
    #pragma unroll
    for(int j=0;j<8;j++)a=fmaf(Q[8*h+j],x[j],a);
    v[4*h+c]=a*s;
   }
  }
  #pragma unroll
  for(int m=16;m;m/=2){bool up=i&m;
   #pragma unroll
   for(int k=0;k<m;k++){float keep=up?v[k+m]:v[k],send=up?v[k]:v[k+m];v[k]=keep+__shfl_xor_sync(~0u,send,m);}
  }
  #pragma unroll
  for(int m=1;m<32;m*=2){bool up=i&m;
   #pragma unroll
   for(int k=0;k<m;k++){float mine=v[k],other=__shfl_xor_sync(~0u,mine,m);v[k]=up?other:mine;v[k+m]=up?mine:other;}
  }
  float y[4][8];
  #pragma unroll
  for(int c=0;c<4;c++){
   uint2 k=((const uint2*)(r+2048+kv*1024+c*256))[i];float s=c<=valid?__half2float(sc[32+c*4]):0; // a cell not written yet may hold anything, and 0 x NaN is NaN
   #pragma unroll
   for(int j=0;j<4;j++){y[c][j]=s*(int(k.x<<(24-8*j))>>24);y[c][4+j]=s*(int(k.y<<(24-8*j))>>24);}
  }
  #pragma unroll
  for(int h=0;h<8;h++){
   float m=top[h];
   #pragma unroll
   for(int c=0;c<4;c++)if(c<=valid)m=fmaxf(m,v[4*h+c]);
   float a=__expf(top[h]-m),b[4];top[h]=m;float d=den[h]*a;
   #pragma unroll
   for(int c=0;c<4;c++){b[c]=c<=valid?__expf(v[4*h+c]-m):0;d+=b[c];}
   den[h]=d;
   #pragma unroll
   for(int j=0;j<8;j++)out[8*h+j]=fmaf(b[3],y[3][j],fmaf(b[2],y[2][j],fmaf(b[1],y[1][j],fmaf(b[0],y[0][j],out[8*h+j]*a))));
  }
 }
 if(i<8){part->top[i]=0;}
 #pragma unroll
 for(int h=0;h<8;h++){
  if(!i){part->top[h]=top[h];part->den[h]=den[h];}
  float4* o=(float4*)(part->out+256*h);
  o[2*i]=make_float4(out[8*h],out[8*h+1],out[8*h+2],out[8*h+3]);o[2*i+1]=make_float4(out[8*h+4],out[8*h+5],out[8*h+6],out[8*h+7]);
 }
}
inline void cachedAttention(const float* q,const int* ids,const int* counts,Cache cache,Host host,
                            Part* part,const Step* step,int n,cudaStream_t st){
 constexpr int warps=64;
 for(int base=0;base<n;base+=CacheRows){
  const int rows=std::min(CacheRows,n-base);
  for(int t=base;t<base+rows;t++){
   resolve<<<1,256,0,st>>>(ids+t*Ids,counts+t,cache,step,base/CacheRows);
   fetch<<<64,132,0,st>>>(cache,host);
  }
  // The next batch may evict these slots only after this kernel completes.
  attend<<<dim3(32,rows),128,0,st>>>(q+base*8192,ids+base*Ids,counts+base,
      cache.data,cache.map,part+base*2*warps,step,base,warps);
 }
}
__global__ void settle(const float* q,const Part* part,float* y,int warps){
 const int row=blockIdx.y,h=blockIdx.x,j=threadIdx.x;
 part+=size_t(row)*2*warps+(h/8)*warps;q+=row*8192+512*h;
 float top=-INFINITY,den=0,out=0;
 for(int k=0;k<warps;k++)top=fmaxf(top,part[k].top[h&7]);
 for(int k=0;k<warps;k++){float a=__expf(part[k].top[h&7]-top);den+=a*part[k].den[h&7];out+=a*part[k].out[256*(h&7)+j];}
 y[row*4096+256*h+j]=out/den*sigmoid(q[256+j]);
}
__global__ void identity(Cache c,int groups){
 for(int k=blockIdx.x*256+threadIdx.x;k<Slots;k+=gridDim.x*256){c.owner[k]=k<groups?k:-1;c.stamp[k]=0;}
}
__global__ void remap(int* map,int n,int groups){
 for(int k=blockIdx.x*256+threadIdx.x;k<n;k+=gridDim.x*256)map[k]=k<groups?k:-1;
}
}
