// Speed of the expert kernel of a writing window for every weight format, against the plain form below; results must be the same.
#include "../kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
using namespace hyper;
template<bool Down>
__global__ void iqOld(const Expert* where,const QRow* x,float* out,Tables table,int type,int bytes){
 int e=blockIdx.y,row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
 const Expert expert=where[e];
 constexpr int blocks=Down?2:8;
 const u8* w=Down?expert.down:row<512?expert.gate:expert.up;
 w+=(Down?row:row&511)*blocks*bytes;
 x+=Down?2*e:e/8*8;
 float val=0;
 for(int k=0;k<blocks;k++){
  auto a=decode(w+k*bytes,type,lane,table);
  int lo=x[k].words[2*lane],hi=x[k].words[2*lane+1];
  val+=float(dot4(a.hi,hi,dot4(a.lo,lo,0)))*(a.scale*x[k].scale);
 }
 val=warp(val);
 if(!lane)out[e*(Down?2048:1024)+row]=val;
}
int main(){
 srand(1);const int n=24;std::vector<u8> h(size_t(n)*(3<<19));for(auto& v:h)v=u8(rand()>>4);const Tables t=codebooks();
 u8* w;float *o1,*o2;QRow* x;Expert* ex;cu(cudaMalloc(&w,h.size()));cu(cudaMalloc(&o1,n*8192));cu(cudaMalloc(&o2,n*8192));cu(cudaMalloc(&x,sizeof(QRow)*64));cu(cudaMalloc(&ex,sizeof(Expert)*n));
 std::vector<QRow> q(64);for(auto& r:q){for(auto& v:r.words)v=rand()*65537+rand();r.scale=.01f;}cu(cudaMemcpy(x,q.data(),q.size()*sizeof(QRow),cudaMemcpyHostToDevice));
 cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);
 for(int type:{16,17,18,21,22,29}){const int bytes=stride(type);
  // scales as fp16 near .01: random bits would give infinities
  for(int e=0;e<n;e++)for(int k=0;k<12288;k++){u8* p=&h[size_t(e)*(3<<19)+size_t(k)*bytes];const unsigned short f=0x1000+(rand()&1023);memcpy(p,&f,2);if(type==29)for(int j=0;j<4;j++)p[49+2*j]=(p[49+2*j]&15)|(((f>>(4*j))&15)<<4);}
  cu(cudaMemcpy(w,h.data(),h.size(),cudaMemcpyHostToDevice));std::vector<Expert> l;for(int e=0;e<n;e++){const u8* p=w+size_t(e)*(3<<19);l.push_back({p,p+4096*bytes,p+8192*bytes});}cu(cudaMemcpy(ex,l.data(),n*sizeof(Expert),cudaMemcpyHostToDevice));
  for(int down=0;down<2;down++){float was=1e9,now=1e9;
   for(int r=0;r<20;r++)for(int k=0;k<2;k++){cu(cudaEventRecord(a));
     if(!k){if(down)iqOld<true><<<dim3(512,n),128>>>(ex,x,o1,t,type,bytes);else iqOld<false><<<dim3(256,n),128>>>(ex,x,o1,t,type,bytes);}
     else if(down)launchIq<true>(ex,x,o2,t,type,n,0);else launchIq<false>(ex,x,o2,t,type,n,0);
     cu(cudaEventRecord(b));cu(cudaEventSynchronize(b));float ms;cu(cudaEventElapsedTime(&ms,a,b));(k?now:was)=std::min(k?now:was,ms);}
   std::vector<float> u(n*2048),v(n*2048);cu(cudaMemcpy(u.data(),o1,n*8192,cudaMemcpyDeviceToHost));cu(cudaMemcpy(v.data(),o2,n*8192,cudaMemcpyDeviceToHost));const size_t m=size_t(n)*(down?2048:1024)*4;
   printf("format %d %-7s plain %5.1f us, now %5.1f us, %s\n",type,down?"down":"gate+up",was*1000,now*1000,memcmp(u.data(),v.data(),m)?"DIFFERENT":"same");}}
}
