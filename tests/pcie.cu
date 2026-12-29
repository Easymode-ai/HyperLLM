// How fast can a kernel read experts from pinned RAM? tests/pcie.exe
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
template<int Unit> __global__ void pullT(const uint4* a,uint4* b,int each,int stride){ // Unit: uint4 per thread in a row
 a+=size_t(blockIdx.x)*stride;b+=size_t(blockIdx.x)*stride;
 for(int k=(blockIdx.y*blockDim.x+threadIdx.x)*Unit;k<each;k+=gridDim.y*blockDim.x*Unit){
  uint4 v[Unit];
  #pragma unroll
  for(int j=0;j<Unit;j++)v[j]=a[k+j];
  #pragma unroll
  for(int j=0;j<Unit;j++)b[k+j]=v[j];
 }
}
// a fixed number of blocks goes through scattered experts one after the other
__global__ void line(const uint4* host,const int* list,int n,uint4* b,int each){
 for(int e=0;e<n;e++){const uint4* a=host+size_t(list[e])*each;uint4* to=b+size_t(e)*each;
  for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<each;k+=gridDim.x*blockDim.x)to[k]=a[k];}
}
int main(){
 const int each=1152*1024/16,N=512;const size_t bytes=size_t(each)*16*N;uint4* card;cudaMalloc(&card,size_t(each)*16*8);
 for(int wc=0;wc<1;wc++){
  uint4* host;if(cudaHostAlloc((void**)&host,bytes,cudaHostAllocMapped|(wc?cudaHostAllocWriteCombined:0)))return 1;memset(host,1,bytes);
  auto run=[&](const char* name,int e,auto f){cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);float best=1e9,all=0;
   for(int r=0;r<40;r++){const uint4* from=host+size_t(rand()%(N-8))*each;cudaEventRecord(a);f(from);cudaEventRecord(b);cudaEventSynchronize(b);float t;cudaEventElapsedTime(&t,a,b);best=std::min(best,t);all+=t;}
   printf("%s %-22s %d experts: mean %5.1f GB/s, best %5.1f\n",wc?"wc    ":"normal",name,e,each*16.*e/(all/40)/1e6,each*16.*e/best/1e6);};
  int* list;cudaHostAlloc((void**)&list,64,cudaHostAllocMapped);
  for(int e:{1,2,4,6})for(int t:{128,256,512})for(int n:{4,8,12,16,24,32}){char name[40];sprintf(name,"line %dx%d",n,t);
   run(name,e,[&](auto){for(int i=0;i<e;i++)list[i]=rand()%N;line<<<n,t>>>(host,list,e,card,each);});}
  cudaFreeHost(host);
 }
}
