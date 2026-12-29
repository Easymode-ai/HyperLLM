// bytesToHalf against the plain conversion: every byte with every fp16 factor a stored scale can have
#include "../sweep.cuh"
#include <cstdio>
using namespace hyper;
__global__ void all(int* bad){const unsigned f=blockIdx.x;const int b=int(threadIdx.x)-128;const half h=__ushort_as_half((unsigned short)f);
 const unsigned u=(b&255)*0x01010101u;half2 o[2];bytesToHalf(u,__halves2half2(h,h),o);const half want=__float2half(float(b)*__half2float(h));
 #pragma unroll
 for(int k=0;k<4;k++)if(__half_as_ushort(((const half*)o)[k])!=__half_as_ushort(want)&&!(b==0))atomicAdd(bad,1);
 if(b==0&&__half2float(((const half*)o)[0])!=0)atomicAdd(bad,1);}
int main(){int* p;cu(cudaMalloc(&p,4));cu(cudaMemset(p,0,4));all<<<0x7c00,256>>>(p);int bad;cu(cudaMemcpy(&bad,p,4,cudaMemcpyDeviceToHost));cu(cudaGetLastError());printf("%d differences\n",bad);return bad!=0;}
