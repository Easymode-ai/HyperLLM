// Speed of the writing window's matrix kernel on its own: 30 matrices of 12288 x 2048 in turn, as in a real step.
#include "../dense.cuh"
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>
using namespace hyper;
template<int T,int U> __global__ void wide(const u8* w,const float* x,float* y,int rows){ // U rows of loads under way
 const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,i=threadIdx.x&31;if(row>=rows)return;float a[T];
 dotRow<Q4,T>(w+size_t(row)*8*packed(Q4),x,2048,8,i,a);
 #pragma unroll
 for(int t=0;t<T;t++){float v=warp(a[t]);if(!i)y[t*rows+row]=v;}
}
__global__ void only(const u8* w,float* y,int rows){ // the loads alone
 const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,i=threadIdx.x&31;if(row>=rows)return;w+=size_t(row)*8*packed(Q4);unsigned a=0;
 #pragma unroll
 for(int b=0;b<8;b++)a^=((const unsigned*)(w+b*160))[i]^((const unsigned*)(w+b*160+128))[i>>2];
 if(a==12345)y[row]=1;
}
__global__ void sameNl(int* bad){ // every combination of four codes against the table
 const unsigned c=blockIdx.x*256+threadIdx.x,v=nlFour(c);for(int j=0;j<4;j++)if((int(v<<(24-8*j))>>24)!=nl[(c>>(4*j))&15])atomicAdd(bad,1);
}
// Sweep all 64 codes at each position, including the field split across words.
__global__ void sameQ6(const u8* packedRows,int* bad){
 const int b=blockIdx.x,i=threadIdx.x;
 float v[8];weights<Q6>(packedRows+b*packed(Q6),i,v);
 for(int j=0;j<8;j++){
  const int e=8*i+j;
  const int expected=(((b+13*e)&63)-32)*(e/16-8);
  if(v[j]!=expected)atomicAdd(bad,1);
 }
}
int main(){
 codebooks();int bad=0,*b0;cu(cudaMalloc(&b0,4));cu(cudaMemset(b0,0,4));sameNl<<<256,256>>>(b0);cu(cudaMemcpy(&bad,b0,4,cudaMemcpyDeviceToHost));printf("Nl codes: %d of 65536 wrong\n",bad);
 if(bad)return 1;
 {
  std::vector<u8> data(64*210,0);
  for(int b=0;b<64;b++){
   u8* p=data.data()+b*210;
   for(int e=0;e<256;e++){
    int code=(b+13*e)&63,group=e/128,lane=e%32,plane=e/32%4;
    p[group*64+(plane%2)*32+lane]|=(code&15)<<(4*(plane/2));
    p[128+group*32+lane]|=(code>>4)<<(2*plane);
   }
   for(int j=0;j<16;j++)p[192+j]=u8(j-8);
   p[209]=0x3c; // binary16 scale 1
  }
  u8 *raw,*packedRows;
  cu(cudaMalloc(&raw,data.size()));cu(cudaMalloc(&packedRows,64*packed(Q6)));
  cu(cudaMemcpy(raw,data.data(),data.size(),cudaMemcpyHostToDevice));
  repack<<<16,128>>>(raw,packedRows,64,14,Q6,1.f);
  sameQ6<<<64,32>>>(packedRows,b0);
  cu(cudaMemcpy(&bad,b0,4,cudaMemcpyDeviceToHost));
  printf("Q6 weights: %d of 16384 wrong\n",bad);
  cu(cudaFree(raw));cu(cudaFree(packedRows));cu(cudaFree(b0));
  if(bad)return 1;
 }
 const int rows=12288,M=30;const size_t one=size_t(rows)*8*packed(Q6);u8* w;float *x,*y;cu(cudaMalloc(&w,one*M));cu(cudaMalloc(&x,8*2048*4));cu(cudaMalloc(&y,8*rows*4));{std::vector<u8> r(one);unsigned q=1;for(auto& c:r){q=q*1664525+1013904223;c=u8(q>>24);}for(int m=0;m<M;m++)cu(cudaMemcpy(w+m*one,r.data(),one,cudaMemcpyHostToDevice));}cu(cudaMemset(x,0,8*2048*4));
 cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);
 size_t bytes=size_t(rows)*8*packed(Q4);
 auto run=[&](const char* n,auto f){float best=1e9;for(int r=0;r<60;r++){cu(cudaEventRecord(a));for(int m=0;m<M;m++)f(w+m*one);cu(cudaEventRecord(b));cu(cudaEventSynchronize(b));float t;cu(cudaEventElapsedTime(&t,a,b));best=std::min(best,t);}
  printf("%-26s %6.1f us  %4.0f GB/s\n",n,best/M*1000,bytes*M/best/1e6);};
 run("loads only, 128 threads",[&](const u8* p){only<<<rows/4,128>>>(p,y,rows);});
 run("loads only, 256 threads",[&](const u8* p){only<<<rows/8,256>>>(p,y,rows);});
 run("1 token,  128 threads",[&](const u8* p){wide<1,8><<<rows/4,128>>>(p,x,y,rows);});
 run("3 tokens, 128 threads",[&](const u8* p){wide<3,8><<<rows/4,128>>>(p,x,y,rows);});
 run("3 tokens, 256 threads",[&](const u8* p){wide<3,8><<<rows/8,256>>>(p,x,y,rows);});
 run("3 tokens, 512 threads",[&](const u8* p){wide<3,8><<<rows/16,512>>>(p,x,y,rows);});
 run("5 tokens, 256 threads",[&](const u8* p){wide<5,8><<<rows/8,256>>>(p,x,y,rows);});
 for(auto k:{Q4,Nl,Q5,Q6}){bytes=size_t(rows)*8*packed(k);for(int t:{1,3,4,8})run((std::string(k==Nl?"Nl":k==Q4?"Q4":k==Q6?"Q6":"Q5")+" dots, tokens: "+std::to_string(t)).c_str(),[&](const u8* p){Dots s{};s.n=1;s.d[0]={p,x,y,1,rows,rows,2048,u8(k),0};launchDots(s,t,0);});}
}
