// Speed of the prompt attention kernel on its own: 512 tokens, lists of `len` groups in short runs, as far back in a long prompt.
#include "../sweep.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
using namespace hyper;
int main(int argc,char** argv){
 const int groups=16000,len=argc>1?atoi(argv[1]):1200,rows=argc>2?atoi(argv[2]):512,L=rows/Few;srand(1);
 float *q,*y;u8* flat;Seen* list;int* counts;cu(cudaMalloc(&q,size_t(rows)*8192*4));cu(cudaMalloc(&y,size_t(rows)*4096*4));cu(cudaMalloc(&flat,size_t(groups)*Rec));cu(cudaMalloc(&list,size_t(L)*Union*8));cu(cudaMalloc(&counts,L*4));
 std::vector<float> hq(size_t(rows)*8192);for(auto& v:hq)v=(rand()%2001-1000)*(argc>3?float(atof(argv[3])):.002f);cu(cudaMemcpy(q,hq.data(),hq.size()*4,cudaMemcpyHostToDevice));
 std::vector<u8> f(size_t(groups)*Rec);for(auto& v:f)v=u8(rand());for(int g=0;g<groups;g++)for(int k=0;k<64;k++)((unsigned short*)&f[size_t(g)*Rec+4096])[k]=0x1800+rand()%512;cu(cudaMemcpy(flat,f.data(),f.size(),cudaMemcpyHostToDevice));
 std::vector<Seen> l(size_t(L)*Union);std::vector<int> n(L);for(int b=0;b<L;b++){std::vector<int> g;while(int(g.size())<len){int a=rand()%(groups-300);for(int k=0;k<4;k++)g.push_back(a+k);std::sort(g.begin(),g.end());g.erase(std::unique(g.begin(),g.end()),g.end());}n[b]=std::min(len,Union);for(int k=0;k<n[b];k++)l[size_t(b)*Union+k]={g[k],unsigned(1+rand()%15)};}
 cu(cudaMemcpy(list,l.data(),l.size()*8,cudaMemcpyHostToDevice));cu(cudaMemcpy(counts,n.data(),L*4,cudaMemcpyHostToDevice));
 cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);float best=1e9;
 for(int r=0;r<12;r++){cu(cudaEventRecord(a));for(int k=0;k<4;k++)attendMany<<<dim3(2,L),128>>>(q,list,counts,flat,y,64000,rows);cu(cudaEventRecord(b));cu(cudaEventSynchronize(b));float t;cu(cudaEventElapsedTime(&t,a,b));best=std::min(best,t/4);}
 std::vector<float> o(size_t(rows)*4096);cu(cudaMemcpy(o.data(),y,o.size()*4,cudaMemcpyDeviceToHost));double sum=0;for(float v:o)sum+=fabs(v);
 cudaFuncAttributes at;cudaFuncGetAttributes(&at,(const void*)attendMany);
 printf("%.2f ms, %.0f ns per step of eight groups and card core, sum %.6g, registers %d, shared %zu\n",best,best*1e6*80/(2*L*(len/8)),sum,at.numRegs,at.sharedSizeBytes);
}
