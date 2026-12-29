// Speed of the prompt matrix kernels on their own, with a checksum of every result: a faster form must give the same one.
#include "../sweep.cuh"
#include "../moe.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
using namespace hyper;
template<class T> T* card(size_t n){T* p;cu(cudaMalloc(&p,n*sizeof(T)));cu(cudaMemset(p,0,n*sizeof(T)));return p;}
template<class T> unsigned long long sumOf(const T* p,size_t n){std::vector<T> h(n);cu(cudaMemcpy(h.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));unsigned long long s=1469598103934665603ull;auto b=(const unsigned*)h.data();for(size_t k=0;k<n*sizeof(T)/4;k++)s=(s^b[k])*1099511628211ull;return s;}
half* noise(size_t n,float size){std::vector<half> h(n);for(auto& v:h)v=__float2half((rand()%2001-1000)*size*.001f);half* p=card<half>(n);cu(cudaMemcpy(p,h.data(),n*2,cudaMemcpyHostToDevice));return p;}
template<class F> float best(F f){cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);float m=1e9;for(int r=0;r<15;r++){cu(cudaEventRecord(a));for(int k=0;k<4;k++)f();cu(cudaEventRecord(b));cu(cudaEventSynchronize(b));float t;cu(cudaEventElapsedTime(&t,a,b));m=std::min(m,t/4);}return m;}
int main(){
 srand(1);const int E=4096;half *w=noise(size_t(Group)*WSize,.05f),*x=noise(size_t(E)*2048,1.f),*mid=card<half>(size_t(E)*512);
 std::vector<Run> runs;std::vector<int> token(E);std::vector<float> scale(E);int at=0; // groups of very different size, as in a real prompt
 for(int g=0;g<Group;g++){int r=std::min(E-at,std::max(16,(g<4?560:g<10?256:60)+15&~15));for(int k=0;k<r;k+=16*RunTiles)runs.push_back({g,(at+k)/16,std::min(RunTiles,(r-k)/16)});at+=r;}
 for(int k=0;k<E;k++){token[k]=k%37==5?-1:int((k*2654435761u)>>21)%2048;scale[k]=.1f+k%7*.05f;}
 Run* dr=card<Run>(runs.size());int* dt=card<int>(E);float* ds=card<float>(E);long long* sum=card<long long>(2048*1024);
 cu(cudaMemcpy(dr,runs.data(),runs.size()*sizeof(Run),cudaMemcpyHostToDevice));cu(cudaMemcpy(dt,token.data(),E*4,cudaMemcpyHostToDevice));cu(cudaMemcpy(ds,scale.data(),E*4,cudaMemcpyHostToDevice));
 const int R=int(runs.size());float a=best([&]{expertIn<<<dim3(8,R),256>>>(w,x,dt,dr,mid);});
 printf("expertIn  %.3f ms  %d runs, %d tokens  %016llx\n",a,R,at,sumOf(mid,size_t(at)*512));
 a=best([&]{expertOut<<<dim3(16,R),256>>>(w,mid,dr,dt,ds,sum);});cu(cudaMemset(sum,0,2048*1024*8));expertOut<<<dim3(16,R),256>>>(w,mid,dr,dt,ds,sum);
 printf("expertOut %.3f ms  %016llx\n",a,sumOf(sum,2048*1024));
 float* y=card<float>(size_t(512)*8192);
 a=best([&]{downMany<<<dim3(4,8,4),128>>>(w,w+(8<<20),y,.5f,500);});printf("downMany %.3f ms  %016llx\n",a,sumOf(y,size_t(4)*512*256));
 float* out=card<float>(size_t(512)*13000);
 auto all=[&](const Joined& j){unsigned long long s=0;for(int k=0;k<j.n;k++)s=s*31+sumOf(j.piece[k].out,size_t(500)*j.piece[k].rows);return s;};
 auto set=[&](std::initializer_list<int> rows,int cols){Joined j={};float* o=out;for(int r:rows){j.piece[j.n++]={w+size_t(j.rows)*cols,o,.5f,j.rows,r};j.rows+=r;o+=size_t(512)*r;}
  cu(cudaMemset(out,0,size_t(512)*j.rows*4));float big=best([&]{tileMany<128><<<dim3(4,(j.rows+127)/128),256>>>(j,x,cols,500);});const auto h1=all(j);
  cu(cudaMemset(out,0,size_t(512)*j.rows*4));float low=best([&]{tileMany<64><<<dim3(8,(j.rows+127)/128),256>>>(j,x,cols,500);});const auto h2=all(j);
  printf("%5d rows of %d: 128 tokens per block %.3f, 64 tokens %.3f  %016llx %s\n",j.rows,cols,big,low,h1,h1==h2?"same":"DIFFERENT");};
 set({8192,4096,64,64},2048);set({8192,512,512,512,128},2048);set({256,512,512},2048);set({2048},4096);set({2048},512);
 half* hx=card<half>(512*2048);a=best([&]{upMany<<<dim3(128,8),128>>>(w,x,x+(4<<20),y,hx,.5f,500);});printf("upMany %.3f ms  %016llx %016llx\n",a,sumOf(y,500*2048),sumOf(hx,500*2048));
}
