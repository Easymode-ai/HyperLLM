// Build with tests\parts.cmd. Run trace\parts.exe dense|experts|attention|hyper|scan.
#include "../sweep.cuh"
#include "../moe.cuh"
#include "../trace/variants.cuh"
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace hyper;
template<class T> T* device(const std::vector<T>& x){
 T* p=gpu<T>(x.size());cu(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
}
static unsigned seed=71;
static unsigned randomBits(){return seed=1664525*seed+1013904223;}
template<class T> T* input(size_t n,float scale){
 std::vector<T> v(n);for(auto& x:v)x=T((int(randomBits()>>16)-32768)*(scale/32768));return device(v);
}
struct Output{void* p;size_t bytes;};
template<class F,class Reset> void compare(const char* name,F run,Reset reset,std::initializer_list<Output> outputs){
 std::vector<u8> baseline;
 cudaEvent_t start,end;cu(cudaEventCreate(&start));cu(cudaEventCreate(&end));
 std::vector<float> times[2];
 const int rounds=std::getenv("PARTS_CHECK_ONLY")?2:24;
 for(int round=0;round<rounds;round++)for(int k=0;k<2;k++){
  const int alt=(round+k)&1;reset();
  cu(cudaEventRecord(start));run(bool(alt));cu(cudaEventRecord(end));cu(cudaEventSynchronize(end));
  float ms;cu(cudaEventElapsedTime(&ms,start,end));if(round>=4)times[alt].push_back(ms);
  if(round==0||round==rounds-1){
   std::vector<u8> result;
   for(auto o:outputs){auto off=result.size();result.resize(off+o.bytes);cu(cudaMemcpy(result.data()+off,o.p,o.bytes,cudaMemcpyDeviceToHost));}
   if(baseline.empty())baseline.swap(result);
   else if(baseline!=result){fprintf(stderr,"%s output mismatch\n",name);exit(2);}
  }
 }
 cu(cudaEventDestroy(start));cu(cudaEventDestroy(end));
 if(rounds==2){printf("%s exact\n",name);return;}
 for(auto& t:times)std::sort(t.begin(),t.end());
 const float a=(times[0][9]+times[0][10])/2,b=(times[1][9]+times[1][10])/2;
 printf("%-26s %8.2f -> %8.2f us  time %+6.2f%%  exact\n",name,a*1000,b*1000,100*(b/a-1));
}
template<int K,int T> void denseCase(const char* name,int n,std::initializer_list<int> sizes){
 Joined j={};for(int r:sizes){j.piece[j.n++]={nullptr,nullptr,.5f,j.rows,r};j.rows+=r;}
 auto w=input<half>(size_t(j.rows)*K,.05f),x=input<half>(size_t(n)*K,.1f);
 float* y=gpu<float>(size_t(n)*j.rows);
 for(int i=0;i<j.n;i++){auto& p=j.piece[i];p.w=w+size_t(p.from)*K;p.out=y+size_t(p.from)*n;}
 dim3 grid((n+T-1)/T,(j.rows+127)/128);
 compare(name,[&](bool alt){if(alt)tileMany<T,K><<<grid,256>>>(j,x,K,n);else tileMany<T><<<grid,256>>>(j,x,K,n);},[]{},{{y,size_t(n)*j.rows*4}});
 cu(cudaFree(w));cu(cudaFree(x));cu(cudaFree(y));
}
void experts(){
 const int E=8192,R=E/128;
 auto tables=codebooks();Jobs jobs={};jobs.n=Group;
 std::vector<u8> packed(size_t(Group)*3*4096*110);
 for(auto& b:packed)b=u8(randomBits()>>24);
 for(size_t j=0;j<packed.size();j+=110){packed[j]=0;packed[j+1]=0x08;}
 auto src=device(packed);
 for(int i=0;i<Group;i++)for(int k=0;k<3;k++){
  jobs.job[i].type[k]=21;jobs.job[i].part[k]=src+size_t(3*i+k)*4096*110;
 }
 half *w=gpu<half>(size_t(Group)*WSize),*mid=gpu<half>(E*512),*x=input<half>(E*2048,.2f);
 dim3 grid(3072,Group);
 compare("IQ3_S fixed format",[&](bool alt){
  if(alt)alt_unpackExperts<<<grid,128>>>(jobs,w,tables);else unpackExperts<<<grid,128>>>(jobs,w,tables);
 },[]{},{{w,size_t(Group)*WSize*2}});
 std::vector<Run> h(R);std::vector<int> token(E);
 for(int i=0;i<R;i++)h[i]={i/4,8*i,8};
 for(int i=0;i<E;i++)token[i]=(i*7919)%E;
 auto runs=device(h);auto ids=device(token);auto scale=input<float>(E,.2f);auto sum=gpu<long long>(E*1024);
 compare("expertIn unroll 6",[&](bool alt){
  if(alt)alt_expertIn<<<dim3(8,R),256>>>(w,x,ids,runs,mid);else expertIn<<<dim3(8,R),256>>>(w,x,ids,runs,mid);
 },[]{},{{mid,E*512*2}});
 compare("expertOut unroll 6",[&](bool alt){
  if(alt)alt_expertOut<<<dim3(16,R),256>>>(w,mid,runs,ids,scale,sum);else expertOut<<<dim3(16,R),256>>>(w,mid,runs,ids,scale,sum);
 },[&]{cu(cudaMemset(sum,0,E*1024*8));},{{sum,E*1024*8}});
 compare("expertIn full runs",[&](bool alt){
  if(alt)full_expertIn<<<dim3(8,R),256>>>(w,x,ids,runs,mid);else expertIn<<<dim3(8,R),256>>>(w,x,ids,runs,mid);
 },[&]{cu(cudaMemset(mid,0xff,E*512*2));},{{mid,E*512*2}});
 compare("expertOut full runs",[&](bool alt){
  if(alt)full_expertOut<<<dim3(16,R),256>>>(w,mid,runs,ids,scale,sum);else expertOut<<<dim3(16,R),256>>>(w,mid,runs,ids,scale,sum);
 },[&]{cu(cudaMemset(sum,0,E*1024*8));},{{sum,E*1024*8}});
}
void attention(){
 constexpr int n=480,L=n/Few,G=16384;
 auto q=input<float>(n*8192,2.f),y=gpu<float>(n*4096);
 std::vector<u8> rec(size_t(G)*Rec);
 for(size_t i=0;i<rec.size();i++)rec[i]=i%Rec>=4096?0x21:u8(randomBits()>>24);
 auto flat=device(rec);
 for(int len:{512,1024,1536}){
  std::vector<Seen> seen(L*Union);
  for(int i=0;i<L;i++)for(int j=0;j<len;j++)seen[i*Union+j]={j*9+i,unsigned(1+randomBits()%15)};
  auto list=device(seen);auto counts=device(std::vector<int>(L,len));
  compare(("query pad "+std::to_string(len)).c_str(),[&](bool alt){
   if(alt)alt_attendMany<<<dim3(2,L),128>>>(q,list,counts,flat,y,64000,n);
   else attendMany<<<dim3(2,L),128>>>(q,list,counts,flat,y,64000,n);
  },[]{},{{y,n*4096*4}});
  compare(("launch bounds "+std::to_string(len)).c_str(),[&](bool alt){
   if(alt)relaxed_attendMany<<<dim3(2,L),128>>>(q,list,counts,flat,y,64000,n);
   else attendMany<<<dim3(2,L),128>>>(q,list,counts,flat,y,64000,n);
  },[&]{cu(cudaMemset(y,0xff,n*4096*4));},{{y,n*4096*4}});
  cu(cudaFree(list));cu(cudaFree(counts));
 }
}
void hyperUp(){
 auto w=input<half>(8192*256,.05f),lo=input<half>(1280*256,.2f),xn=input<half>(1280*8192,1.f),hx=gpu<half>(1280*2048);
 auto x=gpu<float>(1280*2048);
 for(int n:{960,1280}){
  dim3 grid(128,n/64);
  compare(("upMany pad "+std::to_string(n)).c_str(),[&](bool alt){
   if(alt)upMany<1><<<grid,128>>>(w,lo,xn,x,hx,.5f,n);else upMany<0><<<grid,128>>>(w,lo,xn,x,hx,.5f,n);
  },[]{},{{x,size_t(n)*2048*4},{hx,size_t(n)*2048*2}});
 }
}
void scanTest(){
 auto x=input<float>(1280*8192,.1f),alpha=input<float>(1280*32,.3f),beta=input<float>(1280*32,.2f);
 auto bias=device(std::vector<float>(32,-2)),a=device(std::vector<float>(32,-1));
 auto initial=input<float>(32*16384,.2f),mem=gpu<float>(32*16384),y=gpu<float>(1280*4096);
 for(int n:{127,1280})compare(("sweep pad "+std::to_string(n)).c_str(),[&](bool alt){
  if(alt)sweep<1><<<dim3(4,32),128>>>(x,alpha,beta,bias,a,y,n,mem);else sweep<0><<<dim3(4,32),128>>>(x,alpha,beta,bias,a,y,n,mem);
 },[&]{cu(cudaMemcpy(mem,initial,32*16384*4,cudaMemcpyDeviceToDevice));},{{y,size_t(n)*4096*4},{mem,32*16384*4}});
}
int main(int argc,char** argv){
 if(argc!=2)return 1;
 std::string task=argv[1];
 if(task=="dense"){
  denseCase<2048,128>("qkv fixed width",1280,{8192,4096,32,32});
  denseCase<2048,128>("attention fixed width",960,{8192,512,512,512,128});
  denseCase<4096,128>("output fixed width",1280,{2048});
  denseCase<2048,64>("router fixed width",1280,{256,512,512});
 }else if(task=="experts")experts();
 else if(task=="attention")attention();
 else if(task=="hyper")hyperUp();
 else if(task=="scan")scanTest();
 else return 1;
}
