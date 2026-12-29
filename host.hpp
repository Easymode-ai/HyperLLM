#pragma once
#include "model.hpp"
#include <thread>
#include <future>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>
#include <immintrin.h>
#include <dxgi1_4.h>
#pragma comment(lib,"dxgi.lib")
#undef hyper // rpcndr.h: #define hyper __int64
#undef small
namespace hyper {
// CUDA reports VRAM as free that Windows will not grant: past the budget the
// driver pages whole allocations in and out and the desktop stalls with it.
struct VideoBudget{
 IDXGIAdapter3* card=nullptr;
 explicit VideoBudget(const char* luid){
  IDXGIFactory4* f;if(FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&f))))return;
  IDXGIAdapter1* a;
  for(UINT i=0;!card&&f->EnumAdapters1(i,&a)==S_OK;i++){
   DXGI_ADAPTER_DESC1 d;if(SUCCEEDED(a->GetDesc1(&d))&&!memcmp(&d.AdapterLuid,luid,8))a->QueryInterface(IID_PPV_ARGS(&card));a->Release();
  }
  f->Release();
 }
 // bytes this process may still take; negative when it already has too much
 bool left(long long& bytes)const{
  DXGI_QUERY_VIDEO_MEMORY_INFO q;if(!card||FAILED(card->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&q)))return false;
  bytes=(long long)q.Budget-(long long)q.CurrentUsage;return true;
 }
};
// Worker threads below normal priority: the desktop always goes first.
struct Pool{
 std::vector<std::thread> threads;std::mutex m;std::condition_variable go,idle;
 const std::function<void(size_t)>* job=nullptr;std::atomic<size_t> next{0};size_t count=0;unsigned round=0,busy=0;bool quit=false;
 explicit Pool(int n){
  for(int i=0;i<n;i++)threads.emplace_back([this]{
   SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_BELOW_NORMAL);
   unsigned seen=0;std::unique_lock<std::mutex> l(m);
   for(;;){
    go.wait(l,[&]{return quit||round!=seen;});if(quit)return;
    seen=round;auto f=job;size_t n=count;l.unlock();
    if(f)for(size_t k;(k=next++)<n;)(*f)(k);
    l.lock();if(!--busy)idle.notify_one();
   }
  });
 }
 void each(size_t n,const std::function<void(size_t)>& f){
  if(n<2){if(n)f(0);return;}
  {std::lock_guard<std::mutex> l(m);job=&f;count=n;next=0;busy=unsigned(threads.size());round++;}
  go.notify_all();for(size_t k;(k=next++)<n;)f(k);
  std::unique_lock<std::mutex> l(m);idle.wait(l,[&]{return !busy;});job=nullptr;
 }
 ~Pool(){{std::lock_guard<std::mutex> l(m);quit=true;}go.notify_all();for(auto& t:threads)t.join();}
};
// In a chat a picture's token carries a number made from the picture's content, so
// that the same picture is found again and another one is not taken for it. For
// the model's tables all of them are the one placeholder.
constexpr int PicToken=248056,PicBit=1<<30;
inline int plain(int id){return id>=PicBit?PicToken:id;}
// The PLE table is 21 GB on the SSD. All rows of a step are requested with one
// call, so the drive reads them side by side instead of one page fault at a time.
struct PleTable{
 GG file;const u8* data;u64 rows;u64 mul[3];std::array<u64,16> base,size;
 std::vector<const u8*> at;std::vector<WIN32_MEMORY_RANGE_ENTRY> want;
 PleTable(const std::string& path,const GG& model):file(path){
  auto& t=file.at("per_layer_token_embd.weight");check(t.type==8&&t.x==128&&t.span>=t.y*136,"PLE table");data=t.data;rows=t.y;
  auto list=[&](const char* k){auto it=model.arrays.find(std::string("qwen4exp.ple.")+k);check(it!=model.arrays.end(),k);return it->second;};
  auto m=list("layer_multipliers"),o=list("head_offsets"),n=list("head_vocab_sizes");
  check(m.size()==3&&o.size()==16&&n.size()==16,"PLE settings");
  for(int i=0;i<3;i++)mul[i]=m[i];
  for(int h=0;h<16;h++){base[h]=o[h];size[h]=n[h];check(size[h]&&base[h]+size[h]<=rows,"PLE range");}
 }
 // ids[pos..pos+n) -> 16 int8 rows of 136 bytes each
 void read(const int* ids,int pos,int n,u8* out,Pool& pool){
  at.resize(size_t(n)*16);
  for(int t=0;t<n;t++){
   const int p=pos+t;u64 hash=mul[0]*u64(plain(ids[p]));bool cut=false;
   for(int j=1;j<=2;j++){
    if(j>p||ids[p-j]==248044)cut=true;
    hash^=mul[j]*u64(cut?248044:plain(ids[p-j]));
    for(int h=(j-1)*8;h<j*8;h++)at[size_t(t)*16+h]=data+(base[h]+hash%size[h])*136;
   }
  }
  want.resize(at.size());
  for(size_t i=0;i<at.size();i++)want[i]={(void*)at[i],136};
  if(n<=8)PrefetchVirtualMemory(GetCurrentProcess(),want.size(),want.data(),0);
  auto copy=[&](size_t i){
   auto a=at[i];auto o=out+i*136;
   for(int k=0;k<128;k+=32)_mm256_storeu_si256((__m256i*)(o+k),_mm256_loadu_si256((const __m256i*)(a+k)));
   memcpy(o+128,a+128,8);
  };
  if(n<=8){pool.each(at.size(),copy);return;} // each may wait for the disk
  // Let the workers fault and copy bounded ranges independently.
  constexpr size_t part=4096;
  pool.each((at.size()+part-1)/part,[&](size_t c){
   const size_t start=c*part,count=std::min(at.size()-start,part);
   PrefetchVirtualMemory(GetCurrentProcess(),count,want.data()+start,0);
   for(size_t i=start;i<start+count;i++)copy(i);
  });
 }
};
// Text often repeats: code that is edited, names, lists. When the last tokens
// stood in the chat before, the tokens that followed them are the draft.
// A table keeps where each run of Gram tokens was seen last.
class Repeat{
 static constexpr int Gram=4,Bits=20;std::vector<int> last=std::vector<int>(size_t(1)<<Bits,-1);int done=Gram;int room=3;
 static size_t slot(const int* end){u64 h=0;for(int k=1;k<=Gram;k++)h=(h^u64(end[-k]+1))*0x9E3779B97F4A7C15ull;return size_t(h>>(64-Bits));}
 std::vector<int> text;
public:
 void clear(){std::fill(last.begin(),last.end(),-1);done=Gram;room=3;text.clear();}
 // The length of the match; `out` gets up to `most` tokens.
 int find(const std::vector<int>& ids,int next,int most,std::vector<int>& out){
  out.clear();const size_t n=ids.size()+1;if(text.size()>n)clear();
  text.insert(text.end(),ids.begin()+text.size(),ids.end());text.push_back(next);if(n<=Gram)return 0;
  for(;done<int(n);done++)last[slot(text.data()+done)]=done;
  const int end=int(n);int& seen=last[slot(text.data()+end)];const int p=seen;seen=end;done=end+1;if(p<0||p>=end)return 0;
  int same=0;while(same<64&&same<p&&text[p-1-same]==text[end-1-same])same++;
  if(same>=Gram)for(int k=0;k<std::min(most,room)&&p+k<end;k++)out.push_back(text[p+k]);
  return same;
 }
 void judge(int given,int right){if(right==given)room=std::min(room*2+1,7);else room=std::max(1,right);}
};
}
