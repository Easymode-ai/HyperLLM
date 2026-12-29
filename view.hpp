#pragma once
#include "engine.cuh"
namespace hyper {
// What the dashboard shows and may change while the engine runs: the shared
// block "Local\StrataLive.<pid>". Its own thread copies numbers out ten times a
// second while someone looks, so neither side ever waits for the other.
struct View{
 struct Block{
  uint32_t magic,version;int32_t layers,experts;std::atomic<u64> want,seq;u64 ms,windows,produced,offered,accepted,context;
  std::atomic<uint32_t> ctl;int32_t share,duty,workers,reserve;uint32_t seen;int32_t shareNow,workersAll,elastic;
  u64 slots,slotsAll,cacheBytes;u8 cell[65536];uint32_t timesMagic,paths;double t[40];float wait[128],cpu[128];double gpu[8],early[8];
 };
 Block* b=nullptr;std::thread loop;
 void open(Engine& e){
  char name[64];snprintf(name,sizeof name,"Local\\StrataLive.%lu",GetCurrentProcessId());
  HANDLE m=CreateFileMappingA(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,sizeof(Block),name);if(!m)return;
  b=(Block*)MapViewOfFile(m,FILE_MAP_ALL_ACCESS,0,0,sizeof(Block));if(!b)return;
  b->layers=40;b->experts=256;b->share=b->shareNow=-1;b->duty=100;b->reserve=-1;b->workersAll=int(std::thread::hardware_concurrency());b->elastic=1;b->slotsAll=10240;
  b->timesMagic=0x314D4954;b->paths=16|128|512;b->version=2;std::atomic_thread_fence(std::memory_order_release);b->magic=0x4C565453;
  const size_t start=e.reserve;
  loop=std::thread([this,&e,start]{SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_BELOW_NORMAL);
   for(;;Sleep(100)){
    if(const uint32_t c=b->ctl;c!=b->seen){e.duty=std::max(10,std::min(100,b->duty));e.reserve=b->reserve<0?start:size_t(std::max(256,b->reserve))<<20;b->seen=c;}
    if(GetTickCount64()-b->want.load()>2000)continue;
    b->seq++;std::atomic_thread_fence(std::memory_order_release);
    auto& c=e.count;b->ms=GetTickCount64();b->windows=u64(c.windows);b->produced=u64(c.tokens);b->offered=u64(e.offered);b->accepted=u64(e.accepted);b->context=u64(e.live);
    const double w=e.weight;int here=0;
    for(int k=0;k<10240;k++){const bool card=!Engine::isRam(e.list[k]);here+=card;b->cell[k]=u8(card)|u8(std::min(127.,40*log2(1+e.score[k]/w)))<<1;}
    b->slots=here;b->cacheBytes=e.resident;
    b->t[0]=b->t[27]=double(c.windows);b->paths=16|128|512|(e.drafts?1:0);b->t[1]=c.ms;b->t[10]=double(c.tokens);b->t[12]=double(e.hits);b->t[14]=double(e.uses-e.hits);b->t[15]=double(e.swaps);
    b->t[16]=c.chunks;b->t[17]=c.read;b->t[18]=c.readMs;b->t[28]=double(e.ramBytes>>20);
    std::atomic_thread_fence(std::memory_order_release);b->seq++;
   }});
  loop.detach();
 }
};
}
