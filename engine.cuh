#pragma once
#include "batch.cuh"
#include "flash.cuh"
#include "store.hpp"
#include "sweep.cuh"
#include "moe.cuh"
#include "host.hpp"
#include "vram.hpp"
#include <chrono>
#include <cmath>
extern "C" size_t common_prefix(const int*,const int*,size_t);
namespace hyper {
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point from){return std::chrono::duration<double,std::milli>(Clock::now()-from).count();}
constexpr int vocab=248320,B=1280,N=16384,Wide=512,ScoreRoom=8<<20,AttnLayers=10;
constexpr size_t SegBytes=size_t(Seg)*Rec*AttnLayers;
inline std::atomic<bool> cancel{false};
struct Cancelled{};
struct Read{Mat *down,*up,*inject;float* norm;Mat* ride=nullptr;}; // ride: inject in the type of down, for the shared launch of a writing window
struct Layer{
 bool attn=false;int index=0,gu=0,down=0;Read hc[2];
 Mat *qkv,*gate,*alpha,*beta,*out,*q,*k,*v,*iq,*ik,*route,*share,*shGate,*shUp,*shDown;
 float *conv,*dt,*a,*norm,*qn,*kn,*iqn,*ikn;
 float *state=nullptr,*history=nullptr,*ring=nullptr;
 half *keys=nullptr,*lo=nullptr,*hi=nullptr;Cache cache{};Pending* pending=nullptr;
 const Expert* experts=nullptr;
 std::vector<Mat*> packed;
};
static_assert(Entries>=N); // one expert may be chosen by every token of a chunk
struct Small{ // working memory of one projection batch; a single token uses row 0
 float xn[W*8192],a[B*8192],b[B*4096],c[B*4096],d[B*4096],e[B*4096],f[B*8192];
 half hx[B*4096],hq[B*512],hn[B*8192],hlo[B*256];
 float lo[W*256],inj[B*4],x[B*2048],y[B*2048],iq[B*512],ik[B*128],routes[B*256],share[B],ple[B*2048];
 // a writing window
 float r[W*8192],gu[W*8192],act[W*4096],answers[W*16384],logits[W*vocab];
 QRow input[W*8],hidden[W*16];Selection top[W];Expert where[W*8];int slot[W*8];Late late;Best best[W*256];Pending pending[30];
 int ids[Wide*Ids],counts[Wide];
 float scores[ScoreRoom];Part part[W*128];Step step;
};
struct Large{ // one prompt chunk
 union{float x[N*2048];long long sum[N*1024];};float y[N*2048],inj[N*4];half hx[N*2048];
 half mid[Entries*512],w[Group*WSize];
 Selection top[N];int token[N*8+4096];float scale[N*8+4096];Run run[(N*8+4096)/16];
 float r[N*8192]; // last so unused rows need no loan
};
struct Chat{
 std::vector<int> ids;std::vector<u8*> seg;
 struct Mark{int pos;float* data;int next;int gen=-1;u64 sum=0;};std::vector<Mark> marks; // gen: its file on the drive
 std::vector<half> keys,lo,hi;int parked=0;u64 used=0;std::vector<Pic> pics;
 // on the drive: number of its files (-1: none), records both sides share, records the index names
 int file=-1,shared=0,named=0;std::vector<u64> sums;bool away=false; // away: only there
};
struct Engine{
 GG model;Pool pool,rowPool;PleTable ple;Tables tables;
 std::unordered_map<std::string,Mat> mats,rides;std::unordered_map<std::string,float*> vecs;
 Layer L[40];Read last{};Mat* head=nullptr;Mat *pleKey,*pleValue,*pleConv;float *pnKey,*pnQuery,*pnConv;
 Small* s;Large* g;half* arena=nullptr;float* pages;int pageStride;
 u8 **segs;int ctx,groups;float* state;size_t stateFloats=0;float* past;
 cudaStream_t st;cudaEvent_t done;
 // pinned
 Step *hstep,*hdraft;uint16_t* hnext;int* hguess;u8* hple;uint16_t* hemb;int *hout,*htoken,*hsel;Run* hrun;float* hscale;Selection* htop;
 // experts
 static constexpr int Ring=2;static constexpr size_t Slot=1536<<10;
 std::vector<Expert> list,lentList; // lentList: while a long prompt borrows VRAM
 Expert* table;Vram vram;u8 *hostExperts,*stage;size_t resident=0,spill=0,zoneBytes=0,zoneWant=0;u8* zoneHost=nullptr;size_t arenaAt=0,workBytes=0;bool lent=false;int residentCount=0;
 cudaStream_t copy,aside;cudaEvent_t chosen,arrived,up[Ring],spent[Ring];VideoBudget* budget;
 std::vector<double> score=std::vector<double>(10240);double weight=1;long long hits=0,uses=0,swaps=0,pulled=0;FILE* routes=nullptr;
 u64 fetchBytes=0,evictBytes=0;
 bool experimental=false; // set before serving or capturing any CUDA graph
 std::array<u8,10240> hot{};std::atomic<size_t> reserve;
 // for the dashboard, which reads these from its own thread
 struct Count{long long tokens=0,windows=0;double ms=0,chunks=0,read=0,readMs=0;}count;size_t ramBytes=0;std::atomic<int> duty{100};
 void rest(double busy){const int d=duty;if(d<100)Sleep(DWORD(std::min(2000.,busy*(100-d)/d)));}
 // conversations
 std::vector<std::unique_ptr<Chat>> chats;Chat* chat=nullptr;int live=0;bool valid=false,slotsLoaded=false;u64 clock=0;
 std::vector<u8*> freeSegs;std::vector<float*> freeMarks;int markCount=0;
 cudaGraphExec_t graph[W+1]={};int graphGroups[W+1]={};int epoch=1;
 // drafts
 int drafts=0;float minChance=0;Repeat repeat;std::vector<int> copy_;bool copying=false;int copies=0,copyMin=8;long long copied=0,copyRight=0;std::vector<int> guess;int pending=0; // pending: right tokens of the last window the recurrent state has not seen
 Draft* d=nullptr;std::unique_ptr<File> draftFile[2];std::unordered_map<std::string,Mat> dm;std::unordered_map<std::string,float*> dv;Mat draftExperts;Read draftHc[2],draftLast;
 cudaGraphExec_t draftGraph[W+1]={},chain=nullptr;int draftFloor=0,draftEnd=-1;Chat* draftChat=nullptr;long long offered=0,accepted=0;
 // Pinned RAM cannot be paged out, so every large piece asks here first.
 // `ramKeep` is what normally stays free for Windows and other programs;
 // only what the engine cannot run without may go down to RamFloor.
 static constexpr size_t RamFloor=512ull<<20;size_t ramKeep;
 static size_t freeRam(){MEMORYSTATUSEX m{sizeof m};GlobalMemoryStatusEx(&m);return size_t(std::min(m.ullAvailPhys,m.ullAvailPageFile));}
 void* pinLarge(size_t bytes,bool needed=false){
  if(freeRam()<bytes+(needed?RamFloor:ramKeep))return nullptr;
  void* p=nullptr;return cudaHostAlloc(&p,bytes,cudaHostAllocMapped)==cudaSuccess?p:nullptr;
 }
 template<class T>T* pin(size_t n){T* p;cu(cudaHostAlloc((void**)&p,n*sizeof(T),cudaHostAllocMapped));return p;}

 Engine(const std::string& trunk,const std::string& table_,const std::string& profile,int n,size_t reserveBytes,size_t ramKeepBytes,const std::string& mtp="",int draftCount=0,const std::string& dmtp=""):
  model(trunk),pool(7),rowPool(7),ple(table_,model),ctx((n+4095)/4096*4096),ramKeep(std::max(RamFloor,ramKeepBytes)),reserve(reserveBytes){
  auto t0=Clock::now();groups=ctx/4;
  cu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));cu(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));cu(cudaStreamCreateWithFlags(&aside,cudaStreamNonBlocking));cu(cudaEventCreateWithFlags(&chosen,cudaEventDisableTiming));cu(cudaEventCreateWithFlags(&arrived,cudaEventDisableTiming));
  for(int i=0;i<Ring;i++){cu(cudaEventCreateWithFlags(up+i,cudaEventDisableTiming));cu(cudaEventCreateWithFlags(spent+i,cudaEventDisableTiming));}
  for(auto& x:came)cu(cudaEventCreateWithFlags(&x,cudaEventDisableTiming));cu(cudaEventCreateWithFlags(&stageFree,cudaEventDisableTiming));
  if(auto f=getenv("HYPER_ROUTES"))routes=fopen(f,"wb");cu(cudaEventCreateWithFlags(&flatIn,cudaEventDisableTiming));cu(cudaEventCreateWithFlags(&rowsFree,cudaEventBlockingSync|cudaEventDisableTiming));cu(cudaEventCreateWithFlags(&done,cudaEventBlockingSync|cudaEventDisableTiming));
  tables=codebooks();loadDense();wire();
  s=gpu<Small>(1);cu(cudaMemset(s,0,sizeof(Small)));
  size_t most=0;for(auto& l:L){size_t a=0;for(auto m:l.packed)a+=size_t(m->cols)*m->rows;most=std::max(most,a);}
  arenaAt=(sizeof(Large)+4095)/4096*4096;workBytes=(arenaAt+most*sizeof(half)+4095)/4096*4096; // both only serve reading: see lend()
  for(int i=0;i<40;i++){const std::string p="blk."+std::to_string(i)+".ffn_";L[i].gu=model.at(p+"gate_exps.weight").type;L[i].down=model.at(p+"down_exps.weight").type;}
  for(int l=0;l<40;l++)stageBytes=std::max(stageBytes,int(expertBytes(l)+4095)/4096*4096);stage=gpu<u8>(std::max(size_t(StageSlots)*stageBytes,Ring*Group*Slot));
  moves=pin<Swap>(40*Own);moveSize=pin<int>(40*Own);changes=pin<Entry>(4*160*Own);cu(cudaEventCreateWithFlags(&swapped,cudaEventDisableTiming));cu(cudaEventCreateWithFlags(&landed,cudaEventDisableTiming));
  who=gpu<unsigned>(size_t(Wide/32)*groups);cu(cudaMemset(who,0,size_t(Wide/32)*groups*4));seen=gpu<Seen>(size_t(Wide/Few)*Union);seenCount=gpu<int>(Wide/Few);
  spot=gpu<Spot>(ctx);bend=gpu<Bend>(1);cu(cudaMemset(bend,0,sizeof(Bend)));spots={bend,spot};
  pageStride=ctx/Page;pages=gpu<float>(size_t(B)*pageStride);segs=gpu<u8*>(ctx/4096);
  stateFloats=30*size_t(32*128*128+8192*3)+PleRing*8192+AttnLayers*size_t(Raw)*128;
  state=gpu<float>(stateFloats);float* p=state;
  for(auto& l:L)if(!l.attn){l.state=p;p+=32*128*128;l.history=p;p+=8192*3;}
  past=p;p+=PleRing*8192;{int k=0;for(auto& l:L)if(!l.attn)l.pending=s->pending+k++;}
  for(auto& l:L)if(l.attn){
   l.ring=p;p+=Raw*128;l.keys=gpu<half>(size_t(groups)*128);l.lo=gpu<half>(size_t(pageStride)*512);l.hi=gpu<half>(size_t(pageStride)*512);
   l.cache={gpu<int>(groups),gpu<int>(Slots),gpu<int>(Slots),gpu<u8>(size_t(Slots)*Rec),gpu<int>(1+2*Ids)};
  }
  check(size_t(p-state)==stateFloats,"size of the recurrent state");
  hstep=pin<Step>(1);hple=pin<u8>(size_t(N)*2176);hemb=pin<uint16_t>(size_t(N)*2048);hout=pin<int>(W);hdraft=pin<Step>(1);hnext=pin<uint16_t>(W*2048);hguess=pin<int>(2);
  htoken=pin<int>(N*8+4096);hscale=pin<float>(N*8+4096);hrun=pin<Run>((N*8+4096)/16);hsel=pin<int>(320*W);htop=pin<Selection>(N);
  std::cerr<<"Dense and buffers "<<ms(t0)<<" ms\n";
  if(draftCount>0&&!mtp.empty()){loadDraft(mtp,std::min(draftCount,W-1));if(!dmtp.empty())loadFlash(dmtp);}
  loadExperts(profile);sortKinds();
  std::cerr<<"All 40 layers ready "<<ms(t0)<<" ms\n";
 }
 void loadDense(){
  size_t bytes=0;
  for(auto& pair:model.weights){
   auto& key=pair.first;auto& t=pair.second;
   if(t.z>1||key=="token_embd.weight")continue;
   bool vec=t.type==0&&(t.y==1||key.find("ssm_conv1d")!=std::string::npos)&&key.find("ffn_gate_inp_shexp")==std::string::npos;
   if(vec){check(t.span>=4*t.x*t.y,"float weight "+key);vecs[key]=upload((const float*)t.data,t.x*t.y);bytes+=4*t.x*t.y;}
   else{Mat m;if(t.y<16){m.cols=int(t.x);m.rows=int(t.y);m.p=(const u8*)expand(t);}else m=pack(t);mats[key]=m;bytes+=size_t(m.cols)*m.rows/256*packed(m.kind);}
  }
  std::cerr<<"Dense weights "<<(bytes>>20)<<" MiB\n";
 }
 Mat* mat(const std::string& k){auto it=mats.find(k+".weight");check(it!=mats.end(),"Missing "+k);return &it->second;}
 float* vec(const std::string& k){auto it=vecs.find(k);check(it!=vecs.end(),"Missing "+k);return it->second;}
 void wire(){
  int at=0;
  for(int i=0;i<40;i++){
   auto& l=L[i];auto p="blk."+std::to_string(i)+".";l.attn=i%4==3;
   auto m=[&](const char* n){auto x=mat(p+n);if(x->kind!=Half)l.packed.push_back(x);return x;};
   for(int j=0;j<2;j++){std::string h=j?"hc_ffn_":"hc_attn_";l.hc[j]={m((h+"down").c_str()),m((h+"up").c_str()),m((h+"inject").c_str()),vec(p+h+"norm.weight")};
    if(auto& t=model.at(p+h+"inject.weight");t.type==8&&l.hc[j].down->kind==Q8)l.hc[j].ride=&(rides[p+h]=pack(t));}
   if(l.attn){
    l.index=at++;l.q=m("attn_q");l.k=m("attn_k");l.v=m("attn_v");l.out=m("attn_output");l.iq=m("indexer.q_proj");l.ik=m("indexer.k_proj");
    l.qn=vec(p+"attn_q_norm.weight");l.kn=vec(p+"attn_k_norm.weight");l.iqn=vec(p+"indexer.q_norm.weight");l.ikn=vec(p+"indexer.k_norm.weight");
   }else{
    l.qkv=m("attn_qkv");l.gate=m("attn_gate");l.alpha=m("ssm_alpha");l.beta=m("ssm_beta");l.out=m("ssm_out");
    l.conv=vec(p+"ssm_conv1d.weight");l.dt=vec(p+"ssm_dt.bias");l.a=vec(p+"ssm_a");l.norm=vec(p+"ssm_norm.weight");
   }
   l.route=m("ffn_gate_inp");l.share=m("ffn_gate_inp_shexp");l.shGate=m("ffn_gate_shexp");l.shUp=m("ffn_up_shexp");l.shDown=m("ffn_down_shexp");
  }
  last={mat("output_hc_down"),mat("output_hc_up"),nullptr,vec("output_hc_norm.weight")};head=mat("output");
  pleKey=mat("blk.1.ple_key");pleValue=mat("blk.1.ple_value");pleConv=mat("blk.1.ple_conv1d");
  pnKey=vec("blk.1.ple_norm_key.weight");pnQuery=vec("blk.1.ple_norm_query.weight");pnConv=vec("blk.1.ple_norm_conv.weight");
 }
 // Experts sit in VRAM in the order of the profile, the most used first. The
 // last ones also keep a copy in RAM: their room is lent to long prompts.
 // A saved expert remains valid as long as both its ID and offset match.
 std::vector<size_t> savedOffset=std::vector<size_t>(10240,SIZE_MAX);
 void loadExperts(const std::string& profile){
  File ranking(profile);check(ranking.size==24+10240*8&&!memcmp(ranking.data,"STRP",4),"expert profile");
  auto ranks=(const u32*)(ranking.data+24);
  const char* names[]={"gate","up","down"};const Tensor* parts[40][3];
  for(int i=0;i<40;i++){
   for(int k=0;k<3;k++){
    auto& t=model.at("blk."+std::to_string(i)+".ffn_"+names[k]+"_exps.weight");parts[i][k]=&t;
    check(t.z==256&&t.x*t.y==1048576&&t.span>=1048576ull*stride(t.type),"expert shape");
   }
   L[i].gu=parts[i][0]->type;L[i].down=parts[i][2]->type;check(int(parts[i][1]->type)==L[i].gu,"expert types");
  }
  table=gpu<Expert>(10240);
  size_t free,total;cu(cudaMemGetInfo(&free,&total));
  cudaDeviceProp prop;cu(cudaGetDeviceProperties(&prop,0));budget=new VideoBudget(prop.luid);
  long long left=(long long)free;const bool known=budget->left(left);const long long grant=left;left=std::min(left,(long long)free)-(long long)reserve;
  std::cerr<<"VRAM: CUDA reports "<<(free>>20)<<" MiB free, Windows grants "<<(known?std::to_string(grant>>20):"?")<<" MiB, reserve target "<<(reserve>>20)<<" MiB\n";
  check(left>(256ll<<20),"Not enough free VRAM: close other programs that use the graphics card");
  const size_t room=size_t(left)/Vram::Chunk*Vram::Chunk;
  auto size=[&](int l){return size_t(4096)*(2*stride(L[l].gu)+stride(L[l].down));};
  std::vector<int> order(10240);std::vector<size_t> where(10240);std::array<bool,10240> seen{};
  for(int i=0;i<10240;i++){
   int l=ranks[i]&65535,e=ranks[i]>>16;check(l<40&&e<256&&!seen[l*256+e],"profile id");
   int k=l*256+e;seen[k]=true;order[i]=k;
   if(resident+size(l)<=room&&int(residentCount)==i){where[k]=resident;resident+=size(l);hot[k]=1;residentCount=i+1;}
   else{where[k]=spill;spill+=size(l);}
  }
  const size_t zoneMost=workBytes+(groups>Slots?size_t(groups)*Rec:0);check(room>=workBytes+2*Slot,"Not enough free VRAM: close other programs that use the graphics card");
  vram.grow((resident+Vram::Chunk-1)/Vram::Chunk);arena=(half*)vram.base;g=(Large*)(vram.base+workBytes-arenaAt);{const size_t need=spill+zoneMost+2*Slot,have=freeRam();hostExperts=(u8*)pinLarge(need,true);
   ramBytes=need;check(hostExperts,"Not enough free RAM: "+std::to_string(need>>20)+" MiB are needed for experts and "+std::to_string(have>>20)+" MiB are free (512 MiB always stay free). Close other programs");
   std::cerr<<"RAM: "<<(need>>20)<<" MiB pinned for experts, "<<(freeRam()>>20)<<" MiB still free\n";}zoneHost=hostExperts+spill;
  list.resize(10240);
  auto fill=[&](int k,u8* to){for(int p=0;p<3;p++){auto t=parts[k/256][p];size_t n=size_t(4096)*stride(t->type);memcpy(to,t->data+(k&255)*n,n);to+=n;}};
  auto point=[&](int k,const u8* to){size_t n=size_t(4096)*stride(L[k/256].gu);return Expert{to,to+n,to+2*n};};
  // four blocks travel to the card while the next ones are read
  constexpr size_t Block=64<<20;u8* ring=(u8*)pinLarge(4*Block,true);check(ring,"Not enough free RAM to load the model (512 MiB always stay free)");cudaEvent_t ev[4];for(auto& e:ev)cu(cudaEventCreate(&e));
  int i=0,b=0;
  while(i<residentCount){
   int j=i;size_t from=where[order[i]],to=from;while(j<residentCount&&to+size(order[j]/256)-from<=Block)to+=size(order[j++]/256);
   cu(cudaEventSynchronize(ev[b]));const bool save=to<=zoneMost+2*Slot;u8* base=save?zoneHost+from:ring+b*Block;
   pool.each(j-i,[&](size_t n){int k=order[i+n];fill(k,base+(where[k]-from));if(save)savedOffset[k]=where[k];});
   cu(cudaMemcpyAsync(vram.base+from,base,to-from,cudaMemcpyHostToDevice,st));cu(cudaEventRecord(ev[b],st));
   i=j;b=(b+1)&3;
  }
  pool.each(10240,[&](size_t n){int k=order[n];if(!hot[k])fill(k,hostExperts+where[k]);});
  cu(cudaStreamSynchronize(st));cu(cudaFreeHost(ring));for(auto& e:ev)cudaEventDestroy(e);
  for(int k=0;k<10240;k++)list[k]=hot[k]?point(k,vram.base+where[k]):inRam(point(k,hostExperts+where[k]));
  lentList=list;for(int i=0;i<10240;i++)score[order[i]]=.5*(1-i/10240.);
  cu(cudaMemcpy(table,list.data(),10240*sizeof(Expert),cudaMemcpyHostToDevice));
  for(int i=0;i<40;i++)L[i].experts=table+i*256;
  std::cerr<<"Experts: "<<residentCount<<" in VRAM ("<<(resident>>20)<<" MiB), "<<(10240-residentCount)<<" in RAM ("<<(spill>>20)<<" MiB)\n";
 }
 // An address with bit 0 set is in RAM.
 static Expert inRam(Expert e){e.gate=e.gate+1;return e;}
 static bool isRam(const Expert& e){return size_t(e.gate)&1;}
 static const u8* bytesOf(const Expert& e){return (const u8*)(size_t(e.gate)&~size_t(1));}
 size_t expertBytes(int l)const{return size_t(4096)*(2*stride(L[l].gu)+stride(L[l].down));}
 Expert at(int l,const u8* p,bool ram)const{size_t n=size_t(4096)*stride(L[l].gu);Expert e{p,p+n,p+2*n};return ram?inRam(e):e;}
 // Reading a prompt needs working memory that writing does not: its buffers, and
 // for long ones the history. They borrow the front of the expert memory; the
 // experts there continue from RAM until giveBack.
 void lend(int history,int batch){
  if(lent)return;zoneWant=workBytes+size_t(history)*Rec;
  if(!history)zoneWant-=size_t(N-batch)*8192*sizeof(float);cu(cudaStreamSynchronize(st));
  check(resident>=zoneWant+Slot,"Not enough free VRAM to read this prompt: close other programs that use the graphics card");
  // the front is lent, so that blocks can still go back to Windows from the end
  zoneBytes=zoneWant;for(int k=0;k<10240;k++)if(!isRam(list[k])){size_t p=list[k].gate-vram.base;if(p<zoneWant)zoneBytes=std::max(zoneBytes,p+expertBytes(k/256));}
  // The model weights are immutable. The pinned loan buffer already holds
  // the previous layout, so only new occupants need a trip back to RAM.
  lentList=list;
  std::vector<size_t> next(10240,SIZE_MAX);
  auto previous=std::move(savedOffset);
  savedOffset.assign(10240,SIZE_MAX);
  for(int k=0;k<10240;k++)if(!isRam(list[k])&&list[k].gate<vram.base+zoneBytes){
   const size_t offset=list[k].gate-vram.base;
   if(previous[k]!=offset)cu(cudaMemcpyAsync(zoneHost+offset,list[k].gate,expertBytes(k/256),cudaMemcpyDeviceToHost,st));
   next[k]=offset;
   lentList[k]=at(k/256,zoneHost+offset,true);
  }
  cu(cudaStreamSynchronize(st));
  savedOffset.swap(next);
  cu(cudaMemcpy(table,lentList.data(),10240*sizeof(Expert),cudaMemcpyHostToDevice));lent=true;
 }
 void giveBack(){if(!lent)return;cu(cudaMemcpyAsync(vram.base,zoneHost,zoneBytes,cudaMemcpyHostToDevice,st));cu(cudaMemcpyAsync(table,list.data(),10240*sizeof(Expert),cudaMemcpyHostToDevice,st));cu(cudaStreamSynchronize(st));lent=false;}
 // An expert from RAM trades places with one of the same layer in VRAM, so
 // pinned RAM only ever holds what is not on the card.
 // Swaps between windows: the expert is already in the stage, so it changes
 // places with the coldest one on the card. That one is written to the RAM the
 // first came from while the next window runs, and until then used from the stage.
 int stageBytes=0,side=0;Swap* moves;int* moveSize;Entry* changes;int changeAt=0;cudaEvent_t swapped,landed;
 std::vector<int> flying;std::vector<u8> fly=std::vector<u8>(10240);
 void tell(const std::vector<Entry>& v){
  if(v.empty())return;Entry* to=changes+size_t(changeAt)*160*Own;changeAt=(changeAt+1)&3;std::copy(v.begin(),v.end(),to);
  retable<<<(v.size()+31)/32,32,0,st>>>(table,to,int(v.size()));
 }
 void arrive(std::vector<Entry>& v){
  if(flying.empty())return;cu(cudaEventSynchronize(landed));for(int k:flying){fly[k]=0;v.push_back({k,list[k]});}flying.clear();
 }
 void land(){if(flying.empty())return;std::vector<Entry> v;arrive(v);tell(v);cu(cudaStreamSynchronize(st));}
 // Windows moves the VRAM budget whenever another program needs the card. The
 // last 64 MiB block then goes back and its experts continue from RAM; when
 // there has been room for a while, they return the same way.
 struct Parked{u8* ram;size_t bytes;};std::vector<Parked> parked;Clock::time_point roomy=Clock::now(),looked=Clock::now()-std::chrono::hours(1);
 bool giveBlock(){
  land();
  if(vram.blocks.size()<=std::max<size_t>(4,(lent?zoneBytes:workBytes+2*Slot)/Vram::Chunk+1))return false;
  const size_t end=vram.bytes()-Vram::Chunk;size_t from=resident;std::vector<int> go;
  for(int k=0;k<10240;k++)if(!isRam(list[k])){size_t p=list[k].gate-vram.base;if(p+expertBytes(k/256)>end){go.push_back(k);from=std::min(from,p);}}
  const size_t n=resident-from;
  if(n){
   u8* ram=nullptr;while(!(ram=(u8*)pinLarge(n))&&dropParked());if(!ram)ram=(u8*)pinLarge(n,true);if(!ram)return false; // Windows would page the same bytes to RAM, only slower
   cu(cudaMemcpy(ram,vram.base+from,n,cudaMemcpyDeviceToHost));
   for(int k:go)lentList[k]=list[k]=at(k/256,ram+(list[k].gate-vram.base-from),true);
   parked.push_back({ram,n});resident=from;
  }else parked.push_back({nullptr,0});
  vram.shrink();return true;
 }
 bool takeBlock(){
  if(parked.empty()&&spill==0)return false;land();try{vram.grow(1);}catch(...){return false;}
  if(parked.empty()){ // started on a busy card: the most used experts from RAM move into the new room
   std::vector<int> away;for(int k=0;k<10240;k++)if(isRam(list[k]))away.push_back(k);if(away.empty()){vram.shrink();spill=0;return false;}
   std::sort(away.begin(),away.end(),[&](int a,int b){return score[a]>score[b];});
   for(int k:away){const size_t n=expertBytes(k/256);if(resident+n>vram.bytes())break;
    cu(cudaMemcpyAsync(vram.base+resident,bytesOf(list[k]),n,cudaMemcpyHostToDevice,st));lentList[k]=list[k]=at(k/256,vram.base+resident,false);resident+=n;}
   cu(cudaStreamSynchronize(st));return true;
  }
  Parked b=parked.back();parked.pop_back();if(!b.bytes)return true;
  cu(cudaMemcpy(vram.base+resident,b.ram,b.bytes,cudaMemcpyHostToDevice));
  for(int k=0;k<10240;k++)if(isRam(list[k])){const u8* p=bytesOf(list[k]);if(p>=b.ram&&p<b.ram+b.bytes)lentList[k]=list[k]=at(k/256,vram.base+resident+(p-b.ram),false);}
  resident+=b.bytes;cu(cudaFreeHost(b.ram));return true;
 }
 long long headroom(){
  long long left;
  if(budget->left(left))return left; // signed: the Windows budget can shrink below current usage
  size_t available,total;cu(cudaMemGetInfo(&available,&total));return (long long)available;
 }
 long long lastReserve=-1;
 bool trimBlocked=false;
 void balance(){ // between tokens, between prompt layers and while idle
  const long long target=(long long)reserve.load();
  if(target!=lastReserve){lastReserve=target;roomy=Clock::now();trimBlocked=false;}
  else if(ms(looked)<(trimBlocked?500:50))return;
  looked=Clock::now();
  const long long before=headroom();
  constexpr long long block=Vram::Chunk;
  // Release past the target by one block. Only reclaim space after two
  // seconds with enough room to leave two spare blocks after each growth.
  const bool trim=before<target;
  if(before<target+3*block)roomy=looked;
  if(!trim){
   trimBlocked=false;
   if((parked.empty()&&!spill)||before<target+3*block||ms(roomy)<2000)return;
  }
  cu(cudaStreamSynchronize(st));cu(cudaStreamSynchronize(copy));
  int moved=0;
  if(trim){
   const long long need=target+block-before;
   while(moved<8&&moved*block<need){
    if(!giveBlock()){
     if(!trimBlocked)std::cerr<<"VRAM reserve limited by active workspace or available RAM\n";
     trimBlocked=true;break;
    }
    trimBlocked=false;++moved;
   }
  }else{
   while(moved<4&&before-(moved+1)*block>=target+2*block){
    if(!takeBlock()){roomy=Clock::now();break;}
    ++moved;
   }
  }
  if(moved){
   cu(cudaMemcpy(table,(lent?lentList:list).data(),10240*sizeof(Expert),cudaMemcpyHostToDevice));
   std::cerr<<"VRAM for experts now "<<(vram.bytes()>>20)<<" MiB, headroom "<<(before>>20)<<" -> "<<(headroom()>>20)
            <<" MiB, target "<<(target>>20)<<" MiB, RAM free "<<(freeRam()>>20)<<" MiB\n";
  }
 }
 // Layers whose experts have the same formats share their places on the card
 // (tests/policy.js: 7 % fewer fetches than with a fixed number per layer).
 static constexpr double Decay=.985; // per token
 int kinds[40],kindCount=0;
 void sortKinds(){for(int l=0;l<40;l++){kinds[l]=-1;for(int m=0;m<l;m++)if(L[m].gu==L[l].gu&&L[m].down==L[l].down)kinds[l]=kinds[m];if(kinds[l]<0)kinds[l]=kindCount++;}}
 // The `want[kind]` least used experts on the card, coldest first.
 std::vector<std::vector<int>> cold;
 void coldest(const int* want){
  cold.resize(kindCount);for(auto& c:cold)c.clear();
  for(int l=0;l<40;l++)if(want[kinds[l]]){auto& c=cold[kinds[l]];for(int k=l*256;k<l*256+256;k++)if(!isRam(list[k]))c.push_back(k);}
  for(int i=0;i<kindCount;i++){auto& c=cold[i];const size_t n=std::min(c.size(),size_t(want[i]));std::partial_sort(c.begin(),c.begin()+n,c.end(),[&](int a,int b){return score[a]<score[b];});c.resize(n);}
 }
 void adapt(int rows,int n){ // after each window: recent use decides who stays on the card
  if(routes)for(int t=0;t<rows;t++)for(int l=0;l<40;l++)fwrite(hsel+l*8*W+t*8,4,8,routes);
  weight/=pow(Decay,rows);if(weight>1e9){for(auto& x:score)x/=weight;weight=1;}
  struct Came{int k;u8* at;};Came came[40*Own];int c=0;
  for(int l=0;l<40;l++){
   int seen[8*W],m=0;
   for(int j=0;j<8*n;j++){
    const int k=l*256+hsel[l*8*W+j];const bool here=!isRam(list[k])||fly[k];
    if(j<8*rows){score[k]+=weight;uses++;hits+=here;}
    if(here||std::find(seen,seen+m,k)!=seen+m)continue;
    if(m<Own)came[c++]={k,stage+size_t(stageSlot(side,l,m))*stageBytes};seen[m++]=k;pulled++;fetchBytes+=expertBytes(l);
   }
  }
  std::vector<Entry> v;arrive(v);int go=0,want[40]={},used[40]={};for(int j=0;j<c;j++)want[kinds[came[j].k/256]]++;coldest(want);struct Back{void* to;const u8* from;size_t n;};Back back[40*Own];
  for(int j=0;j<c;j++){
   const int in=came[j].k,l=in/256,q=kinds[l];if(used[q]>=int(cold[q].size()))continue;
   const int out=cold[q][used[q]];if(score[in]<=score[out])continue;used[q]++; // each place at most once: all exchanges run together
   const u8 *ram=bytesOf(list[in]),*card=list[out].gate;const size_t bytes=expertBytes(l);evictBytes+=bytes;
   moves[go]={came[j].at,(u8*)card};moveSize[go]=int(bytes/16);back[go++]={(void*)ram,came[j].at,bytes};
   list[in]=at(l,card,false);list[out]=at(l,ram,true);v.push_back({in,list[in]});v.push_back({out,at(l,came[j].at,false)}); // same formats, so the same offsets
   flying.push_back(out);fly[out]=1;swaps++;
  }
  // an expert can land and leave again in one go: the last word counts
  std::vector<Entry> w;for(size_t i=0;i<v.size();i++){bool later=false;for(size_t j=i+1;j<v.size();j++)later|=v[j].at==v[i].at;if(!later)w.push_back(v[i]);}
  tell(w);
  if(go){
   // The previous target has finished. MTP owns separate weights, so move
   // target experts on the idle fetch stream while the first draft runs.
   cudaStream_t moveStream=experimental?aside:st;
   exchange<<<dim3(go,16),256,0,moveStream>>>(moves,moveSize);cu(cudaEventRecord(swapped,moveStream));cu(cudaStreamWaitEvent(copy,swapped,0));
   for(int j=0;j<go;j++)cu(cudaMemcpyAsync(back[j].to,back[j].from,back[j].n,cudaMemcpyDeviceToHost,copy));cu(cudaEventRecord(landed,copy));
   if(experimental)cu(cudaStreamWaitEvent(st,swapped,0));
  }
  side^=1;
 }
 void settleIn(int most){ // after a prompt: the experts it used move in at once, the largest gains first
  land();int want[40];std::fill(want,want+40,most);coldest(want);std::vector<std::vector<int>> hot(kindCount);
  for(int k=0;k<10240;k++)if(isRam(list[k]))hot[kinds[k/256]].push_back(k);
  struct Pair{int in,out;double gain;};std::vector<Pair> v;
  for(int q=0;q<kindCount;q++){
   auto& h=hot[q];const size_t n=std::min(h.size(),cold[q].size());std::partial_sort(h.begin(),h.begin()+n,h.end(),[&](int a,int b){return score[a]>score[b];});
   for(size_t i=0;i<n;i++){const double in=score[h[i]],out=score[cold[q][i]];if(in<=out*1.25)break;v.push_back({h[i],cold[q][i],in-out});}
  }
  std::sort(v.begin(),v.end(),[](const Pair& a,const Pair& b){return a.gain>b.gain;});if(int(v.size())>most)v.resize(most);
  // The two copy engines can transfer different experts in opposite
  // directions. Each staging bank stays live until its evictions finish.
  constexpr int Batch=16;
  for(size_t off=0;off<v.size();off+=Batch){
   const int r=(off/Batch)%Ring;
   const size_t end=std::min(v.size(),off+Batch);
   u8* bank=stage+r*Batch*Slot;
   cu(cudaStreamWaitEvent(st,spent[r],0));
   for(size_t j=off;j<end;j++){
    const auto& p=v[j];
    cu(cudaMemcpyAsync(bank+(j-off)*Slot,list[p.out].gate,expertBytes(p.out/256),cudaMemcpyDeviceToDevice,st));
   }
   for(size_t j=off;j<end;j++){
    const auto& p=v[j];const int l=p.in/256;
    const u8 *card=list[p.out].gate,*ram=bytesOf(list[p.in]);
    cu(cudaMemcpyAsync((void*)card,ram,expertBytes(l),cudaMemcpyHostToDevice,st));
    list[p.in]=at(l,card,false);list[p.out]=at(l,ram,true);swaps++;
   }
   cu(cudaEventRecord(up[r],st));cu(cudaStreamWaitEvent(copy,up[r],0));
   for(size_t j=off;j<end;j++){
    const int k=v[j].out;
    cu(cudaMemcpyAsync((void*)bytesOf(list[k]),bank+(j-off)*Slot,expertBytes(k/256),cudaMemcpyDeviceToHost,copy));
   }
   cu(cudaEventRecord(spent[r],copy));
  }
  cu(cudaStreamSynchronize(copy));
  cu(cudaMemcpyAsync(table,list.data(),10240*sizeof(Expert),cudaMemcpyHostToDevice,st));
 }

 // ---------------------------------------------------------------- one token
 Dot dot(Mat* m,const float* x,float* y){return {m->p,x,y,m->mul,m->rows,m->rows,short(m->cols),u8(m->kind),0};}
 void run(int n,std::initializer_list<Dot> d){Dots s{};for(auto& x:d)s.d[s.n++]=x;launchDots(s,n,st);}
 // The residual update of the block before is still open when a read starts: both in one pass.
 void readFew(const Read& h,bool open,float* r,int n){
  if(open)turn<<<dim3(4,n),256,0,st>>>(r,s->y,s->inj,h.norm,s->xn);else norm<<<4*n,256,0,st>>>(r,h.norm,s->xn,2048,2048,4);
  launchSqueeze(*h.down,h.ride?h.ride:h.inject,s->xn,s->lo,s->inj,n,st);launchRaise(*h.up,s->lo,s->xn,s->x,n,st);
 }
 Host host(const Layer& l){return {segs,l.index};}
 void record(int cap,int n){ // everything a window of n tokens needs, replayed as one CUDA graph
  Step* step=&s->step;const int width=cap;
  cu(cudaMemcpyAsync(step,hstep,sizeof(Step),cudaMemcpyHostToDevice,st));
  start<<<32*n,256,0,st>>>(s->r,hemb);
  for(int i=0;i<40;i++){
   auto& l=L[i];
   if(i==1){
    inject<<<32*n,256,0,st>>>(s->r,s->y,s->inj);
    pleRows<<<8*n,256,0,st>>>(hple,s->ple);run(n,{dot(pleKey,s->ple,s->a),dot(pleValue,s->ple,s->b)});
    norm<<<4*n,256,0,st>>>(s->a,pnKey,s->a,2048,2048,4);norm<<<4*n,256,0,st>>>(s->r,pnQuery,s->c,2048,2048,4);
    pleApply<<<dim3(4,n),256,0,st>>>(s->a,s->c,s->b,s->d);norm<<<4*n,256,0,st>>>(s->d,pnConv,s->c,2048,2048,4);
    windowPle<<<dim3(32,n),256,0,st>>>(s->r,past,s->c,s->d,(const half*)pleConv->p,step);
   }
   readFew(l.hc[0],i>1,s->r,n);if(f)for(int k=0;k<4;k++)if(FlashFrom[k]==i)keepFeature<<<n,256,0,st>>>(s->x,f->feature+k*2048);
   if(!l.attn){
    run(n,{dot(l.qkv,s->x,s->a),dot(l.gate,s->x,s->b),dot(l.alpha,s->x,s->c),dot(l.beta,s->x,s->d)});
    windowConv<<<64,128,0,st>>>(l.history,l.conv,s->a,s->f,l.pending,n,step);
    windowScan<<<dim3(32,32),128,0,st>>>(l.pending,s->f,s->c,s->d,l.dt,l.a,s->e,n,l.state,step);
    remember<<<dim3(32,n),256,0,st>>>(l.pending,s->f,s->c,s->d);
    postScan<<<32*n,128,0,st>>>(s->e,s->b,l.norm);run(n,{dot(l.out,s->e,s->y)});
   }else{
    run(n,{dot(l.q,s->x,s->a),dot(l.k,s->x,s->b),dot(l.v,s->x,s->c),dot(l.iq,s->x,s->iq),dot(l.ik,s->x,s->ik)});
    norm<<<16*n,256,0,st>>>(s->a,l.qn,s->a,256,512,1);norm<<<2*n,256,0,st>>>(s->b,l.kn,s->b,256,256,1);norm<<<4*n,128,0,st>>>(s->iq,l.iqn,s->iq,128,128,1);
    rope<<<dim3(6,n),128,0,st>>>(s->a,s->b,s->iq,step,0,spots);
    store<<<dim3(4,n),64,0,st>>>(s->b,s->c,host(l),step,0,l.cache.data,l.cache.map);
    keepRaw<<<n,128,0,st>>>(s->ik,l.ring,step,0);pool_<<<(n>4?2:1),128,0,st>>>(l.ring,l.ikn,l.keys,step,0,n,spots);
    if(cap*4>Dense){
     bounds<<<dim3(1,2),256,0,st>>>(host(l),nullptr,l.lo,l.hi,step,0,n);
     scoreOne<<<dim3(std::min(1024,(cap+7)/8),n),256,0,st>>>(s->iq,l.keys,s->scores,step,width);
     pageScore<<<dim3(std::max(1,cap/64/4),n),128,0,st>>>(s->a,l.lo,l.hi,pages,step,0,pageStride);
    }
    choose<<<n,512,4*(256+cap/32+1),st>>>(s->scores,width,pages,pageStride,step,0,s->ids,s->counts);
    cachedAttention(s->a,s->ids,s->counts,l.cache,host(l),s->part,step,n,st);
    settle<<<dim3(16,n),256,0,st>>>(s->a,s->part,s->d,64);run(n,{dot(l.out,s->d,s->y)});
   }
   show("y",i,s->y,2048);readFew(l.hc[1],true,s->r,n);
   run(n,{dot(l.shGate,s->x,s->a),dot(l.shUp,s->x,s->b),dot(l.route,s->x,s->routes),dot(l.share,s->x,s->share)});
   topEight<<<n,256,0,st>>>(s->routes,s->top,hsel+i*8*W);
   const int gu=4096*stride(l.gu),down=4096*stride(l.down);
   place<<<1,8*W,0,st>>>(l.experts,s->top,s->where,s->slot,&s->late,stage,stageBytes,gu,i,8*n,step);
   // While experts come from RAM the card works on the ones it has, and on the shared expert.
   cu(cudaEventRecord(chosen,st));cu(cudaStreamWaitEvent(aside,chosen,0));pull<<<10,256,0,aside>>>(l.experts,s->top,s->slot,stage,stageBytes,(2*gu+down)/16,8*n);cu(cudaEventRecord(arrived,aside));
   quantize<<<8*n,64,0,st>>>(s->x,s->input);
   launchIq<false,Here>(s->where,s->input,s->gu,tables,l.gu,8*n,st,&s->late);sharedEnd(l.shDown,n);
   cu(cudaStreamWaitEvent(st,arrived,0));launchIq<false,Fetched>(s->where,s->input,s->gu,tables,l.gu,8*n,st,&s->late);
   expertAct<<<16*n,256,0,st>>>(s->gu,s->act);quantize<<<16*n,64,0,st>>>(s->act,s->hidden);
   launchIq<true>(s->where,s->hidden,s->answers,tables,l.down,8*n,st);
   mixEnd(n);
   show("m",i,s->y,2048);
  }
  finish(true,n);
 }
 void mlpEnd(Mat* down,int n){sharedEnd(down,n);mixEnd(n);}
 void sharedEnd(Mat* down,int n){activate<<<2*n,256,0,st>>>(s->c,s->a,s->b);run(n,{dot(down,s->c,s->y)});}
 void mixEnd(int n){combine<<<dim3(8,n),256,0,st>>>(s->answers,s->top,s->y,s->share);
 }
 void finish(bool open,int n){
  readFew(last,open,s->r,n);if(f&&open)keepFeature<<<n,256,0,st>>>(s->x,f->feature+4*2048);run(n,{dot(head,s->x,s->logits)});
  bestPart<<<dim3(32,n),256,0,st>>>(s->logits,s->best,vocab,vocab,0);bestAll<<<n,32,0,st>>>(s->best,256,hout);
  cu(cudaGetLastError());
 }
 double spentOn[7]={};
 void verify(){ // HYPER_VERIFY=1: every expert, wherever it is now, against the model file
  land();cu(cudaStreamSynchronize(st));cu(cudaStreamSynchronize(copy));std::vector<u8> a(stageBytes);std::vector<Expert> seen(10240);cu(cudaMemcpy(seen.data(),table,10240*sizeof(Expert),cudaMemcpyDeviceToHost));int bad=0,lost=0;
  for(int k=0;k<10240;k++){
   const size_t n=expertBytes(k/256);cu(cudaMemcpy(a.data(),isRam(list[k])?bytesOf(list[k]):list[k].gate,n,cudaMemcpyDefault));const u8* p=a.data();bool ok=true;
   for(const char* name:{"gate","up","down"}){auto& t=model.at("blk."+std::to_string(k/256)+".ffn_"+name+"_exps.weight");const size_t m=size_t(4096)*stride(t.type);ok&=!memcmp(p,t.data+(k&255)*m,m);p+=m;}
   bad+=!ok;lost+=seen[k].gate!=list[k].gate;
  }
  std::cerr<<"Verified 10240 experts: "<<bad<<" damaged, "<<lost<<" misplaced\n";
 }
 void report(){ // where the writing time went, per window
  if(!count.windows)return;const char* names[]={"embed","ple","launch","card","adapt","draft","balance"};std::cerr<<"Per window of "<<double(count.tokens)/count.windows<<" tokens, ms:";
  if(d){std::cerr<<" [DMTP right by place";for(int t=1;t<W;t++)std::cerr<<' '<<placeHit[t]<<'/'<<tries[t];std::cerr<<"]";}
  for(int i=0;i<7;i++)std::cerr<<' '<<names[i]<<' '<<spentOn[i]/count.windows;
  std::cerr<<"; experts used "<<double(uses)/count.windows<<", fetched "<<double(pulled)/count.windows<<", moved in "<<double(swaps)/count.windows<<"; copied drafts "<<copyRight<<" right of "<<copied<<'\n';
  std::cerr<<"Decode expert MiB/token: fetched "<<fetchBytes/(1048576.*count.tokens)<<", evicted "<<evictBytes/(1048576.*count.tokens)<<"\n";
 }
 void flush(){ // the recurrent state catches up with `live`
  land();if(!pending)return;*hstep={live,++epoch,pending,0};pending=0;Step* step=&s->step;cu(cudaMemcpyAsync(step,hstep,sizeof(Step),cudaMemcpyHostToDevice,st));
  for(auto& l:L)if(!l.attn){windowConv<<<64,128,0,st>>>(l.history,l.conv,s->a,s->f,l.pending,0,step);windowScan<<<dim3(32,32),128,0,st>>>(l.pending,s->f,s->c,s->d,l.dt,l.a,s->e,0,l.state,step);}
  cu(cudaGetLastError());cu(cudaStreamSynchronize(st));
 }
 // ---------------------------------------------------------------- drafts
 void loadDraft(const std::string& dir,int count){
  auto t0=Clock::now();draftFile[0]=std::make_unique<File>(dir+"/dense.bin");draftFile[1]=std::make_unique<File>(dir+"/experts.bin");
  std::ifstream list(dir+"/dense.txt");std::string name,type;u64 rows,cols,at,bytes;
  while(list>>name>>type>>rows>>cols>>at>>bytes){
   check(at<=draftFile[0]->size&&bytes<=draftFile[0]->size-at,"draft layer bounds");Tensor t;t.data=draftFile[0]->data+at;t.x=cols;t.y=rows;t.span=bytes;
   if(type=="f32"){check(bytes>=cols*4,"draft norm");dv[name]=upload((const float*)t.data,cols);continue;}
   t.type=type=="q8_0"?8:type=="bf16"?30:9999;
   if(rows<16&&t.type==30){Mat m;m.cols=int(cols);m.rows=int(rows);m.p=(const u8*)expand(t);dm[name]=m;}else dm[name]=pack(t);
  }
  auto m=[&](const std::string& n){auto i=dm.find(n+".weight");check(i!=dm.end(),"draft layer: "+n);return &i->second;};
  auto hc=[&](const std::string& n,bool in){return Read{m(n+".input_mix_weight_down"),m(n+".input_mix_weight_up"),in?m(n+".block_inject_weight"):nullptr,dv.at(n+".hc_norm.weight")};};
  draftHc[0]=hc("attn_hyper_connection",true);draftHc[1]=hc("mlp_hyper_connection",true);draftLast=hc("hyper_connection_mixer",false);
  std::ifstream info(dir+"/experts.txt");std::string all((std::istreambuf_iterator<char>(info)),{});check(all.find("gu_type 12")!=std::string::npos&&all.find("d_type 12")!=std::string::npos,"draft expert type");
  Tensor t;t.data=draftFile[1]->data;t.x=256;t.y=256ull*ExpertBlocks;t.type=12;t.span=draftFile[1]->size;draftExperts=pack(t);
  d=gpu<Draft>(1);cu(cudaMemset(d,0,sizeof(Draft)));draftFile[0].reset();draftFile[1].reset();drafts=count;
  std::cerr<<"Draft layer "<<ms(t0)<<" ms, "<<count<<" drafts per window\n";
 }
 // Positions step.pos.. of the draft layer. `from`: streams behind the last layer, or its own.
 void draftBody(const float* from,int n,bool answer){
  cu(cudaMemcpyAsync(&d->step,hdraft,sizeof(Step),cudaMemcpyHostToDevice,st));Mat* mat;auto m=[&](const char* k){return mat=&dm.at(std::string(k)+".weight");};
  embed<<<8*n,256,0,st>>>(hnext,s->ple);norm<<<n,256,0,st>>>(s->ple,dv.at("pre_fc_norm_embedding.weight"),s->ple,2048,2048,1);run(n,{dot(m("fc_embedding"),s->ple,s->b)});
  norm<<<n,256,0,st>>>(from,dv.at("pre_fc_norm_hidden.weight"),s->xn,8192,8192,1);for(int t=0;t<n;t++)run(4,{dot(m("fc_hidden"),s->xn+t*8192,s->a+t*8192)});
  blend<<<dim3(32,n),256,0,st>>>(s->a,s->b,d->r);
  readFew(draftHc[0],false,d->r,n);
  run(n,{dot(m("self_attn.q_proj"),s->x,s->a),dot(m("self_attn.k_proj"),s->x,s->b),dot(m("self_attn.v_proj"),s->x,s->c)});
  norm<<<16*n,256,0,st>>>(s->a,dv.at("self_attn.q_norm.weight"),s->a,256,512,1);norm<<<2*n,256,0,st>>>(s->b,dv.at("self_attn.k_norm.weight"),s->b,256,256,1);
  rope<<<dim3(5,n),128,0,st>>>(s->a,s->b,s->iq,&d->step,0,spots);draftStore<<<n,512,0,st>>>(s->b,s->c,d);
  // Earlier rows only populate the draft KV ring. Only the final accepted
  // row needs an attention result, residual update and expert projection.
  if(!answer)return;
  if(n>1)pick<<<32,256,0,st>>>(d->r,s->inj,n-1);
  n=1;
  draftAttend<<<16,256,0,st>>>(s->a,d,s->d);run(n,{dot(m("self_attn.o_proj"),s->d,s->y)});
  readFew(draftHc[1],true,d->r,n);
  run(n,{dot(m("mlp.shared_expert.gate_proj"),s->x,s->a),dot(m("mlp.shared_expert.up_proj"),s->x,s->b),dot(m("mlp.gate"),s->x,s->routes),dot(m("mlp.shared_expert_gate"),s->x,s->share)});
  topEight<<<n,256,0,st>>>(s->routes,s->top,nullptr);
  draftDot<false><<<dim3(256,8*n),128,0,st>>>(draftExperts.p,s->top,s->x,s->gu,draftExperts.mul);expertAct<<<16*n,256,0,st>>>(s->gu,s->act);
  draftDot<true><<<dim3(512,8*n),128,0,st>>>(draftExperts.p,s->top,s->act,s->answers,draftExperts.mul);
  mlpEnd(m("mlp.shared_expert.down_proj"),n);inject<<<32*n,256,0,st>>>(d->r,s->y,s->inj);
  // guesses come from the frequent part of the vocabulary and the control tokens
  constexpr int Common=98304,Control=248040;readFew(draftLast,false,d->r,1);
  if(f)keepFeature<<<1,256,0,st>>>(s->x,f->hidden);
  Dot a=dot(head,s->x,s->logits),b=a;const size_t row=size_t(head->cols)/256*packed(head->kind);a.rows=Common;b.rows=vocab-Control;b.p+=row*Control;b.y+=Common;run(1,{a,b});
  constexpr int n0=Common+vocab-Control;bestPart<<<32,256,0,st>>>(s->logits,s->best,n0,Common,Control-Common);bestAll<<<1,32,0,st>>>(s->best,256,&d->guess);
  chancePart<<<32,256,0,st>>>(s->logits,&d->guess,s->scores,n0,Common,Control-Common);chance<<<1,32,0,st>>>(s->scores,256,(float*)&d->sure);
  cu(cudaMemcpyAsync(hguess,&d->guess,8,cudaMemcpyDeviceToHost,st));cu(cudaGetLastError());
 }
 // ---------------------------------------------------------------- DMTP
 Flash* f=nullptr;half* tail=nullptr;Step *hflash=nullptr,*hblock=nullptr;uint16_t* hfill=nullptr;int* hfirst=nullptr;Guess* hwalk=nullptr;float flashSure=.5f;int flashMost=W-1;
 cudaGraphExec_t absorbGraph[W+1]={},flashGraph[Free+1]={};Chat* flashChat=nullptr;int flashFloor=0,flashEnd=-1;long long flashed=0,flashRight=0;bool flashing=false;
 struct FlashLayer{Read hc[2];Mat q,k,v,out,gate,conv[2],mg,mu,md;float *qn,*kn,*base[2];}fl[FlashLayers];Mat fFc,fDown,fUp,fHid,fBefore,fAfter;float *fNorm,*fPre;Read fLast;std::unordered_map<std::string,Mat> fm;
 void loadFlash(const std::string& path){
  auto t0=Clock::now();GG file(path);auto m=[&](const std::string& n){return pack(file.at(n+".weight"));};auto v=[&](const std::string& n){auto& t=file.at(n);check(t.type==0&&t.span>=t.x*t.y*t.z*4,"DMTP "+n);return upload((const float*)t.data,t.x*t.y*t.z);};
  auto hc=[&](const std::string& p,bool in){auto keep=[&](const char* k){return &(fm[p+k]=m(p+k));};Mat *a=keep("down"),*b=keep("up"),*c=in?keep("inject"):nullptr;return Read{a,b,c,v(p+"norm.weight")};};
  for(int i=0;i<FlashLayers;i++){auto& l=fl[i];const std::string p="blk."+std::to_string(i)+".";l.hc[0]=hc(p+"hc_attn_",true);l.hc[1]=hc(p+"hc_ffn_",true);
   l.q=m(p+"attn_q");l.k=m(p+"attn_k");l.v=m(p+"attn_v");l.out=m(p+"attn_output");l.gate=m(p+"attn_output_gate");l.conv[0]=m(p+"attn_conv_proj");l.conv[1]=m(p+"ffn_conv_proj");
   l.mg=m(p+"ffn_gate");l.mu=m(p+"ffn_up");l.md=m(p+"ffn_down");l.qn=v(p+"attn_q_norm.weight");l.kn=v(p+"attn_k_norm.weight");l.base[0]=v(p+"attn_conv_base");l.base[1]=v(p+"ffn_conv_base");}
  fFc=m("fc");fNorm=v("enc.output_norm.weight");fPre=v("mtp_prefix_norm.weight");
  fDown=m("mtp_prefix_down");fUp=m("mtp_prefix_up");fHid=m("selector_hidden");fLast=hc("output_hc_",false);
  // about a hundred rows of the two tables are read per window: they stay in RAM
  auto table=[&](const char* n){Mat a=m(n);const size_t bytes=size_t(a.rows)*packed(a.kind);check(a.kind==Q8&&a.cols==256,"DMTP table");u8* h=pin<u8>(bytes);cu(cudaMemcpy(h,a.p,bytes,cudaMemcpyDeviceToHost));cu(cudaFree((void*)a.p));a.p=h;return a;};
  fBefore=table("selector_predecessor");fAfter=table("selector_successor");
  f=gpu<Flash>(1);cu(cudaMemset(f,0,sizeof(Flash)));tail=pin<half>(size_t(4)*Tail*2048);hflash=pin<Step>(1);hblock=pin<Step>(1);hfill=pin<uint16_t>(Block*2048);hfirst=pin<int>(1);hwalk=pin<Guess>(Free);
  for(int t=2;t<Block;t++)memcpy(hfill+t*2048,embedRow(FlashMask+t-2),4096);
  std::cerr<<"DMTP "<<ms(t0)<<" ms, "<<(sizeof(Flash)>>20)<<" MiB working memory\n";
 }
 // The past of the block: rows of features become keys and values of each layer.
 void absorbBody(int n){
  cu(cudaMemcpyAsync(&f->step,hflash,sizeof(Step),cudaMemcpyHostToDevice,st));run(n,{dot(&fFc,f->feature,s->a)});norm<<<n,256,0,st>>>(s->a,fNorm,s->ple,2048,2048,1);
  for(int i=0;i<FlashLayers;i++){auto& l=fl[i];run(n,{dot(&l.k,s->ple,s->b),dot(&l.v,s->ple,s->c)});norm<<<2*n,256,0,st>>>(s->b,l.kn,s->b,256,256,1);
   flashRope<<<dim3(1,n),128,0,st>>>(nullptr,s->b,0,&f->step,0,spots);flashStore<<<n,512,0,st>>>(s->b,s->c,f->key[i],f->value[i],&f->step,0);}
  cu(cudaGetLastError());
 }
 void flashBody(int rows){
  const int n=rows+2;const Step* step=&f->step;cu(cudaMemcpyAsync(&f->step,hblock,sizeof(Step),cudaMemcpyHostToDevice,st));
  start<<<32*n,256,0,st>>>(f->r,hfill);norm<<<1,256,0,st>>>(f->hidden,fPre,s->a,2048,2048,1);run(1,{dot(&fDown,s->a,s->b)});
  run(1,{dot(&fUp,s->b,f->extra)});flashExtra<<<4,256,0,st>>>(f->r,f->extra);
  for(int i=0;i<FlashLayers;i++){auto& l=fl[i];
   readFew(l.hc[0],i>0,f->r,n);run(n,{dot(&l.conv[0],s->x,f->dyn)});flashConv<<<n,512,0,st>>>(s->x,l.base[0],f->dyn,s->c,0);
   run(n,{dot(&l.q,s->c,s->a),dot(&l.gate,s->c,s->d),dot(&l.k,s->c,s->b),dot(&l.v,s->c,s->e)});
   norm<<<16*n,256,0,st>>>(s->a,l.qn,s->a,256,256,1);norm<<<2*n,256,0,st>>>(s->b,l.kn,s->b,256,256,1);
   flashRope<<<dim3(5,n),128,0,st>>>(s->a,s->b,16,step,1,spots);flashStore<<<n,512,0,st>>>(s->b,s->e,f->key[i],f->value[i],step,1);
   flashAttend<<<dim3(16,n),256,0,st>>>(s->a,s->d,f->key[i],f->value[i],step,s->f);run(n,{dot(&l.out,s->f,s->c)});flashConv<<<n,512,0,st>>>(s->c,l.base[0],f->dyn,s->y,1);
   readFew(l.hc[1],true,f->r,n);run(n,{dot(&l.conv[1],s->x,f->dyn)});flashConv<<<n,512,0,st>>>(s->x,l.base[1],f->dyn,s->c,0);
   run(n,{dot(&l.mg,s->c,s->a),dot(&l.mu,s->c,s->b)});activate<<<2*n,256,0,st>>>(s->d,s->a,s->b);run(n,{dot(&l.md,s->d,s->c)});flashClip<<<8*n,256,0,st>>>(s->c,1000.f);
   flashConv<<<n,512,0,st>>>(s->c,l.base[1],f->dyn,s->y,1);
  }
  readFew(fLast,true,f->r,n);const float* x=s->x+2048; // each row guesses the token behind its own, row 1 holds T1
  constexpr int Common=98304,Control=248040,n0=Common+vocab-Control;Dot a=dot(head,x,s->logits),b=a;a.step=b.step=n0;a.rows=Common;b.rows=vocab-Control;b.p+=size_t(head->cols)/256*packed(head->kind)*Control;b.y+=Common;
  run(rows,{a,b,dot(&fHid,x,s->lo)});
  candPart<<<dim3(64,rows),256,0,st>>>(s->logits,f->cand,n0,Common,Control-Common);candAll<<<rows,1024,0,st>>>(f->cand,f->top);
  flashWalk<<<1,32*Cands,0,st>>>(f->top,s->lo,fBefore.p,fBefore.mul,fAfter.p,fAfter.mul,hfirst,hwalk,rows);cu(cudaGetLastError());
 }
 long long placeHit[W]={},tries[W]={};
 void follow(int pos,int rows){ // positions the drafter knows without a gap
  if(flashChat!=chat||flashEnd<pos)flashFloor=pos;else flashFloor=std::max(flashFloor,flashEnd-FlashRing+Block);flashChat=chat;flashEnd=pos+rows;
 }
 void absorb(int pos,int n){if(!f)return;follow(pos,n);*hflash={pos,0,n,flashFloor};replay(absorbGraph[n],[&]{absorbBody(n);});}
 // The last tokens of a prompt chunk: g->r still holds the streams behind the last layer.
 void absorbTail(int pos,int n){
  if(!f)return;const int skip=std::max(0,n-Tail);follow(pos+skip,n-skip);
  for(int o=skip;o<n;){const int m=std::min(W,n-o);
   for(int k=0;k<4;k++)tailFeature<<<m,256,0,st>>>(tail+(size_t(k)*Tail+o-skip)*2048,f->feature+k*2048);
   cu(cudaMemcpyAsync(s->r,g->r+size_t(o)*8192,size_t(m)*32768,cudaMemcpyDeviceToDevice,st));readFew(last,false,s->r,m);keepFeature<<<m,256,0,st>>>(s->x,f->feature+4*2048);
   *hflash={pos+o,0,m,flashFloor};absorbBody(m);o+=m;cu(cudaEventRecord(done,st));cudaError_t e;while((e=cudaEventQuery(done))==cudaErrorNotReady)_mm_pause();cu(e);}
 }
 // T1 is known. Predict two successors together, or four for a confident T1.
 void flashNext(int next){
  if(!f||flashMost<2||guess.empty()||guess[0]==248046||guess[0]==248044)return;const float first=((float*)hguess)[1];
  memcpy(hfill,embedRow(next),4096);memcpy(hfill+2048,embedRow(guess[0]),4096);*hfirst=guess[0];*hblock={flashEnd,0,0,flashFloor};
  // Keep a separate graph for each active width. The target still verifies
  // every proposal with its full vocabulary.
  const int rows=std::min(flashMost-1,first>=.98f?4:2);
  replay(flashGraph[rows],[&]{flashBody(rows);});cu(cudaEventRecord(done,st));cudaError_t e;while((e=cudaEventQuery(done))==cudaErrorNotReady)_mm_pause();cu(e);
  float p=first;for(int t=0;t<rows;t++){p*=hwalk[t].sure;if(!(p>=flashSure))break;guess.push_back(hwalk[t].id);if(guess.back()==248046||guess.back()==248044)break;}
 }
 template<class F> void replay(cudaGraphExec_t& g,F body){
#ifndef TRACE
  if(!g){cudaGraph_t gr;cu(cudaStreamBeginCapture(st,cudaStreamCaptureModeRelaxed));body();cu(cudaStreamEndCapture(st,&gr));cu(cudaGraphInstantiate(&g,gr,0));cu(cudaGraphDestroy(gr));}
  cu(cudaGraphLaunch(g,st));
#else
  body();
#endif
 }
 int guessed(){ // under a millisecond: sleeping and waking would take longer than the draft
  cu(cudaEventRecord(done,st));cudaError_t e;while((e=cudaEventQuery(done))==cudaErrorNotReady)_mm_pause();cu(e);return *hguess;
 }
 // Refresh the draft cache with the accepted prefix and its successor.
 void beginDraft(int pos,int keep,int next){
  guess.clear();
  if(draftChat!=chat||draftEnd<pos||draftFloor>pos)draftFloor=pos;draftChat=chat;draftEnd=pos+keep;
  for(int t=0;t<keep;t++)memcpy(hnext+t*2048,embedRow(t<keep-1?chat->ids[pos+t+1]:next),4096);
  absorb(pos,keep);
  *hdraft={pos,0,keep,draftFloor};replay(draftGraph[keep],[&]{draftBody(s->r,keep,true);});
 }
 void finishDraft(int pos,int keep,int next){
  // a long repetition is the better guess, and costs nothing
  const int same=copies?repeat.find(chat->ids,next,std::min(copies,W-1),copy_):0;copying=same>=copyMin&&!copy_.empty();
  if(copying&&same<3*copyMin&&guessed()!=copy_[0])copying=false;
  if(copying){guess=copy_;for(size_t k=0;k<guess.size();k++)if(guess[k]==248046||guess[k]==248044){guess.resize(k+1);break;}return;}
  goOn(pos+keep,next);
 }
 // One guess after the other.
 // A later draft only helps if every preceding guess was accepted.
 // Gate the next MTP launch, never the target model or the current guess.
 static constexpr float chainFloor=0.65f;
 void goOn(int end,int next){
  float confidence=1;
  for(int k=1;;k++){
   const int g=guessed();const float sure=((float*)hguess)[1];if(g<0||sure<minChance)break;guess.push_back(g);if(k==(f?flashMost:drafts)||g==248046||g==248044)break;
   if(f){if(sure>=.75f&&sure>=flashSure)flashNext(next);break;}
   confidence*=sure;
   if(minChance>0&&confidence<chainFloor)break;
   memcpy(hnext,embedRow(g),4096);*hdraft={end-1+k,0,1,draftFloor};replay(chain,[&]{draftBody(d->r,1,true);});
  }
 }
 // The draft layer reads the end of the prompt, up to 256 tokens of its last chunk.
 void draftPrompt(int pos,int n,int next){
  guess.clear();copying=false;repeat.clear();if(!d)return;const int total=pos+n,from=std::max(pos,total-256);
  absorbTail(pos,n);
  if(draftChat!=chat||draftEnd!=from)draftFloor=from;draftChat=chat;draftEnd=total;
  for(int p=from;p<total;){
   const int m=std::min(W,total-p);for(int t=0;t<m;t++)memcpy(hnext+t*2048,embedRow(p+t+1<total?chat->ids[p+t+1]:next),4096);
   cu(cudaMemcpyAsync(s->r,g->r+size_t(p-pos)*8192,size_t(m)*32768,cudaMemcpyDeviceToDevice,st));*hdraft={p,0,m,draftFloor};
   if(p+m<total){draftBody(s->r,m,false);cu(cudaEventRecord(done,st));cu(cudaEventSynchronize(done));p+=m;continue;}
   replay(draftGraph[m],[&]{draftBody(s->r,m,true);});p+=m;
   goOn(total,next);
  }
 }
#ifdef TRACE
 void show(const char* n,int i,float* p,int w){std::vector<float> v(w);cu(cudaMemcpyAsync(v.data(),p,w*4,cudaMemcpyDeviceToHost,st));cu(cudaStreamSynchronize(st));if(auto d=getenv("HYPER_DUMP"))if(i<2)if(auto f=fopen((std::string(d)+"/"+n+std::to_string(i)+".bin").c_str(),"wb")){fwrite(v.data(),4,w,f);fclose(f);}double a=0;for(float x:v)a+=x*x;fprintf(stderr,"%s%d %.5g | %.5g %.5g %.5g\n",n,i,sqrt(a),v[0],v[1],v[w-1]);}
 void all(int i,int n){if(auto d=getenv("HYPER_DUMP")){std::vector<float> v(size_t(n)*8192);cu(cudaMemcpyAsync(v.data(),g->r,v.size()*4,cudaMemcpyDeviceToHost,st));cu(cudaStreamSynchronize(st));auto f=fopen((std::string(d)+"/R"+std::to_string(i)+".bin").c_str(),"wb");fwrite(v.data(),4,v.size(),f);fclose(f);}}
#else
 void all(int,int){}
 void show(const char*,int,float*,int){}
#endif
 int answer(int n=1){cu(cudaEventRecord(done,st));cu(cudaEventSynchronize(done));if(*hout<0)throw std::runtime_error("nonfinite logits");return *hout;}
 void window(int n){
#ifdef TRACE
  record((live+n+3)/4,n);
#else
  const int need=(live+n-1)/4+1;auto& g=graph[n];
  if(g&&need>graphGroups[n]){cu(cudaGraphExecDestroy(g));g=nullptr;}
  if(!g)graphGroups[n]=std::min(groups,need*4<=Dense?Dense/4:(need+4095)/4096*4096);
  replay(g,[&]{record(graphGroups[n],n);});
#endif
 }
 // Feeds one token and the drafts behind it. `out` gets the tokens that follow:
 // always what the model itself says, the drafts only save time.
 void step(int token,int most,std::vector<int>& out){
  const auto t0=Clock::now();auto stop=[](int t){return t==248046||t==248044;};
  const int n=std::min({1+int(guess.size()),most,ctx-live});
  check(n>0,"context is full");
  ensure(live+n);auto& ids=chat->ids;ids.push_back(token);ids.insert(ids.end(),guess.begin(),guess.begin()+(n-1));
  for(int t=0;t<n;t++)memcpy(hemb+t*2048,embedRow(ids[live+t]),4096);const double t1=ms(t0);ple.read(ids.data(),live,n,hple,pool);const double t2=ms(t0);
  *hstep={live,++epoch,pending,side};epoch+=(n-1)/CacheRows;valid=false;window(n);const double t3=ms(t0);answer();const double t4=ms(t0);
  int keep=1;while(keep<n&&hout[keep-1]==guess[keep-1]&&!stop(hout[keep-1]))keep++;
  for(int t=0;t<keep;t++)check(hout[t]>=0,"nonfinite logits");
  out.assign(hout,hout+keep);ids.resize(live+keep);const int pos=live;live+=keep;pending=keep;offered+=n-1;accepted+=keep-1;valid=true;
  if(!copying)for(int t=1;t<n&&t<=keep;t++){tries[t]++;placeHit[t]+=t<keep;}
  if(copying&&n>1){repeat.judge(n-1,keep-1);copied+=n-1;copyRight+=keep-1;}
  const bool drafting=d&&live<ctx&&!stop(out.back());
  if(drafting&&experimental)beginDraft(pos,keep,out.back());
  adapt(keep,n);const double t5=ms(t0);
  if(drafting){if(!experimental)beginDraft(pos,keep,out.back());finishDraft(pos,keep,out.back());}
  else guess.clear();
  const double t6=ms(t0);balance();
  {const double t7=ms(t0),v[7]={t1,t2-t1,t3-t2,t4-t3,t5-t4,t6-t5,t7-t6};for(int i=0;i<7;i++)spentOn[i]+=v[i];}
  const double took=ms(t0);count.windows++;count.tokens+=keep;count.ms+=took;rest(took);
 }
 const u8* embedRow(int id){auto& t=model.at("token_embd.weight");return t.data+size_t(plain(id))*4096;}

 // ------------------------------------------------------------ prompt chunks
 struct Out{Mat* m;float* y;};
 void many(std::initializer_list<Out> set,const half* hx,int n){ // all read hx
  Joined j={};const int cols=set.begin()->m->cols;
  for(const Out& o:set){const Mat& m=*o.m;if(m.rows%16||m.cols!=cols||j.n==5)throw std::logic_error("joined matrices");j.piece[j.n++]={wideOf(o.m),o.y,m.mul,j.rows,m.rows};j.rows+=m.rows;}
  launchTiles(j,hx,cols,n,st,experimental);
 }
 void many(Mat* m,const half* hx,float* y,int n){many({{m,y}},hx,n);}
 void few(Mat* m,const float* x,float* y,int n){gemvAny<<<dim3((m->rows+3)/4,n),128,0,st>>>((const half*)m->p,x,y,m->cols,m->rows,n);}
 void halves(const float* x,half* y,int n){toHalf<<<(n+1023)/1024,256,0,st>>>(x,y,n);}
 const half* wideOf(Mat* m){return m->kind==Half?(const half*)m->p:m->wide;}
 // y, before: the block that still has to be added to the streams
 void readMany(const Read& h,float* r,const float* y,const float* before,float* x,half* hx,float* inj,int n){
  turnMany<<<dim3(4,n),256,0,st>>>(r,y,before,h.norm,s->hn);injectMany<<<n,128,0,st>>>((const half*)h.inject->p,s->hn,inj);
  downMany<<<dim3(4,(n+63)/64,4),128,0,st>>>(wideOf(h.down),s->hn,s->a,h.down->mul,n);lowMany<<<n,256,0,st>>>(s->a,s->hlo,n);
  const dim3 grid(128,(n+63)/64);
  if(experimental)upMany<1><<<grid,128,0,st>>>(wideOf(h.up),s->hlo,s->hn,x,hx,h.up->mul,n);
  else upMany<0><<<grid,128,0,st>>>(wideOf(h.up),s->hlo,s->hn,x,hx,h.up->mul,n);
 }
 void pleMany(float* r,int off,int pos,int n){
  pleRows<<<8*n,256,0,st>>>(hple+size_t(off)*2176,s->ple);halves(s->ple,s->hx,n*2048);many({{pleKey,s->a},{pleValue,s->b}},s->hx,n);
  norm<<<4*n,256,0,st>>>(s->a,pnKey,s->a,2048,2048,4);norm<<<4*n,256,0,st>>>(r,pnQuery,s->c,2048,2048,4);
  pleApply<<<dim3(4,n),256,0,st>>>(s->a,s->c,s->b,s->d);norm<<<4*n,256,0,st>>>(s->d,pnConv,s->c,2048,2048,4);
  batchPle<<<dim3(32,n),256,0,st>>>(r,s->c,s->d,(const half*)pleConv->p,past,pos);
  for(int t=std::max(0,n-9);t<n;t++)cu(cudaMemcpyAsync(past+8192*((pos+t)%PleRing),s->c+t*8192,32768,cudaMemcpyDeviceToDevice,st));
 }
 void attentionMany(Layer& l,int pos,int n,u8* flat){
  many({{l.q,s->a},{l.k,s->b},{l.v,s->c},{l.iq,s->iq},{l.ik,s->ik}},s->hx,n);
  norm<<<16*n,256,0,st>>>(s->a,l.qn,s->a,256,512,1);norm<<<2*n,256,0,st>>>(s->b,l.kn,s->b,256,256,1);norm<<<4*n,128,0,st>>>(s->iq,l.iqn,s->iq,128,128,1);
  rope<<<dim3(6,n),128,0,st>>>(s->a,s->b,s->iq,nullptr,pos,spots);
  store<<<dim3(4,n),64,0,st>>>(s->b,s->c,host(l),nullptr,pos,flat,nullptr);
  // The projection batch may exceed the raw key ring. Pool each wave
  // before overwriting it, leaving space for an incomplete group.
  static_assert(Wave+3<=Raw);
  const int end=pos+n;
  for(int off=0;off<n;off+=Wave){
   const int m=std::min(Wave,n-off),p=pos+off,groups=(p+m)/4-p/4;
   keepRaw<<<m,128,0,st>>>(s->ik+off*128,l.ring,nullptr,p);
   if(groups)pool_<<<groups,128,0,st>>>(l.ring,l.ikn,l.keys,nullptr,p/4,1,spots);
  }
  if(end/Page>pos/Page)bounds<<<dim3(end/Page-pos/Page,2),256,0,st>>>(host(l),flat,l.lo,l.hi,nullptr,pos/Page);
  const int G=end/4,width=(G+15)&~15;const bool sparse=end>Dense;
  if(sparse)halves(s->iq,s->hq,n*512);
  const int most=sparse?std::max(32,std::min(Wave,(ScoreRoom/width)&~31)):Wave;
  for(int o=0;o<n;o+=most){
   const int m=std::min(most,n-o);const float* q=s->a+size_t(o)*8192;
   if(sparse){
    scoreMany<<<dim3((width/16+3)/4,(m+3)/4),128,0,st>>>(s->hq+o*512,l.keys,s->scores,width);
    pageScore<<<dim3(std::max(1,(end/Page+15)/16),m),128,0,st>>>(q,l.lo,l.hi,pages,nullptr,pos+o,pageStride);
   }
   choose<<<m,512,4*(256+(end+3)/4/32+2),st>>>(s->scores,width,pages,pageStride,nullptr,pos+o,s->ids,s->counts);
   gatherIds<<<m,256,0,st>>>(s->ids,s->counts,who,groups,m);unite<<<(m+Few-1)/Few,512,0,st>>>(who,groups,(end+3)/4,seen,seenCount,(m+Few-1)/Few);
   cu(cudaMemset2DAsync(who,size_t(groups)*4,0,size_t((end+3)/4)*4,(m+31)/32,st));
   attendMany<<<dim3(2,(m+Few-1)/Few),128,0,st>>>(q,seen,seenCount,flat,s->d+size_t(o)*4096,pos+o,m);
  }
  halves(s->d,s->hx,n*4096);many(l.out,s->hx,s->y,n);
 }
 void deltaMany(Layer& l,int n){
  many({{l.qkv,s->a},{l.gate,s->b},{l.alpha,s->c},{l.beta,s->d}},s->hx,n);
  batchConv<<<dim3(64,n),128,0,st>>>(s->a,l.conv,s->f,l.history);
  if(experimental)sweep<1><<<dim3(4,32),128,0,st>>>(s->f,s->c,s->d,l.dt,l.a,s->e,n,l.state);
  else sweep<0><<<dim3(4,32),128,0,st>>>(s->f,s->c,s->d,l.dt,l.a,s->e,n,l.state);
  postScan<<<32*n,128,0,st>>>(s->e,s->b,l.norm);saveConv<<<32,256,0,st>>>(l.history,s->a,n);
  halves(s->e,s->hx,n*4096);many(l.out,s->hx,s->y,n);
 }
 // A long chunk uses nearly every expert of a layer. Those in RAM therefore
 // travel while the first half of the layer is computed, hottest first.
 const u8* early[256]={};int earlyAt[256]={};cudaEvent_t came[8],stageFree;bool stageUsed=false;
 size_t earlyRoom()const{return size_t(StageSlots)*stageBytes-std::min(size_t(StageSlots)*stageBytes,size_t(Ring)*Group*Slot);}
 void ahead(int i,int n){
  std::fill(early,early+256,nullptr);if(n<1024)return;
  const auto& now=lent?lentList:list;const size_t bytes=expertBytes(i);std::vector<int> go;for(int e=0;e<256;e++)if(isRam(now[i*256+e]))go.push_back(e);
  std::sort(go.begin(),go.end(),[&](int a,int b){return score[i*256+a]>score[i*256+b];});
  const size_t room=std::min<size_t>(earlyRoom()/bytes,256);if(go.size()>room)go.resize(room);if(go.empty())return;
  if(stageUsed)cu(cudaStreamWaitEvent(copy,stageFree,0));u8* to=stage+size_t(Ring)*Group*Slot;
  for(size_t k=0;k<go.size();k++,to+=bytes){cu(cudaMemcpyAsync(to,bytesOf(now[i*256+go[k]]),bytes,cudaMemcpyHostToDevice,copy));early[go[k]]=to;earlyAt[go[k]]=int(k/32);if(k%32==31||k+1==go.size())cu(cudaEventRecord(came[k/32],copy));}
 }
 void experts(Layer& l,int n){ // adds the routed experts to g->y
  cu(cudaMemcpyAsync(htop,g->top,n*sizeof(Selection),cudaMemcpyDeviceToHost,st));wait();
  const int base=int(&l-L)*256;std::vector<Expert> now((lent?lentList:list).begin()+base,(lent?lentList:list).begin()+base+256);
  bool ahead_[256]={};for(int e=0;e<256;e++)if(isRam(now[e])&&early[e]){now[e]=at(base/256,early[e],false);ahead_[e]=true;}
  int count[256]={};for(int t=0;t<n;t++)for(int k=0;k<8;k++){int e=htop[t].id[k];check(e>=0&&e<256,"expert id");count[e]++;}
  // Treat a chunk as at most 64 observations. Age earlier chunks too,
  // otherwise a long prompt can dominate hundreds of decode windows.
  const double keep=pow(Decay,std::min(n,64));
  const double unit=weight*(1.-keep)/((1.-Decay)*n);
  for(int e=0;e<256;e++)score[base+e]=keep*score[base+e]+unit*count[e];
  // experts on the card first: the others travel meanwhile. Big groups lead.
  std::vector<int> order;for(int e=0;e<256;e++)if(count[e])order.push_back(e);
  std::stable_sort(order.begin(),order.end(),[&](int a,int b){bool x=isRam(now[a]),y=isRam(now[b]);if(x!=y)return y;const int p=ahead_[a]?1+earlyAt[a]:0,q=ahead_[b]?1+earlyAt[b]:0;return p!=q?p<q:count[a]>count[b];});
  struct Launch{int from,entries,run,runs;Jobs jobs;bool away;int early;std::array<const u8*,Group> src;};std::vector<Launch> launches;int start[256],at=0,runs=0;
  std::vector<bool> used(order.size());
  for(size_t left=order.size(),head=0;left;){
   while(used[head])head++;
   Launch q{at,0,runs,0,{},isRam(now[order[head]]),ahead_[order[head]]?1+earlyAt[order[head]]:0,{}};
   for(size_t i=head;i<order.size()&&q.jobs.n<Group;i++){
    int e=order[i],r=(count[e]+15)&~15;const Expert& x=now[e];if(used[i]||isRam(x)!=q.away||(ahead_[e]?1+earlyAt[e]:0)!=q.early||q.entries+r>Entries)continue;
    used[i]=true;left--;start[e]=at;for(int k=0;k<r;k+=16*RunTiles)hrun[runs++]={q.jobs.n,(at+k-q.from)/16,std::min(RunTiles,(r-k)/16)};
    for(int k=count[e];k<r;k++)htoken[at+k]=-1;
    q.src[q.jobs.n]=bytesOf(x);q.jobs.job[q.jobs.n++]={{x.gate,x.up,x.down},{l.gu,l.gu,l.down}};at+=r;q.entries+=r;
   }
   check(q.jobs.n>0,"expert plan");q.runs=runs-q.run;launches.push_back(q);
  }
  for(int t=0;t<n;t++)for(int k=0;k<8;k++){int& p=start[htop[t].id[k]];htoken[p]=t;hscale[p++]=htop[t].scale[k];}
  // RAM -> card on its own stream, up to four launches ahead
  const size_t bytes=expertBytes(int(&l-L)),gu=size_t(4096)*stride(l.gu);size_t sent=0,taken=0;std::vector<int> trips;for(size_t i=0;i<launches.size();i++)if(launches[i].away)trips.push_back(int(i));
  auto send=[&]{const int r=int(sent%Ring);auto& q=launches[trips[sent++]];cu(cudaStreamWaitEvent(copy,spent[r],0));
   for(int j=0;j<q.jobs.n;j++){u8* to=stage+(r*Group+j)*Slot;cu(cudaMemcpyAsync(to,q.src[j],bytes,cudaMemcpyHostToDevice,copy));q.jobs.job[j]={{to,to+gu,to+2*gu},{l.gu,l.gu,l.down}};}
   cu(cudaEventRecord(up[r],copy));};
  while(sent<trips.size()&&sent<Ring)send();
  cu(cudaMemcpyAsync(g->token,htoken,at*4,cudaMemcpyHostToDevice,st));cu(cudaMemcpyAsync(g->scale,hscale,at*4,cudaMemcpyHostToDevice,st));cu(cudaMemcpyAsync(g->run,hrun,runs*sizeof(Run),cudaMemcpyHostToDevice,st));
  cu(cudaMemsetAsync(g->sum,0,size_t(n)*1024*8,st)); // x is no longer needed here
  int known=0;
  for(auto& q:launches){
   const int r=int(taken%Ring);if(q.away)cu(cudaStreamWaitEvent(st,up[r],0));else if(q.early>known){known=q.early;cu(cudaStreamWaitEvent(st,came[known-1],0));}
   unpackExperts<<<dim3(3072,q.jobs.n),128,0,st>>>(q.jobs,g->w,tables);
   if(q.away){cu(cudaEventRecord(spent[r],st));taken++;if(sent<trips.size())send();}
   expertIn<<<dim3(8,q.runs),256,0,st>>>(g->w,g->hx,g->token+q.from,g->run+q.run,g->mid);
   expertOut<<<dim3(16,q.runs),256,0,st>>>(g->w,g->mid,g->run+q.run,g->token+q.from,g->scale+q.from,g->sum);
  }
  cu(cudaEventRecord(stageFree,st));stageUsed=true;
  addSums<<<8*n,256,0,st>>>(g->y,g->sum);
 }
 void wait(){cu(cudaEventRecord(done,st));cu(cudaEventSynchronize(done));if(cancel)throw Cancelled{};}
 // HYPER_CHECK=1: names the first step of a prompt with a value that is not finite
 bool checking=getenv("HYPER_CHECK")!=nullptr;
 bool finite(const char* what,int layer,const float* p,size_t row,int n){
  if(!checking)return true;static int* seen=gpu<int>(2);int got[2]={INT_MAX,0};cu(cudaMemcpyAsync(seen,got,8,cudaMemcpyHostToDevice,st));
  finiteScan<<<1024,256,0,st>>>(p,row*n,seen,(float*)seen+1);cu(cudaMemcpyAsync(got,seen,8,cudaMemcpyDeviceToHost,st));cu(cudaStreamSynchronize(st));float top;memcpy(&top,got+1,4);
  if(got[0]!=INT_MAX){std::cerr<<"CHECK layer "<<layer<<' '<<what<<" row "<<got[0]/row<<" of "<<n<<" column "<<got[0]%row<<" is not finite, largest finite "<<top<<"\n";checking=false;return false;}
  if(top>20000)std::cerr<<"CHECK layer "<<layer<<' '<<what<<" reaches "<<top<<"\n";return true;
 }
 // The table of word rows is on the SSD: text it has not seen lately costs up to
 // 131072 small reads per chunk. They run beside the card: during layer 0 for the
 // first chunk, and as soon as layer 1 has used the buffers for the next one.
 std::future<void> rows;int rowsAt=-1;cudaEvent_t rowsFree,flatIn;
 void words(const int* ids,int pos,int n,Pool& by){by.each(n,[&](size_t t){memcpy(hemb+t*2048,embedRow(ids[pos+t]),4096);
#ifdef TRACE
   if(getenv("HYPER_JITTER"))for(int k=0;k<2048;k+=16)hemb[t*2048+k]^=1; // the smallest change of the input: shows how far rounding alone travels
#endif
   });}
 void readRows(int pos,int n,bool next){
  const int* ids=chat->ids.data();rowsAt=pos;if(next)cu(cudaEventRecord(rowsFree,st));
  rows=std::async(std::launch::async,[=]{if(next){cu(cudaEventSynchronize(rowsFree));words(ids,pos,n,rowPool);}ple.read(ids,pos,n,hple,rowPool);});
 }
 void dropRows(){if(rows.valid())rows.wait();rows={};rowsAt=-1;}
 static constexpr int Wave=480;
 void chunk(int pos,int n,bool staged,bool firstChunk){
  auto t0=Clock::now();check(rowsAt==pos,"prefetch position");if(!firstChunk)rows.get();tPle+=ms(t0);
  start<<<32*n,256,0,st>>>(g->r,hemb);showPics(pos,n);
  for(int i=0;i<40;i++){
   if(i==1){t0=Clock::now();if(rows.valid())rows.get();tPle+=ms(t0);}
   if(i==2)if(const int more=std::min(N,int(chat->ids.size())-pos-n);more>0)readRows(pos+n,more,true);
   auto& l=L[i];half* a=arena;u8* flat=nullptr;bool comes=false;
   // The history goes first: behind a hundred experts on the same bus the whole layer would wait for it.
   if(l.attn){flat=staged?vram.base+workBytes:l.cache.data;if(pos&&(staged||!slotsLoaded)){cu(cudaStreamWaitEvent(copy,stageFree,0));load(l,flat,(pos+3)/4);cu(cudaEventRecord(flatIn,copy));comes=true;}}
   ahead(i,n);
   for(auto m:l.packed){m->wide=a;launchExpand(*m,a,st);a+=size_t(m->cols)*m->rows;}
   if(comes)cu(cudaStreamWaitEvent(st,flatIn,0));
   for(int o=0,m;o<n;o+=m){
    m=std::min(l.attn?2*Wave:B,n-o);
    float *r=g->r+size_t(o)*8192,*x=g->x+size_t(o)*2048,*y=g->y+size_t(o)*2048;half* hx=g->hx+size_t(o)*2048;
    if(i==1){
#ifndef TRACE
     inject<<<32*m,256,0,st>>>(r,y,g->inj+o*4);
#endif
     // PLE has four wide streams. Bound its scratch independently of the
     // larger recurrent projection batches.
     for(int j=0;j<m;j+=B/2)pleMany(r+size_t(j)*8192,o+j,pos+o+j,std::min(B/2,m-j));}
#ifdef TRACE
    readMany(l.hc[0],r,nullptr,g->inj+o*4,s->x,s->hx,s->inj,m);if(0)
#endif
    readMany(l.hc[0],r,i>1?y:nullptr,g->inj+o*4,s->x,s->hx,s->inj,m);
    if(f)for(int k=0;k<4;k++)if(FlashFrom[k]==i)for(int t=std::max(0,n-Tail-o);t<m;t=m)cu(cudaMemcpyAsync(tail+(size_t(k)*Tail+(o+t)-std::max(0,n-Tail))*2048,s->hx+size_t(t)*2048,size_t(m-t)*4096,cudaMemcpyDeviceToHost,st));
    if(l.attn)attentionMany(l,pos+o,m,flat);else deltaMany(l,m);
    if(checking){finite("x",i,s->x,2048,m);finite("y",i,s->y,2048,m);}
    show("x",i,s->x+(m-1)*2048,2048);show("i",i,s->inj+(m-1)*4,4);show("y",i,s->y+(m-1)*2048,2048);
    // the second half of the layer up to the experts, which take the whole chunk at once
    readMany(l.hc[1],r,s->y,s->inj,x,hx,g->inj+o*4,m);
    many({{l.route,s->routes},{l.shGate,s->a},{l.shUp,s->b}},hx,m);topEight<<<m,256,0,st>>>(s->routes,g->top+o,nullptr);
    activate<<<2*m,256,0,st>>>(s->c,s->a,s->b);halves(s->c,s->hx,m*512);many(l.shDown,s->hx,y,m);
    few(l.share,x,s->share,m);shareGate<<<dim3(8,m),256,0,st>>>(y,s->share);
   }
   finite("shared",i,g->y,2048,n);experts(l,n);finite("experts",i,g->y,2048,n);
#ifndef TRACE
   if(i==39)
#endif
   for(int o=0;o<n;o+=B){const int m=std::min(B,n-o);inject<<<32*m,256,0,st>>>(g->r+size_t(o)*8192,g->y+size_t(o)*2048,g->inj+o*4);}
   show("m",i,g->y+size_t(n-1)*2048,2048);show("r",i,g->r+size_t(n-1)*8192,8192);all(i,n);cu(cudaGetLastError());balance();
  }
  cu(cudaMemcpyAsync(s->r,g->r+size_t(n-1)*8192,32768,cudaMemcpyDeviceToDevice,st));
  slotsLoaded=true;wait();
 }
 double tPle=0;unsigned* who;Seen* seen;int* seenCount;
 void load(Layer& l,u8* flat,int n){for(int k=0;k<n;k+=Seg)cu(cudaMemcpyAsync(flat+size_t(k)*Rec,chat->seg[k/Seg]+size_t(l.index)*Seg*Rec,size_t(std::min(Seg,n-k))*Rec,cudaMemcpyHostToDevice,copy));}

 // ------------------------------------------------------------ conversations
 void drop(Chat* c){
  stopSaving();for(auto p:c->seg)freeSegs.push_back(p);for(auto& m:c->marks)if(m.data)freeMarks.push_back(m.data);
  if(Index x;c->file>=0&&disk.get(c->file,x)){const int file=c->file;const u64 used=c->used;*c=Chat{};c->used=used;fromIndex(*c,file,x);return;} // what was saved is still there
  for(size_t i=0;i<chats.size();i++)if(chats[i].get()==c){chats.erase(chats.begin()+i);break;}
 }
 bool dropParked(){ // an old chat's RAM really goes back to Windows
  if(!dropOldest()&&freeSegs.empty()&&freeMarks.empty())return false;
  for(auto p:freeSegs)cu(cudaFreeHost(p));for(auto p:freeMarks)cu(cudaFreeHost(p));freeSegs.clear();freeMarks.clear();return true;
 }
 bool dropOldest(){Chat* o=nullptr;for(auto& c:chats)if(c.get()!=chat&&c.get()!=coming&&!c->away&&(!o||c->used<o->used))o=c.get();if(o)drop(o);return o;}
 int loaded(){int n=0;for(auto& c:chats)n+=!c->away;return n;}
 void ensure(int tokens){if(room(chat,tokens))bindSegs();}
 bool room(Chat* c,int tokens){ // pinned room for the history grows by 4096 tokens at a time
  check(tokens<=ctx,"context is full");bool grown=false;
  while(c->seg.size()*4096<size_t(tokens)){
   // reuse, then new RAM above the margin, then the oldest parked chat, then the margin itself
   u8* p=nullptr;
   while(!p){
    if(!freeSegs.empty()){p=freeSegs.back();freeSegs.pop_back();}
    else if(!(p=(u8*)pinLarge(SegBytes))&&!dropOldest())check((p=(u8*)pinLarge(SegBytes,true)),"Not enough free RAM for a longer conversation (512 MiB always stay free)");
   }
   c->seg.push_back(p);grown=true;
  }
  return grown;
 }
 void bindSegs(){if(!chat->seg.empty())cu(cudaMemcpy(segs,chat->seg.data(),chat->seg.size()*sizeof(u8*),cudaMemcpyHostToDevice));}
 void mark(int next=-1){ // recurrent state at `live`; at most 8 per conversation, the densest go first
  flush();auto& v=chat->marks;if(!v.empty()&&v.back().pos==live){if(next>=0)v.back().next=next;return;}
  float* p=nullptr;
  if(v.size()>=8){size_t k=0;int gap=INT_MAX;for(size_t i=0;i+3<v.size();i++){int d=v[i+1].pos-(i?v[i-1].pos:0);if(d<gap){gap=d;k=i;}}p=v[k].data;v.erase(v.begin()+k);}
  else if(!freeMarks.empty()){p=freeMarks.back();freeMarks.pop_back();}
  else if(!(p=(float*)pinLarge(sectors(stateFloats*4))))return;
  cu(cudaMemcpyAsync(p,state,stateFloats*4,cudaMemcpyDeviceToHost,st));cu(cudaStreamSynchronize(st));v.push_back({live,p,next}); // next: the token that follows, so that the same prompt needs no reading
 }
 void park(){
  if(!chat)return;const int g4=int(chat->ids.size())/4,pg=int(chat->ids.size())/Page;
  chat->parked=g4;chat->keys.resize(size_t(g4)*128*AttnLayers);chat->lo.resize(size_t(pg)*512*AttnLayers);chat->hi.resize(chat->lo.size());move(false,g4,pg);
 }
 void move(bool in,int g4,int pg){
  for(auto& l:L)if(l.attn){
   auto go=[&](half* d,half* h,size_t n){if(n)cu(cudaMemcpy(in?d:h,in?h:d,n*2,in?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost));};
   go(l.keys,chat->keys.data()+size_t(l.index)*g4*128,size_t(g4)*128);go(l.lo,chat->lo.data()+size_t(l.index)*pg*512,size_t(pg)*512);go(l.hi,chat->hi.data()+size_t(l.index)*pg*512,size_t(pg)*512);
  }
 }
 void use(Chat* c){
  if(c==chat)return;park();chat=c;valid=false;live=0;const int g4=c->parked,pg=c->parked*4/Page;
  if(g4)move(true,g4,int(c->lo.size()/512/AttnLayers));(void)pg;bindSegs();
 }
 // Finds the conversation that shares the longest start with the prompt and
 // puts its recurrent state back. Returns how many tokens need not be read.
 int resume(const std::vector<int>& ids){
  stopSaving();if(valid)flush();else pending=0;guess.clear();
  for(;;){
  Chat* best=nullptr;int most=0,at=-1;const int limit=int(ids.size())-1;
  for(auto& c:chats){
   int same=int(common_prefix(ids.data(),c->ids.data(),std::min(ids.size(),c->ids.size())));
   if(c.get()==chat&&valid&&live<=std::min(same,limit)&&live>=most){best=c.get();most=live;at=-2;}
   for(size_t k=0;k<c->marks.size();k++)if(c->marks[k].pos<=same&&c->marks[k].pos>most&&(c->marks[k].pos<=limit||c->marks[k].next>=0)){best=c.get();most=c->marks[k].pos;at=int(k);}
  }
  // a different conversation gets its own place instead of overwriting a long one
  if(!best||most==0||(at>=0&&most<4096&&best->ids.size()>size_t(most)*4&&ids.size()<best->ids.size())){
   while(loaded()>=4&&dropOldest());
   chats.push_back(std::make_unique<Chat>());use(chats.back().get());
   cu(cudaMemset(state,0,stateFloats*4));live=0;
  }else{
   if(best->away&&!fetchChat(best,at))continue;
   use(best);
   if(at>=0){cu(cudaMemcpy(state,best->marks[at].data,stateFloats*4,cudaMemcpyHostToDevice));live=most;}
   for(size_t k=best->marks.size();k-->0;)if(best->marks[k].pos>live){freeMarks.push_back(best->marks[k].data);best->marks.erase(best->marks.begin()+k);}
   best->ids.resize(live);best->shared=std::min(best->shared,live/4096);
  }
  break;}
  chat->used=++clock;valid=true;slotsLoaded=false;return live;
 }
 // Reads ids[live..) and returns the first token of the reply.
 // `pics` are all pictures of the chat, `rows` what the encoder made of them, one after the other.
 int prompt(const std::vector<int>& ids,const std::function<void(int)>& progress,const std::vector<Pic>& pics={},const float* rows=nullptr){
  flush();guess.clear();const int total=int(ids.size());ensure(total);chat->ids=ids;chat->pics=pics;picRows=rows;setPics(pics);
  if(live==total){check(!chat->marks.empty()&&chat->marks.back().pos==live&&chat->marks.back().next>=0,"saved state");resetSlots(0);valid=true;return chat->marks.back().next;}
  valid=false;tPle=0;
  const bool staged=total>Slots*4;int next=live/8192*8192+8192,lastChunk=0,out=-1;
  try{
   // Fetch embeddings and PLE rows while the card lends its workspace.
   balance();
   dropRows();
   const int first=std::min(N,total-live);
   words(chat->ids.data(),live,first,pool);
   readRows(live,first,false);
   lend(staged?(total+3)/4:0,first);
   const int begin=live;
   for(int pos=live;pos<total;){
    balance();int n=std::min(N,total-pos);const auto t0=Clock::now();chunk(pos,n,staged,pos==begin);lastChunk=n;const double took=ms(t0);count.chunks++;count.read+=n;count.readMs+=took;rest(took);pos+=n;live=pos;progress(pos);
    if(pos>=next&&pos<total){mark();next=pos/8192*8192+8192;}
   }
   dropRows();finish(false,1);out=answer();draftPrompt(total-lastChunk,lastChunk,out);giveBack();
  }catch(...){cu(cudaStreamSynchronize(st));dropRows();giveBack();chat->ids.resize(live);chat->shared=std::min(chat->shared,live/4096);resetSlots(0);throw;}
  settleIn(256);
  resetSlots(staged?0:(total+3)/4);valid=true;mark(out);return out;
 }
 // ------------------------------------------------------------------ pictures
 Spots spots;Bend* bend;Spot* spot;const float* picRows=nullptr;bool bent=false;
 void setPics(const std::vector<Pic>& pics){
  if(pics.empty()&&!bent)return;std::vector<Spot> v;int now=0;
  for(auto& p:pics){while(int(v.size())<p.at)v.push_back({now,now,now}),now++;for(int k=0;k<p.n;k++)v.push_back({now,now+k/p.w,now+k%p.w});now+=std::max(p.w,p.h);}
  const Bend b={int(v.size()),int(v.size())-now};if(!v.empty())cu(cudaMemcpy(spot,v.data(),v.size()*sizeof(Spot),cudaMemcpyHostToDevice));cu(cudaMemcpy(bend,&b,sizeof b,cudaMemcpyHostToDevice));bent=!pics.empty();
 }
 void showPics(int pos,int n){
  size_t row=0;for(auto& p:chat->pics){
   const int from=std::max(pos,p.at),to=std::min(pos+n,p.at+p.n);
   for(int k=from,m;k<to;k+=m){m=std::min(B,to-k);cu(cudaMemcpyAsync(s->x,picRows+(row+k-p.at)*2048,size_t(m)*8192,cudaMemcpyHostToDevice,st));look<<<32*m,256,0,st>>>(g->r+size_t(k-pos)*8192,s->x);}
   row+=p.n;}
 }
 // ------------------------------------------------------- chats on the drive
 // A record: 4096 tokens of history as they lie in RAM, then the indexer keys and page ranges of all ten layers.
 static constexpr size_t KeyBytes=size_t(Seg)*128*2*AttnLayers,PageBytes=size_t(4096/Page)*512*2*AttnLayers,RecordBytes=SegBytes+KeyBytes+2*PageBytes;
 static constexpr int SaveFrom=2048,SaveMarks=3; // shorter chats are read again faster than they are found
 Store disk;Chat* coming=nullptr;bool storeFull=false;
 struct Saving{std::thread work;std::atomic<bool> stop{false},done{false};bool ok=false;Chat* c=nullptr;int len=0;Index x;std::vector<int> marks;std::string why;double ms=0;u64 bytes=0;}saving;
 void openStore(const std::string& root,u64 bytes){
  static_assert(RecordBytes%Sector==0&&SegBytes%Sector==0);auto t0=Clock::now();
  u64 key=model.size;for(auto& p:model.weights)key+=(p.second.span^(u64(p.second.type)<<48)^p.first.size())*0x9E3779B97F4A7C15ull;key^=u64(stateFloats)*31+RecordBytes;
  disk.open(root,key,bytes);if(!disk.on())return;int n=0;long long tokens=0;
  for(int k:disk.oldestFirst()){Index x;if(!disk.get(k,x)||x.ids.size()>size_t(ctx)){if(x.ids.empty())disk.erase(k);continue;}chats.push_back(std::make_unique<Chat>());fromIndex(*chats.back(),k,x);chats.back()->used=++clock;n++;tokens+=x.ids.size();}
  std::vector<int> lost;disk.each([&](int k,const fs::directory_entry&){std::error_code e;if(!fs::exists(disk.at(k,"meta"),e))lost.push_back(k);});for(int k:lost)disk.erase(k);
  std::cerr<<"Saved conversations: "<<n<<" with "<<tokens<<" tokens, "<<(disk.used()>>20)<<" of "<<(bytes>>20)<<" MiB, "<<ms(t0)<<" ms\n";
 }
 static void fromIndex(Chat& c,int file,const Index& x){
  c.file=file;c.ids=x.ids;c.pics=x.pics;c.sums=x.sums;c.sums.push_back(x.tailSum);c.named=int(x.sums.size());c.shared=c.named;c.away=true;
  for(auto& m:x.marks)c.marks.push_back({m.pos,nullptr,m.next,m.gen,m.sum});
 }
 float* pinMark(bool needed){
  if(!freeMarks.empty()){auto p=freeMarks.back();freeMarks.pop_back();return p;}
  const size_t n=sectors(stateFloats*4);auto p=(float*)pinLarge(n);if(!p&&needed){while(!p&&dropOldest()){if(!freeMarks.empty())return pinMark(true);p=(float*)pinLarge(n);}if(!p)p=(float*)pinLarge(n,true);}return p;
 }
 // Brings a chat back as far as restore point `at`. A damaged one is forgotten.
 bool fetchChat(Chat* c,int& at){
  auto t0=Clock::now();const int len=c->marks[at].pos,g4=len/4,pg=len/Page,records=(len+4095)/4096;coming=c;
  try{
   while(loaded()>=4&&dropOldest());
   Index x;check(disk.get(c->file,x),"index");room(c,len);
   for(int k=int(c->marks.size());k-->0;){if(k<=at&&(c->marks[k].data=pinMark(k==at)))continue;check(k!=at,"not enough free RAM");c->marks.erase(c->marks.begin()+k);if(k<at)at--;}
   c->keys.resize(size_t(g4)*128*AttnLayers);c->lo.resize(size_t(pg)*512*AttnLayers);c->hi.resize(c->lo.size());c->parked=g4;
   Raw_ kv(disk.at(c->file,x.sums.empty()?"t":"kv",x.sums.empty()?x.tail:-1),false);std::unique_ptr<Raw_> tail;if(records>int(x.sums.size()))tail=std::make_unique<Raw_>(disk.at(c->file,"t",x.tail),false);
   std::atomic<bool> bad{false};auto guard=[&](auto f){return [&,f](size_t k){if(!bad)try{f(k);}catch(std::exception&){bad=true;}};};
   constexpr size_t parts=(SegBytes+Piece-1)/Piece;std::vector<std::unique_ptr<Aligned>> rest(records);for(auto& r:rest)r=std::make_unique<Aligned>(RecordBytes-SegBytes);
   auto from=[&](size_t k)->std::pair<Raw_*,u64>{return k<x.sums.size()?std::make_pair(&kv,u64(k)*RecordBytes):std::make_pair(tail.get(),u64(0));};
   pool.each(size_t(records)*(parts+1),guard([&](size_t j){const size_t k=j/(parts+1),q=j%(parts+1);auto [f,o]=from(k);if(q==parts)f->go(false,o+SegBytes,rest[k]->p,RecordBytes-SegBytes);else f->go(false,o+q*Piece,c->seg[k]+q*Piece,std::min(Piece,SegBytes-q*Piece));}));
   check(!bad,"reading the history");
   pool.each(records,guard([&](size_t k){const u64 sum=sumOf(rest[k]->p,RecordBytes-SegBytes,sumOf(c->seg[k],SegBytes));check(sum==(k<x.sums.size()?x.sums[k]:x.tailSum),"sum");
    scatter(*c,int(k),rest[k]->p,g4,pg,false);}));
   check(!bad,"the saved history is damaged");
   const size_t n=sectors(stateFloats*4),mp=(n+Piece-1)/Piece;std::vector<std::unique_ptr<Raw_>> mf;for(auto& m:c->marks)mf.push_back(std::make_unique<Raw_>(disk.at(c->file,"m",m.gen),false));
   pool.each(mf.size()*mp,guard([&](size_t j){const size_t q=j%mp*Piece;mf[j/mp]->go(false,q,(u8*)c->marks[j/mp].data+q,std::min(Piece,n-q));}));
   pool.each(mf.size(),guard([&](size_t k){check(sumOf(c->marks[k].data,stateFloats*4)==c->marks[k].sum,"sum");}));check(!bad,"the saved state is damaged");
   c->away=false;c->shared=std::min(c->named,len/4096);coming=nullptr;
   std::cerr<<"Conversation "<<c->file<<" from the drive: "<<len<<" tokens in "<<ms(t0)<<" ms\n";return true;
  }catch(std::exception& e){
   coming=nullptr;std::cerr<<"Conversation "<<c->file<<" cannot be used: "<<e.what()<<"\n";for(auto p:c->seg)freeSegs.push_back(p);for(auto& m:c->marks)if(m.data)freeMarks.push_back(m.data);
   disk.erase(c->file);for(size_t i=0;i<chats.size();i++)if(chats[i].get()==c){chats.erase(chats.begin()+i);break;}return false;
  }
 }
 // Keys and page ranges of record k, between the parked arrays (layer after layer) and the file's order.
 static void scatter(Chat& c,int k,u8* p,int g4,int pg,bool out){
  const int g=std::max(0,std::min(Seg,g4-k*Seg)),P=4096/Page,q=std::max(0,std::min(P,pg-k*P));if(out)memset(p,0,RecordBytes-SegBytes);
  auto go=[&](half* mine,u8* file,size_t n){if(n){if(out)memcpy(file,mine,n*2);else memcpy(mine,file,n*2);}};
  for(int l=0;l<AttnLayers;l++){
   go(c.keys.data()+(size_t(l)*g4+size_t(k)*Seg)*128,p+size_t(l)*Seg*256,size_t(g)*128);
   go(c.lo.data()+(size_t(l)*pg+size_t(k)*P)*512,p+KeyBytes+size_t(l)*P*1024,size_t(q)*512);go(c.hi.data()+(size_t(l)*pg+size_t(k)*P)*512,p+KeyBytes+PageBytes+size_t(l)*P*1024,size_t(q)*512);
  }
 }
 bool unsaved(Chat* c){return !c->away&&!c->marks.empty()&&c->marks.back().pos>=SaveFrom&&c->marks.back().gen<0;}
 // Writes one chat in the background. The engine does not touch it meanwhile: every request calls stopSaving first.
 bool startSaving(){
  if(!disk.on()||saving.c)return false;Chat* c=nullptr;for(auto& x:chats)if(unsaved(x.get())&&(!c||x->used>c->used))c=x.get();if(!c)return false;
  if(c==chat){if(!valid)return false;flush();park();}
  auto& j=saving;j.c=c;j.len=c->marks.back().pos;j.stop=j.done=false;j.ok=false;j.why.clear();j.x={};j.marks.clear();j.bytes=0;
  const int full=j.len/4096;c->shared=std::min(c->shared,full);
  j.x.ids.assign(c->ids.begin(),c->ids.begin()+j.len);for(auto& p:c->pics)if(p.at+p.n<=j.len)j.x.pics.push_back(p);
  for(int k=std::max(0,int(c->marks.size())-SaveMarks);k<int(c->marks.size());k++)j.marks.push_back(k);
  u64 need=u64(full-c->shared+1)*RecordBytes;for(int k:j.marks)if(c->marks[k].gen<0)need+=stateFloats*4;
  // room: the chats that were not used for longest go first
  for(int n:disk.oldestFirst()){if(disk.used()+need<=disk.most&&disk.room()>=need+Store::LeaveFree)break;if(n==c->file)continue;disk.erase(n);
   for(size_t i=0;i<chats.size();i++)if(chats[i]->file==n){if(chats[i]->away)chats.erase(chats.begin()+i);else{auto& o=*chats[i];o.file=-1;o.shared=o.named=0;for(auto& m:o.marks)m.gen=-1;}break;}}
  if(disk.used()+need>disk.most||disk.room()<need+Store::LeaveFree){if(!storeFull)std::cerr<<"Not enough room on the drive to save conversations ("<<(need>>20)<<" MiB needed, 5 GiB always stay free)\n";storeFull=true;j.c=nullptr;return false;}
  storeFull=false;if(c->file<0)c->file=++disk.last;
  if(c->shared<c->named){std::error_code e;fs::remove(disk.at(c->file,"meta"),e);c->named=0;} // it was cut back: the records behind the cut change
  j.work=std::thread([this,&j,c,full]{
   SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_BELOW_NORMAL);auto t0=Clock::now();
   try{
    Aligned rest(RecordBytes-SegBytes),bounce(Piece);const int g4=c->parked,pg=int(c->lo.size()/512/AttnLayers);
    auto write=[&](Raw_& f,u64 at,const void* p,size_t n){for(size_t o=0;o<n;o+=Piece){if(j.stop)throw Cancelled{};const size_t m=std::min(Piece,n-o);memcpy(bounce.p,(const u8*)p+o,m);if(m<sectors(m))memset(bounce.p+m,0,sectors(m)-m);f.go(true,at+o,bounce.p,sectors(m));j.bytes+=m;}};
    auto record=[&](Raw_& f,u64 at,int k){scatter(*c,k,rest.p,g4,pg,true);write(f,at,c->seg[k],SegBytes);write(f,at+SegBytes,rest.p,RecordBytes-SegBytes);return sumOf(rest.p,RecordBytes-SegBytes,sumOf(c->seg[k],SegBytes));};
    int gen=0;disk.each([&](int n,const fs::directory_entry& e){if(n!=c->file)return;const auto s=e.path().extension().string();if(s.size()>2&&(s[1]=='t'||s[1]=='m')&&s[2]>='0'&&s[2]<='9')gen=std::max(gen,atoi(s.c_str()+2)+1);});
    j.x.sums.assign(c->sums.begin(),c->sums.begin()+c->shared);
    if(full>c->shared){Raw_ f(disk.at(c->file,"kv"),true);for(int k=c->shared;k<full;k++)j.x.sums.push_back(record(f,u64(k)*RecordBytes,k));}
    j.x.tail=gen;if(j.len>full*4096){Raw_ f(disk.at(c->file,"t",gen),true);j.x.tailSum=record(f,0,full);}gen++;
    for(int k:j.marks){auto& m=c->marks[k];SavedMark o{m.pos,m.next,m.gen,0,m.sum};if(o.gen<0){o.gen=gen++;Raw_ f(disk.at(c->file,"m",o.gen),true);write(f,0,m.data,stateFloats*4);o.sum=sumOf(m.data,stateFloats*4);}j.x.marks.push_back(o);}
    if(j.stop)throw Cancelled{};
    disk.put(c->file,j.x);disk.tidy(c->file,j.x);j.ok=true;
   }catch(Cancelled&){}catch(std::exception& e){j.why=e.what();}
   j.ms=ms(t0);j.done=true;
  });
  return true;
 }
 // Called between requests; quiet: how long nobody asked for anything.
 void keepChats(double quiet){if(saving.c){if(saving.done)settleSaving();}else if(quiet>10000)startSaving();}
 void stopSaving(){if(saving.c){saving.stop=true;settleSaving();}}
 void settleSaving(){
  auto& j=saving;j.work.join();Chat* c=j.c;j.c=nullptr;
  if(j.ok){c->shared=c->named=int(j.x.sums.size());c->sums=j.x.sums;for(size_t i=0;i<j.marks.size();i++){auto& m=c->marks[j.marks[i]];m.gen=j.x.marks[i].gen;m.sum=j.x.marks[i].sum;}
   for(int k=0;k<j.marks.front();k++)c->marks[k].gen=-1; // older ones are no longer on the drive
   std::cerr<<"Conversation "<<c->file<<" saved: "<<j.len<<" tokens, "<<(j.bytes>>20)<<" MiB in "<<j.ms<<" ms\n";}
  else if(!j.why.empty()){std::cerr<<"Conversation not saved: "<<j.why<<'\n';disk.most=0;CloseHandle(disk.lock);disk.lock=INVALID_HANDLE_VALUE;}
  if(c==chat){c->keys={};c->lo={};c->hi={};}
 }
 void saveAll(){if(saving.c)settleSaving();while(startSaving())settleSaving();}
 void resetSlots(int have){for(auto& l:L)if(l.attn){remap<<<64,256,0,st>>>(l.cache.map,groups,have);identity<<<4,256,0,st>>>(l.cache,have);}}
};
}
