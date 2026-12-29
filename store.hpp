#pragma once
#include "host.hpp"
#include <filesystem>
namespace hyper {
// Conversations on the NVMe drive. One chat is a few files:
//   N.kv      finished records of 4096 tokens each, only ever appended to
//   N.t<g>    the last, unfinished record        N.m<g>  a recurrent state
//   N.meta    the index, renamed into place last: what it names is complete
// <g> counts up, so nothing an existing index names is written over. The one
// exception, a chat that was cut back and grew differently, loses its index first.
// Reads and writes go past Windows' file cache: that RAM belongs to the experts.
namespace fs=std::filesystem;
constexpr size_t Sector=4096,Piece=8<<20;
inline size_t sectors(size_t n){return (n+Sector-1)/Sector*Sector;}
inline u64 sumOf(const void* data,size_t bytes,u64 seed=0){ // bytes: a multiple of 8
 const u64* p=(const u64*)data;const size_t n=bytes/8;u64 a=seed+1,b=seed+2,c=seed+3,d=seed+4;constexpr u64 M=0x9E3779B97F4A7C15ull;size_t i=0;
 auto mix=[&](u64& h,u64 v){h=(h^v)*M;h^=h>>29;};
 for(;i+4<=n;i+=4){mix(a,p[i]);mix(b,p[i+1]);mix(c,p[i+2]);mix(d,p[i+3]);}
 for(;i<n;i++)mix(a,p[i]);
 mix(a,b);mix(a,c);mix(a,d);return a;
}
struct Aligned{u8* p;explicit Aligned(size_t n):p((u8*)VirtualAlloc(nullptr,n,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE)){check(p,"memory for the drive");}~Aligned(){VirtualFree(p,0,MEM_RELEASE);}Aligned(const Aligned&)=delete;};
struct Raw_{ // a file without Windows' cache; several threads may use it at once
 HANDLE f;
 Raw_(const fs::path& path,bool write):f(CreateFileW(path.c_str(),write?GENERIC_WRITE:GENERIC_READ,FILE_SHARE_READ,nullptr,write?OPEN_ALWAYS:OPEN_EXISTING,FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED,nullptr)){check(f!=INVALID_HANDLE_VALUE,"cannot open "+path.string());}
 ~Raw_(){CloseHandle(f);}
 Raw_(const Raw_&)=delete;
 void go(bool write,u64 at,void* p,size_t n){ // p, at and n in whole sectors
  OVERLAPPED o{};o.Offset=DWORD(at);o.OffsetHigh=DWORD(at>>32);o.hEvent=CreateEventW(nullptr,TRUE,FALSE,nullptr);DWORD got=0;
  bool ok=write?WriteFile(f,p,DWORD(n),nullptr,&o):ReadFile(f,p,DWORD(n),nullptr,&o);
  if(!ok&&GetLastError()==ERROR_IO_PENDING)ok=true;
  ok=ok&&GetOverlappedResult(f,&o,&got,TRUE)&&got==n;CloseHandle(o.hEvent);check(ok,write?"writing to the drive":"reading from the drive");
 }
};
// Little blocks of plain values, one after the other.
struct Pack{
 std::vector<u8> b;size_t at=0;
 template<class T>void put(const std::vector<T>& v){const u64 n=v.size();add(&n,8);add(v.data(),n*sizeof(T));}
 void add(const void* p,size_t n){b.insert(b.end(),(const u8*)p,(const u8*)p+n);}
 template<class T>std::vector<T> get(){check(at+8<=b.size(),"index");u64 n;memcpy(&n,b.data()+at,8);at+=8;check(n<=(b.size()-at)/sizeof(T),"index");std::vector<T> v(n);memcpy(v.data(),b.data()+at,n*sizeof(T));at+=n*sizeof(T);return v;}
};
struct SavedMark{int pos,next,gen,pad;u64 sum;};
struct Pic{int at,n,w,h;}; // a picture in the chat: its first token, how many, and the grid they form
// What the app's encoder wrote: per picture "SVE1", tokens, columns, rows, width, then the rows as floats.
struct Pictures{
 std::vector<Pic> pics;std::vector<float> rows;
 void read(const std::string& path,std::vector<int>& ids){
  File f(path);size_t at=0,from=0;
  while(at<f.size){
   int h[5];check(f.size-at>=20,"The picture file is cut short");memcpy(h,f.data+at,20);at+=20;
   check(h[0]==0x31455653&&h[1]>0&&h[1]<=65536&&h[2]>0&&h[3]>0&&h[1]==u64(h[2])*h[3]&&h[4]==2048&&(f.size-at)/8192>=u64(h[1]),"The picture file does not fit this model");
   while(from<ids.size()&&ids[from]!=PicToken)from++;Pic p={int(from),h[1],h[2],h[3]};
   check(from+p.n<=ids.size(),"More pictures than places in the text");
   for(int k=0;k<p.n;k++,from++){check(ids[from]==PicToken,"A picture does not fit its place in the text");ids[from]=PicBit|int(sumOf(f.data+at+size_t(k)*8192,8192,u64(p.w)<<32|u64(p.h))&(PicBit-1));}
   const size_t n=rows.size();rows.resize(n+size_t(p.n)*2048);memcpy(rows.data()+n,f.data+at,size_t(p.n)*8192);at+=size_t(p.n)*8192;pics.push_back(p);
  }
  for(;from<ids.size();from++)check(ids[from]!=PicToken,"A place in the text has no picture");
 }
};
struct Index{ // what N.meta holds
 std::vector<int> ids;std::vector<Pic> pics;std::vector<SavedMark> marks;std::vector<u64> sums;int tail=0;u64 tailSum=0;
};
struct Store{
 fs::path dir;u64 most=0;HANDLE lock=INVALID_HANDLE_VALUE;int last=0;static constexpr u64 Magic=0x31305941524c4c48ull;
 static constexpr u64 LeaveFree=5ull<<30;
 bool on()const{return lock!=INVALID_HANDLE_VALUE;}
 // Two engines never share a folder: the second one works without saving.
 void open(const std::string& root,u64 model,u64 bytes){
  char name[32];snprintf(name,sizeof name,"hyper-%016llx",(unsigned long long)model);dir=fs::u8path(root)/name;most=bytes;std::error_code e;fs::create_directories(dir,e);
  lock=CreateFileW((dir/"lock").c_str(),GENERIC_WRITE,0,nullptr,OPEN_ALWAYS,FILE_FLAG_DELETE_ON_CLOSE,nullptr);
  if(!on())std::cerr<<"Conversations are not saved: "<<dir.string()<<" is in use or cannot be written\n";
 }
 fs::path at(int n,const char* kind,int gen=-1)const{return dir/(std::to_string(n)+"."+kind+(gen<0?"":std::to_string(gen)));}
 static int numberOf(const fs::path& p){const auto s=p.filename().string();return s.empty()||s[0]<'0'||s[0]>'9'?-1:atoi(s.c_str());}
 template<class F>void each(F f)const{std::error_code e;for(fs::directory_iterator i(dir,e),end;!e&&i!=end;i.increment(e)){const int n=numberOf(i->path());if(n>=0)f(n,*i);}}
 void erase(int n){std::error_code e;fs::remove(at(n,"meta"),e);std::vector<fs::path> gone;each([&](int k,const fs::directory_entry& x){if(k==n)gone.push_back(x.path());});for(auto& p:gone)fs::remove(p,e);}
 // Files of a chat its index no longer names.
 void tidy(int n,const Index& x){
  std::vector<std::string> keep={at(n,"kv").filename().string(),at(n,"meta").filename().string(),at(n,"t",x.tail).filename().string()};for(auto& m:x.marks)keep.push_back(at(n,"m",m.gen).filename().string());
  std::vector<fs::path> gone;each([&](int k,const fs::directory_entry& e){if(k==n&&std::find(keep.begin(),keep.end(),e.path().filename().string())==keep.end())gone.push_back(e.path());});std::error_code e;for(auto& p:gone)fs::remove(p,e);
 }
 u64 used()const{u64 n=0;each([&](int,const fs::directory_entry& x){std::error_code e;const auto s=x.file_size(e);if(!e)n+=s;});return n;}
 u64 room()const{std::error_code e;const auto s=fs::space(dir,e);return e?0:s.available;}
 std::vector<int> oldestFirst(){
  std::vector<std::pair<fs::file_time_type,int>> v;each([&](int n,const fs::directory_entry& x){last=std::max(last,n);std::error_code e;if(x.path().extension()==".meta")v.push_back({x.last_write_time(e),n});});
  std::sort(v.begin(),v.end());std::vector<int> r;for(auto& p:v)r.push_back(p.second);return r;
 }
 void put(int n,const Index& x){
  Pack p;p.add(&Magic,8);p.put(x.ids);p.put(x.pics);p.put(x.marks);p.put(x.sums);p.add(&x.tail,4);p.add(&x.tailSum,8);while(p.b.size()%8)p.b.push_back(0);const u64 s=sumOf(p.b.data(),p.b.size());p.add(&s,8);
  const auto tmp=at(n,"new");HANDLE f=CreateFileW(tmp.c_str(),GENERIC_WRITE,0,nullptr,CREATE_ALWAYS,0,nullptr);check(f!=INVALID_HANDLE_VALUE,"cannot write the index");DWORD got=0;
  const bool ok=WriteFile(f,p.b.data(),DWORD(p.b.size()),&got,nullptr)&&got==p.b.size()&&FlushFileBuffers(f);CloseHandle(f);
  check(ok&&MoveFileExW(tmp.c_str(),at(n,"meta").c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH),"cannot write the index");
 }
 bool get(int n,Index& x)const{
  try{
   std::ifstream f(at(n,"meta"),std::ios::binary);if(!f)return false;Pack p;p.b.assign(std::istreambuf_iterator<char>(f),{});if(p.b.size()<24||p.b.size()%8)return false;
   u64 s;memcpy(&s,p.b.data()+p.b.size()-8,8);p.b.resize(p.b.size()-8);if(s!=sumOf(p.b.data(),p.b.size())||memcmp(p.b.data(),&Magic,8))return false;p.at=8;
   x.ids=p.get<int>();x.pics=p.get<Pic>();x.marks=p.get<SavedMark>();x.sums=p.get<u64>();check(p.at+12<=p.b.size(),"index");memcpy(&x.tail,p.b.data()+p.at,4);memcpy(&x.tailSum,p.b.data()+p.at+4,8);
   return !x.marks.empty()&&x.marks.back().pos==int(x.ids.size());
  }catch(std::exception&){return false;}
 }
};
}
