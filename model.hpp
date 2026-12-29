#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <memory>
#include <iostream>
#include <fstream>
#include <sstream>
#include <array>
namespace hyper {
using u8=uint8_t; using u32=uint32_t; using u64=uint64_t;
inline void check(bool ok,const std::string& what){if(!ok)throw std::runtime_error(what);}
struct File {
 const u8* data=nullptr;
 u64 size=0;
 explicit File(const std::string& path){
  HANDLE f=CreateFileA(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
  check(f!=INVALID_HANDLE_VALUE,"Cannot open "+path);
  LARGE_INTEGER n{};
  HANDLE map=GetFileSizeEx(f,&n)&&n.QuadPart>0?CreateFileMappingW(f,nullptr,PAGE_READONLY,0,0,nullptr):nullptr;
  CloseHandle(f);
  check(map!=nullptr,"Mapping "+path);
  size=n.QuadPart;
  data=(const u8*)MapViewOfFile(map,FILE_MAP_READ,0,0,0);CloseHandle(map);
  check(data!=nullptr,"View "+path);
 }
 File(const File&)=delete;
 ~File(){if(data)UnmapViewOfFile(data);}
};
struct Reader{
 const File& f;u64 p=0;
 const u8* take(u64 bytes){
  if(bytes>f.size-p)throw std::runtime_error("truncated GGUF");
  auto ptr=f.data+p;p+=bytes;return ptr;
 }
 template<class T>T get(){T v;memcpy(&v,take(sizeof(v)),sizeof(v));return v;}
 std::string str(){auto n=get<u64>();check(n<1048576,"GGUF name too long");return {(const char*)take(n),size_t(n)};}
 void skip(u32 t,u64 n,int depth=0){
  static constexpr int width[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
  check(t<13&&depth<=3&&n<=16777216,"GGUF metadata");
  if(width[t]){take(n*width[t]);return;}
  if(t==8){while(n--)take(get<u64>());return;}
  while(n--){auto type=get<u32>();auto count=get<u64>();skip(type,count,depth+1);}
 }
};
struct Tensor {
 const u8* data=nullptr;
 u64 offset=0,x=1,y=1,z=1,span=0;
 u32 type=0;
};
struct GG:File {
 std::unordered_map<std::string,Tensor> weights;
 std::unordered_map<std::string,std::vector<u64>> arrays;
 explicit GG(const std::string& path):File(path){
  Reader r{*this};
  check(r.get<u32>()==0x46554747&&r.get<u32>()==3,"GGUF v3 expected");
  auto n=r.get<u64>(),kv=r.get<u64>();check(n&&n<100000&&kv<100000,"invalid directory size");
  u32 align=32;
  while(kv--){
   auto key=r.str();auto t=r.get<u32>();
   if(key=="general.alignment"&&t==4)align=r.get<u32>();
   else if(t==9&&key.find("ple.")!=std::string::npos){
    auto elem=r.get<u32>();auto count=r.get<u64>();
    if((elem==10||elem==11||elem==4||elem==5)&&count<=256){
     auto& a=arrays[key];while(count--)a.push_back(elem>=10?r.get<u64>():r.get<u32>());
    }else r.skip(elem,count);
   }else r.skip(t,1);
  }
  check(align&&align<=65536&&(align&(align-1))==0,"alignment");
  weights.reserve(n);
  std::vector<Tensor*> sorted;
  while(n--){
   auto key=r.str();auto dims=r.get<u32>();
   check(dims>=1&&dims<=4,"rank "+key);
   auto pair=weights.emplace(key,Tensor{});check(pair.second,"duplicate "+key);
   auto& t=pair.first->second;
   t.x=r.get<u64>();if(dims>1)t.y=r.get<u64>();if(dims>2)t.z=r.get<u64>();
   if(dims>3)check(r.get<u64>()==1,"unsupported fourth dimension");
   t.type=r.get<u32>();t.offset=r.get<u64>();
   check(t.x&&t.y&&t.z&&t.x<1ull<<32&&t.y<1ull<<32&&t.z<65536,"dimensions");
   sorted.push_back(&t);
  }
  u64 base=(r.p+align-1)&~u64(align-1);check(base<size,"bad data start");
  std::sort(sorted.begin(),sorted.end(),[](auto a,auto b){return a->offset<b->offset;});
  u64 end=size-base;
  for(auto it=sorted.rbegin();it!=sorted.rend();++it){
   auto& t=**it;check(t.offset<end&&!(t.offset%align),"bad tensor offset");
   t.span=end-t.offset;end=t.offset;t.data=data+base+t.offset;
  }
 }
 const Tensor& at(const std::string& key)const{
  auto it=weights.find(key);if(it==weights.end())throw std::runtime_error("Missing "+key);
  return it->second;
 }
};
}
