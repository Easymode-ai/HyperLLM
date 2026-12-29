#pragma once
#include <cuda.h>
#include "quant.cuh"
namespace hyper {
// One address range backed by separate 64 MiB blocks, so the engine can hand
// VRAM back to Windows from the end without moving anything else.
struct Vram{
 static constexpr size_t Chunk=64<<20,Most=size_t(64)<<30;
 u8* base=nullptr;std::vector<CUmemGenericAllocationHandle> blocks;
 static void ok(CUresult r){if(r!=CUDA_SUCCESS){const char* s="VRAM mapping";cuGetErrorString(r,&s);throw std::runtime_error(s);}}
 size_t bytes()const{return blocks.size()*Chunk;}
 void grow(size_t count){
  if(!base){CUdeviceptr p;ok(cuMemAddressReserve(&p,Most,0,0,0));base=(u8*)p;}
  while(count--){
   CUmemAllocationProp a{};a.type=CU_MEM_ALLOCATION_TYPE_PINNED;a.location={CU_MEM_LOCATION_TYPE_DEVICE,0};
   CUmemGenericAllocationHandle h;ok(cuMemCreate(&h,Chunk,&a,0));const CUdeviceptr at=(CUdeviceptr)base+bytes();
   CUresult r=cuMemMap(at,Chunk,0,h,0);if(r!=CUDA_SUCCESS){cuMemRelease(h);ok(r);}
   CUmemAccessDesc d{};d.location=a.location;d.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;ok(cuMemSetAccess(at,Chunk,&d,1));blocks.push_back(h);
  }
 }
 void shrink(){ // the card must be idle
  if(blocks.empty())return;const CUdeviceptr at=(CUdeviceptr)base+bytes()-Chunk;
  ok(cuMemUnmap(at,Chunk));ok(cuMemRelease(blocks.back()));blocks.pop_back();
 }
};
}
