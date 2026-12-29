// Isolated CUDA test: distinct learned groups per draft, with ties at the cutoff.
#include "../sweep.cuh"
#include <cstdio>
#include <set>
#include <cmath>
#include <vector>
using namespace hyper;
// Exercise the flat prefill path with the same score budget as attentionMany.
// With every score tied, the earliest Pick groups win. Pages 0..2 overlap
// that selection, and the recent tail must include the partial last group.
static bool promptBoundary(int end){
 const int groups=((end+4095)/4096)*1024,used=(end+3)/4,width=(end/4+15)&~15;
 const int limit=(8<<20)/width&~31;
 const int n=end%4?limit-1:limit,from=end-n,lists=(n+3)/4,stride=groups/64;
 auto zero=[](auto p,size_t elements){cu(cudaMemset(p,0,elements*sizeof(*p)));return p;};
 auto keys=zero(gpu<half>(size_t(groups)*128),size_t(groups)*128);
 auto iq=zero(gpu<half>(limit*512),limit*512);
 auto bounds=zero(gpu<half>(stride*512),stride*512);
 auto q=zero(gpu<float>(n*8192),n*8192),out=gpu<float>(n*4096);
 auto scores=gpu<float>(8<<20),pages=gpu<float>(n*stride);
 auto ids=gpu<int>(n*Ids),counts=gpu<int>(n),sizes=gpu<int>(lists);
 auto who=zero(gpu<unsigned>(size_t(limit/32)*groups),size_t(limit/32)*groups);
 auto seen=gpu<Seen>(lists*Union);
 auto flat=gpu<u8>(size_t(used)*Rec);
 cu(cudaMemset(flat,0x20,size_t(used)*Rec));
 cu(cudaMemset(out,0xff,n*4096*4));
 scoreMany<<<dim3((width/16+3)/4,lists),128>>>(iq,keys,scores,width);
 pageScore<<<dim3((end/Page+15)/16,n),128>>>(q,bounds,bounds,pages,nullptr,from,stride);
 choose<<<n,512,4*(256+used/32+2)>>>(scores,width,pages,stride,nullptr,from,ids,counts);
 gatherIds<<<n,256>>>(ids,counts,who,groups,n);
 unite<<<lists,512>>>(who,groups,used,seen,sizes,lists);
 attendMany<<<dim3(2,lists),128>>>(q,seen,sizes,flat,out,from,n);
 std::vector<float> result(n*4096);std::vector<int> lens(lists);std::vector<Seen> actual(lists*Union);
 cu(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
 cu(cudaMemcpy(lens.data(),sizes,lists*4,cudaMemcpyDeviceToHost));
 cu(cudaMemcpy(actual.data(),seen,actual.size()*sizeof(Seen),cudaMemcpyDeviceToHost));
 // int8 value 32, fp16 scale 0x2020, gate sigmoid(0).
 for(float v:result)if(!std::isfinite(v)||fabsf(v-0.12890625f)>1e-5f)return false;
 for(int i=0;i<lists;i++){
  int offset=0;
  for(int g=0;g<used;g++){
   unsigned mask=0;
   for(int t=0;t<Few&&Few*i+t<n;t++){
    const int live=from+Few*i+t+1;
    if(g<Pick||(g>=(live-Recent)/4&&4*g<live))mask|=1u<<t;
   }
   if(mask){
    const Seen item=actual[i*Union+offset++];
    if(item.group!=g||item.who!=mask)return false;
   }
  }
  if(offset!=lens[i])return false;
 }
 for(void* p:std::vector<void*>{keys,iq,bounds,q,out,scores,pages,ids,counts,sizes,who,seen,flat})cu(cudaFree(p));
 printf("prefill end=%d rows=%d masks and values OK\n",end,n);
 return true;
}
int main(){
 constexpr int maxGroups=1048576/4;
 auto scores=gpu<float>(W*maxGroups),pages=gpu<float>(W*4096);
 auto ids=gpu<int>(W*Ids),counts=gpu<int>(W);
 auto step=gpu<Step>(1);
 Cache cache{gpu<int>(maxGroups),gpu<int>(Slots),gpu<int>(Slots),gpu<u8>(size_t(Slots)*Rec),gpu<int>(1+2*Ids)};
 auto reset=[&]{remap<<<64,256>>>(cache.map,maxGroups,0);identity<<<4,256>>>(cache,0);};
 // Reuse a synthetic segment across segment pointers to bound test memory.
 auto dataSeg=gpu<u8>(size_t(Seg)*Rec);
 std::vector<u8> bytes(size_t(Seg)*Rec);
 for(size_t j=0;j<bytes.size();j++)bytes[j]=j%Rec>=4096?0x20:u8((j*17+j/256+j/Rec)%251);
 cu(cudaMemcpy(dataSeg,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
 std::vector<u8*> segments(maxGroups/Seg,dataSeg);
 auto ptrs=gpu<u8*>(segments.size());
 cu(cudaMemcpy(ptrs,segments.data(),segments.size()*sizeof(u8*),cudaMemcpyHostToDevice));
 auto q=gpu<float>(W*8192),y=gpu<float>(W*4096);auto part=gpu<Part>(W*128);
 std::vector<float> query(W*8192);
 for(int j=0;j<int(query.size());j++)query[j]=(j%41-20)*.01f;
 cu(cudaMemcpy(q,query.data(),query.size()*4,cudaMemcpyHostToDevice));
 std::vector<float> reference(W*4096),result(W*4096);
 for(int end:{262143,262144,262145,393216,524288,1048576}){
  const int stride=(end+3)/4;
  std::vector<float> data(W*stride,0);
  for(int t=0;t<W;t++)for(int k=0;k<Pick+1;k++)data[t*stride+2048+t*1024+k]=1;
  cu(cudaMemcpy(scores,data.data(),4*data.size(),cudaMemcpyHostToDevice));
  cu(cudaMemset(pages,0,W*4096*4));
  Step h{end-W,2,0,0};cu(cudaMemcpy(step,&h,sizeof h,cudaMemcpyHostToDevice));
  choose<<<W,512,4*(256+stride/32+1)>>>(scores,stride,pages,4096,step,0,ids,counts);
  std::vector<int> idx(W*Ids),sizes(W);
  cu(cudaMemcpy(idx.data(),ids,4*idx.size(),cudaMemcpyDeviceToHost));
  cu(cudaMemcpy(sizes.data(),counts,4*W,cudaMemcpyDeviceToHost));
  std::set<int> unique;
  for(int t=0;t<W;t++){
   if(sizes[t]<Pick||sizes[t]>Ids)return 2;
   for(int i=0;i<sizes[t];i++){
    int id=idx[t*Ids+i];
    if(id<0||id>=(h.pos+t+4)/4||(i&&id<=idx[t*Ids+i-1]))return 3;
    unique.insert(id);
   }
  }
  printf("end=%d union=%zu slots=%d excess=%d\n",end,unique.size(),Slots,int(unique.size())-Slots);
  if(unique.size()<=Slots)return 4;
  reset();
  for(int t=0;t<W;t++){
   Step one{h.pos+t,t+1,0,0};
   cu(cudaMemcpy(step,&one,sizeof one,cudaMemcpyHostToDevice));
   cachedAttention(q+t*8192,ids+t*Ids,counts+t,cache,{ptrs,0},part,step,1,0);
   settle<<<dim3(16,1),256>>>(q+t*8192,part,y+t*4096,64);
  }
  cu(cudaMemcpy(reference.data(),y,reference.size()*4,cudaMemcpyDeviceToHost));
  reset();
  for(int n=1;n<=W;n++){
   h.epoch+=2;
   cu(cudaMemcpy(step,&h,sizeof h,cudaMemcpyHostToDevice));
   cu(cudaMemset(part,0xff,sizeof(Part)*W*128));
   cachedAttention(q,ids,counts,cache,{ptrs,0},part,step,n,0);
   settle<<<dim3(16,n),256>>>(q,part,y,64);
   cu(cudaMemcpy(result.data(),y,n*4096*4,cudaMemcpyDeviceToHost));
   for(int j=0;j<n*4096;j++)if(!std::isfinite(result[j])||result[j]!=reference[j]){
    printf("mismatch width %d row %d channel %d\n",n,j/4096,j%4096);return 5;
   }
  }
 }
 puts("All windows match single-row attention.");
 for(int end:{262143,262144,262145,393216,524288,1048576})
  if(!promptBoundary(end)){fprintf(stderr,"prefill mismatch at %d\n",end);return 6;}
}
