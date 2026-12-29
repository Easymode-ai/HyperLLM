// Generate test-only variants from the current kernels. No production files are written.
const fs=require('fs'),path=require('path');
process.chdir(path.resolve(__dirname,'..'));
function variant(file,name,edits){
 const source=fs.readFileSync(file+'.cuh','utf8').replaceAll('\r','');
 const at=source.indexOf('void '+name+'(');
 const start=source.lastIndexOf('\n',at)+1,end=source.indexOf('\n}',at)+2;
 if(at<0||end<=at)throw Error('kernel missing '+name);
 let code=source.slice(start,end).replace('void '+name+'(','void alt_'+name+'(');
 for(const [a,b] of edits){
  if(!code.includes(a))throw Error(name+' missing '+a);
  code=code.replaceAll(a,b);
 }
 return code;
}
const variants=[
 variant('moe','unpackExperts',[['const int type=j.type[part];','const int type=21;']]),
 variant('moe','expertIn',[['#pragma unroll 3','#pragma unroll 6']]),
 variant('moe','expertOut',[['#pragma unroll 3','#pragma unroll 6']]),
 // Only for full 128-entry runs with no padding IDs.
 variant('moe','expertIn',[['alt_expertIn','full_expertIn'],['xr=16*r.n','xr=128'],
  ['else if(y<128+xr&&token[y-128]>=0)p=x','else p=x'],['if(from[q])__pipeline','__pipeline']]),
 variant('moe','expertOut',[['alt_expertOut','full_expertOut'],['xr=16*r.n','xr=128'],
  ['if(q>=0)atomicAdd','atomicAdd']]),
 variant('sweep','attendMany',[['Q[16][32][16]','Q[16][33][16]']]),
 variant('sweep','attendMany',[['alt_attendMany','relaxed_attendMany'],['__launch_bounds__(128,3)','__launch_bounds__(128,2)']])
];
fs.mkdirSync('trace',{recursive:true});
fs.writeFileSync('trace/variants.cuh','namespace hyper {\n'+variants.join('\n')+'\n}\n');
