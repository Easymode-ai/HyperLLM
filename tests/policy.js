// node tests/policy.js routes.bin [places] : replays recorded expert choices (HYPER_ROUTES=file) against rules for who stays on the card.
// Prints fetches and exchanges per token. 'limit' knows the future: no rule can do better.
const fs=require('fs');const b=fs.readFileSync(process.argv[2]),R=new Int32Array(b.buffer.slice(b.byteOffset,b.byteOffset+(b.length&~1279))),T=R.length/320|0,slots=+(process.argv[3]||5278);
const p=fs.readFileSync('c:/strata-data/models/qwen4-35b-a3b/expert-profile-40x256.bin'),rank=[];for(let i=0;i<10240;i++){const v=p.readUInt32LE(24+4*i);rank.push((v&65535)*256+(v>>>16))}
// layers whose experts have the same number of bytes can trade places
const kind={};'6 11 17 18 33|1|7 15 16 19 20 21 23 24 25 27 29 30 31 32 36 38 39|5 22|37|35|12|8 10|26|13 34|3 28|2|0 4 9 14'.split('|').forEach((g,i)=>g.split(' ').forEach(l=>kind[l]=i));
function run({decay=.95,slow=0,mix=0,gain=0,own=2,share='layer',prior=.5,limit=false}){
 const on=new Uint8Array(10240),A=new Float64Array(10240),Z=new Float64Array(10240),next=[],at=new Int32Array(10240);
 rank.forEach((k,i)=>{on[k]=i<slots;A[k]=prior*(1-i/10240);Z[k]=prior*(1-i/10240)});
 if(limit){for(let k=0;k<10240;k++)next.push([]);for(let t=0;t<T;t++)for(let j=0;j<320;j++)next[(j>>3)*256+R[t*320+j]].push(t);}
 const group=l=>share==='layer'?'l'+l:share==='size'?'k'+kind[l]:'all',G={};for(let l=0;l<40;l++)(G[group(l)]||=[]).push(l);const residents={};for(const g in G){residents[g]=[];for(const l of G[g])for(let e=0;e<256;e++)if(on[l*256+e])residents[g].push(l*256+e)}
 let w=1,v=1,miss=0,sw=0,n=0;const by=Array(40).fill(0);
 const value=k=>limit?-(next[k][at[k]]??1e9):A[k]/w+mix*Z[k]/v;
 for(let t=0;t<T;t++){w/=decay;if(slow)v/=slow;const count=t>=300;if(count)n++;
  for(let l=0;l<40;l++){const m=[];for(let j=0;j<8;j++){const k=l*256+R[t*320+l*8+j];A[k]+=w;Z[k]+=v;if(limit)while(next[k][at[k]]<=t)at[k]++;if(!on[k]){m.push(k);if(count){miss++;by[l]++}}}
   for(const k of m.slice(0,own)){const r=residents[group(l)];let o=0,best=Infinity;for(let i=0;i<r.length;i++){const x=value(r[i]);if(x<best){best=x;o=i}}
    if(value(k)>best+gain){on[r[o]]=0;on[k]=1;r[o]=k;if(count)sw++}}}
  if(w>1e200){for(let k=0;k<10240;k++)A[k]/=w;w=1}}
 return (miss/n).toFixed(1).padStart(6)+(sw/n).toFixed(1).padStart(7)+'   by layer '+[0,10,20,30].map(a=>(by.slice(a,a+10).reduce((x,y)=>x+y)/n).toFixed(1)).join(' ');
}
module.exports={run,T};
if(require.main===module){console.log(T,'tokens,',slots,'places: fetches, exchanges per token');
 const want=(process.argv[4]||'').split(';').filter(Boolean);const all=want.length?want.map(x=>eval('({'+x+'})')):[{},{limit:true},{limit:true,share:'size'},{share:'size'},{share:'all'},{decay:.98},{decay:.99},{decay:.995},{decay:.99,share:'size'},{decay:.9,slow:.995,mix:.5}];
 for(const o of all)console.log(JSON.stringify(o).padEnd(58),run(o));}
