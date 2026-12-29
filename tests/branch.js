// node tests/branch.js <exe> [seconds] [seed] : chats that share a long beginning, as the app sends them: follow-ups, new chats, switching, regenerate.
// Ends at the first error. At the end the engine compares its experts with the model file.
const fs=require('fs'),path=require('path'),{spawn}=require('child_process'),{createInterface}=require('readline');
const [exe,secs=60,seed=1,base=34000]=process.argv.slice(2),M='c:/strata-data/models/qwen4-35b-a3b/',D=path.resolve(__dirname,'../../../native/out/testeng'),load=n=>fs.readFileSync(path.join(D,n+'.txt'),'utf8').trim().split(/\s+/).map(Number);
let x=+seed*7919+1;const rnd=n=>(x=(x*1103515245+12345)%2147483648,Math.floor(x/2147483648*n));
const p=spawn(path.resolve(exe),['--native',M+'trunk40-GSQ-RCO-IQ3_XXS.gguf','--ple-gguf',M+'Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf','--expert-profile',M+'expert-profile-40x256.bin','--max-context','393216','--vram-reserve-mib','512','--mtp',M+'mtp-rt-blk40','--spec',process.env.SPEC||'3','--spec-min-p','0.5'],{env:{...process.env,HYPER_VERIFY:'1'}});
setTimeout(()=>{console.log('TIMEOUT, step running for',((Date.now()-stepAt)/1000).toFixed(1),'s; last line',((Date.now()-lineAt)/1000).toFixed(1),'s ago:',lastLine,'\n'+log.split('\n').slice(-5).join('\n'));p.kill();process.exitCode=1},(+secs+25)*1000).unref();
let log='',on,r,lastLine='',lineAt=Date.now(),stepAt=Date.now();p.stderr.on('data',d=>log+=d);const ready=new Promise(k=>on=k);
createInterface({input:p.stdout}).on('line',l=>{lastLine=l.slice(0,80);lineAt=Date.now();const w=l.split(' ');if(w[0]==='READY')on();if(!r)return;if(w[0]==='RESUME')r.reused=+w[1];if(w[0]==='T')r.toks.push(+w[1]);if(w[0]==='ERR')r.err=l;if(w[0]==='DONE'||w[0]==='ERR')on()});
const gen=async(ids,max)=>{r={toks:[]};stepAt=Date.now();const w=new Promise(k=>on=k);p.stdin.write(`GEN ${max} ${ids.join(' ')}\n`);await w;return r};
const seen=new Map(),t0=Date.now();
(async()=>{
 await ready;const long=load('tokens_long'),B=load('prompt_chat'),A=load('prompt_code'),L=long.slice(0,+base),chats=[];let n=0;
 while(Date.now()-t0<secs*1000){
  const plan=process.env.PLAN;if(plan&&n>=plan.length)break;const k=plan?{n:0,f:3,l:6,a:9}[plan[n]]:rnd(10);let c,what;
  if(!chats.length||k<2){c={ids:[...L,...B.slice(rnd(1000),1000+rnd(600))]};chats.push(c);what='new'}
  else{c=chats[rnd(chats.length)];if(k<8){what='follow-up';c.ids=[...c.ids,...c.last,...(k<5?A:long.slice(40000+rnd(9000),50000+rnd(2500)))]}else what='again'}
  const g=await gen(c.ids,20+rnd(150)),key=c.ids.length+':'+c.ids.slice(-40).join();
  const old=seen.get(key),m=old?Math.min(old.length,g.toks.length):0,same=old?old.slice(0,m).join()===g.toks.slice(0,m).join():'-';if(!old||old.length<g.toks.length)seen.set(key,g.toks);
  console.log(++n,what,'chat',chats.indexOf(c),c.ids.length,'reused',g.reused,'wrote',g.toks.length,'same',same,((Date.now()-stepAt)/1000).toFixed(1)+' s',g.err||'');
  if(process.env.REPLIES)fs.appendFileSync(process.env.REPLIES,c.ids.length+' '+g.toks.join(' ')+'\n');
  if(g.err)fs.writeFileSync(process.env.DUMP||'trace/failed.txt',c.ids.join(' '));
  if(same===false){let d=0;while(old[d]===g.toks[d])d++;console.log('differs from word',d,'of',m,':',old.slice(d,d+4).join(' '),'|',g.toks.slice(d,d+4).join(' '));fs.writeFileSync(process.env.DUMP||'trace/failed.txt',[...c.ids,...old.slice(0,d)].join(' '));}
  if(g.err||same===false){process.exitCode=1;break}c.last=g.toks;
 }
})().finally(()=>{const k=setTimeout(()=>p.kill(),20000);p.on('close',()=>{clearTimeout(k);console.log(log.split('\n').slice(-7).join('\n'))});p.stdin.end()});
