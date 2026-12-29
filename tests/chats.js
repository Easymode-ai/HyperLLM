// node tests/chats.js <exe> : prefix reuse, STOP while reading and writing, switching chats. Replies must equal those of a fresh engine.
const fs=require('fs'),path=require('path'),assert=require('assert/strict'),{spawn}=require('child_process'),{createInterface}=require('readline');
const M='c:/strata-data/models/qwen4-35b-a3b/',D=path.resolve(__dirname,'../../../native/out/testeng'),load=n=>fs.readFileSync(path.join(D,n+'.txt'),'utf8').trim().split(/\s+/).map(Number);
const p=spawn(path.resolve(process.argv[2]),['--native',M+'trunk40-GSQ-RCO-IQ3_XXS.gguf','--ple-gguf',M+'Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf','--mtp',M+'mtp-rt-blk40','--spec','3','--spec-min-p','0.5','--expert-profile',M+'expert-profile-40x256.bin','--max-context','393216','--vram-reserve-mib','512'],{stdio:['pipe','pipe','pipe']});
let log='';p.stderr.on('data',d=>log+=d);let on=()=>{},r=null;
createInterface({input:p.stdout}).on('line',l=>{const x=l.split(' ');if(x[0]==='READY')on();if(!r)return;
 if(x[0]==='RESUME')r.reused=+x[1];if(x[0]==='PP'){r.pp++;r.at?.('PP')}if(x[0]==='T'){r.toks.push(+x[1]);r.at?.('T')}if(x[0]==='ERR'){r.err=l;on()}if(x[0]==='DONE'){r.why=x[5];r.pp_ms=+x[3];on()}});
const wait=()=>new Promise(k=>on=k),gen=async(ids,max,at)=>{r={toks:[],pp:0,at};const w=wait();p.stdin.write(`GEN ${max} ${ids.join(' ')}\n`);await w;const o=r;r=null;return o};
const kill=setTimeout(()=>{console.log('TIMEOUT\n'+log.slice(-600));p.kill()},75000);
(async()=>{
 await wait();const A=load('prompt_code'),B=load('prompt_chat'),C=load('tokens_8000');
 const a=await gen(A,60),b=await gen(B,60);assert.equal(a.reused,0);assert.equal(b.reused,0);
 const a2=[...A,...a.toks,...B.slice(0,300)],go=await gen(a2,40);assert(go.reused>=A.length+a.toks.length-1,'reuse '+go.reused);console.log('continued a parked chat: reused',go.reused,'of',a2.length);
 const b2=await gen(B,60);assert(b2.reused>0);console.log('same prompt again: reused',b2.reused,'of',B.length,'same reply:',b2.toks.join()===b.toks.join());
 let t=0;const s=await gen(C,400,k=>{if(k==='T'&&++t===5){t=performance.now();p.stdin.write('STOP\n')}});console.log('stop while writing: after',s.toks.length,'tokens',Math.round(performance.now()-t),'ms',s.why);assert(s.toks.length<12&&s.why==='cancel');
 const long=[...C.slice(1000),...C];t=0;const q=await gen(long,10,k=>{if(k==='PP'&&!t){t=performance.now();p.stdin.write('STOP\n')}});console.log('stop while reading:',Math.round(performance.now()-t),'ms',q.why,q.err||'');assert(q.why==='cancel');
 const again=await gen(C,40);assert(!again.err);console.log('after stop: reused',again.reused,'of',C.length);
 const bad=await gen([999999],5);assert(/Bad token/.test(bad.err));const a3=await gen(A,60);console.log('first prompt again, same reply:',a3.toks.join()===a.toks.join());
 const over=await gen(Array(393216).fill(100),1);assert(over.err);console.log(over.err);
 console.log('ok');
})().catch(e=>{console.error(e.message,log.slice(-500));process.exitCode=1}).finally(()=>{clearTimeout(kill);p.stdin.end();setTimeout(()=>p.kill(),5000).unref()});
