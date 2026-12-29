'use strict';
// node tests/save.js <exe> [ids file] [tokens] [branch | picture <file from the encoder>] : saves a chat, starts the engine again, goes on; damaged files must be noticed. Works in a folder of its own.
const fs=require('fs'),os=require('os'),path=require('path'),assert=require('assert/strict'),{spawn}=require('child_process'),{createInterface}=require('readline');
const cfg=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../../../engine/running.json'),'utf8')),D=path.resolve(__dirname,'../../../native/out/testeng');
const load=f=>fs.readFileSync(f,'utf8').trim().split(/\s+/).map(Number),all=load(process.argv[3]||path.join(D,'tokens_8000.txt')),A=all.slice(0,+process.argv[4]||6000),B=load(path.join(D,'prompt_chat.txt')).concat(all.slice(100,3100)),more=load(path.join(D,'prompt_code.txt'));
const dir=fs.mkdtempSync(path.join(process.env.SAVE_DIR||path.resolve(__dirname,'../trace'),'save-'));let log='';
function start(store=true){
 const c={...cfg,env:{...cfg.env,STRATA_DMTP:'0'},args:[...cfg.args]};for(const k of['--conversation-spill-dir']){const i=c.args.indexOf(k);if(i>=0)c.args[i+1]=dir}if(!store)c.args=c.args.filter(x=>x!=='--conversation-spill-persist');
 const l=require('../../monitor/launch')(c),p=spawn(path.resolve(process.argv[2]),l.args,{env:{...l.env,HYPER_SAVE_NOW:'1',HYPER_VERIFY:''},stdio:['pipe','pipe','pipe'],windowsHide:true});let on,r=null,bye;p.stderr.on('data',d=>log+=d);
 createInterface({input:p.stdout}).on('line',s=>{const x=s.split(' ');if(x[0]==='READY')on();if(!r)return;if(x[0]==='RESUME')r.reused=+x[1];if(x[0]==='T')r.toks.push(+x[1]);if(x[0]==='ERR'){r.err=s;on()}if(x[0]==='DONE'){r.ms=+x[3];on()}});
 const ready=new Promise(k=>on=k),gone=new Promise(k=>p.on('exit',k));
 return{ready,gen:async(ids,n,file)=>{r={toks:[]};const t=performance.now(),w=new Promise(k=>on=k);p.stdin.write(`${file?'GENI '+n+' '+file:'GEN '+n} ${ids.join(' ')}\n`);await w;const o=r;r=null;o.wall=performance.now()-t;if(o.err)throw Error(o.err);return o},end:async()=>{p.stdin.write('QUIT\n');await gone},kill:async()=>{p.kill();await gone}};
}
const saved=async n=>{for(let i=0;i<150&&(log.match(/ saved: /g)||[]).length<n;i++)await new Promise(k=>setTimeout(k,100));assert((log.match(/ saved: /g)||[]).length>=n,'not saved')};
const stop=setTimeout(()=>{console.log('TIMEOUT\n'+log.slice(-1500));process.exit(1)},110000);
(async()=>{
 if(process.argv[5]==='picture'){ // the picture lies across the border of two prompt chunks
  const f=path.resolve(process.argv[6]),n=fs.readFileSync(f).readInt32LE(4),q=load(path.join(D,'prompt_code.txt')),P=[...all.slice(0,8192-100),248053,...Array(n).fill(248056),248054,...q],f2=f+'.other';const o=Buffer.from(fs.readFileSync(f));for(let i=20;i<o.length;i+=4)o.writeFloatLE(o.readFloatLE(i)*.5,i);fs.writeFileSync(f2,o);
  try{let e=start();await e.ready;const a=await e.gen(P,30,f),N=[...P,...a.toks,...more],b=await e.gen(N,30,f);await saved(1);await e.kill();
   e=start();await e.ready;const c=await e.gen(N,30,f);assert.deepEqual(c.toks,b.toks);assert(c.reused>=N.length-1);const g=[...N,...c.toks,...more],d=await e.gen(g,30,f);const x=await e.gen(g,5,f2);assert(x.reused<8192-99,'another picture was taken for the same: '+x.reused);await e.end();
   e=start(false);await e.ready;const y=await e.gen(g,30,f);console.log('picture chat after a restart: reused',c.reused,'of',N.length+', same reply; other picture: reused',x.reused+'; read as a whole:',y.toks.join()===d.toks.join()?'same reply':'other reply');await e.end();console.log('ok')}finally{fs.rmSync(f2,{force:true})}return}
 if(process.argv[5]==='branch'){ // saved records behind the branch have to change
  const C=all.slice(0,21000),E=[...all.slice(0,17000),...B];let e=start();await e.ready;await e.gen(C,10);await saved(1);const a=await e.gen(E,30);await saved(2);const f=await e.gen([...E,...a.toks,...more],20);await saved(3);await e.kill();
  e=start();await e.ready;const b=await e.gen([...E,...a.toks,...more],20);assert.deepEqual(b.toks,f.toks);assert(b.reused>E.length);await e.end();
  e=start(false);await e.ready;const c=await e.gen(E,30);assert.deepEqual(c.toks,a.toks);await e.end();console.log('branch at',a.reused,'of 21000: after a restart reused',b.reused,Math.round(b.wall),'ms, same replies as without saving\nok');return}
 let e=start();await e.ready;const a=await e.gen(A,40),next=[...A,...a.toks,...more];const b=await e.gen(next,40);await saved(1);const k=[...next,...b.toks,...more];const k1=await e.gen(k,30);await saved(2);
 const c0=await e.gen([...k,...more],40); // the truth for later
 await e.kill();                                    // as the app does it; the last turn is not saved
 e=start();await e.ready;const b2=await e.gen(k,30);assert.deepEqual(b2.toks,k1.toks);assert(b2.reused>=k.length-1,"reused "+b2.reused);console.log('after a hard stop: reused',b2.reused,'of',k.length,Math.round(b2.wall),'ms, same reply');
 const c1=await e.gen([...k,...more],40);assert.deepEqual(c1.toks,c0.toks);console.log('goes on: reused',c1.reused,'same reply');
 const d=await e.gen(B,20);assert.equal(d.reused,0);await e.end(); // saves both
 e=start();await e.ready;const c2=await e.gen([...k,...more],40),d2=await e.gen(B,20);assert.deepEqual(c2.toks,c0.toks);assert.deepEqual(d2.toks,d.toks);assert(d2.reused>=B.length-1);console.log('two chats after QUIT: reused',c2.reused,d2.reused,'same replies');await e.end();
 const sub=path.join(dir,fs.readdirSync(dir)[0]),kv=fs.readdirSync(sub).filter(f=>/\.(kv|t\d+)$/.test(f));for(const f of kv){const h=fs.openSync(path.join(sub,f),'r+');fs.writeSync(h,Buffer.from([1,2,3,4,5,6,7,8]),0,8,5000000);fs.closeSync(h)}
 log='';e=start();await e.ready;const x=await e.gen(k,30);assert.equal(x.reused,0);assert(/cannot be used/.test(log));console.log('damaged files: noticed, read again');await e.end();
 e=start(false);await e.ready;const y=await e.gen(k,5);assert.equal(y.reused,0);assert(!/Saved conversations/.test(log.split('READY').pop().slice(-300)));await e.end();console.log('switched off: nothing used');
 console.log('ok');
})().catch(e=>{console.log('FAILED',e.message,'\n'+log.slice(-1800));process.exitCode=1}).finally(()=>{clearTimeout(stop);setTimeout(()=>fs.rmSync(dir,{recursive:true,force:true,maxRetries:5,retryDelay:300}),1500)});
