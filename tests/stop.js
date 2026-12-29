'use strict';
// node tests/stop.js <exe> <ids file> : stops a long prompt at many moments, starts another at once; the reply must stay the same every time.
const fs=require('fs'),path=require('path'),{spawn}=require('child_process');const cfg=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../../../engine/running.json'),'utf8'));
cfg.env={...cfg.env,STRATA_DMTP:'0'};cfg.args=cfg.args.filter(x=>x!=='--conversation-spill-persist'); // the person's saved chats are not for tests
const launch=require('../../monitor/launch')(cfg),ids=fs.readFileSync(process.argv[3],'utf8').trim().split(/\s+/);const A=ids.slice(0,20000),B=ids.slice(30000,42000);
const p=spawn(path.resolve(process.argv[2]),launch.args,{env:{...launch.env,STRATA_RESIDENT_HEADROOM_GIB:'4'},stdio:['pipe','pipe','ignore'],windowsHide:true});
let buf='',got=[],wake=null;p.stdout.on('data',d=>{buf+=d;let k;while((k=buf.indexOf('\n'))>=0){const l=buf.slice(0,k).trim();buf=buf.slice(k+1);if(l.startsWith('T '))got.push(l.slice(2).split(' ')[0]);else if(/^(READY|DONE|ERR)/.test(l)&&wake){const w=wake;wake=null;w(l)}}});
const next=()=>new Promise(ok=>wake=ok),limit=setTimeout(()=>{console.log('TIMEOUT');p.kill();process.exitCode=1},90000);
(async()=>{await next();const ask=(x,ms)=>{got=[];const r=next();p.stdin.write('GEN 16 '+x.join(' ')+'\n');if(ms!=null)setTimeout(()=>p.stdin.write('STOP\n'),ms);return r};
 await ask(B.slice(0,9000));await ask(B);const want=got.join(' '); // the same steps without a stop, on an empty engine
 let bad=0,n=0;
 for(const ms of [0,5,30,60,90,130,200,400,900,1900,2150,2400,2700]){const a=[ms%7,...A.slice(1)].map(String);const r=await ask(a,ms);const b=[...B];const s=await ask(b.slice(0,9000));const t=await ask(b);const same=got.join(' ')===want;n++;if(!same||/^ERR/.test(s+t))bad++;console.log(ms+' ms:',r.split(' ').slice(0,6).join(' '),'| then reused',s.split(' ')[8],t.split(' ')[8],'text',got.slice(0,6).join(' '),same?'same':'DIFFERENT')}
 console.log(n+' stops,',bad,'bad');clearTimeout(limit);p.stdin.write('QUIT\n');p.stdin.end()})();
