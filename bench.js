'use strict';
const fs=require('fs'),path=require('path'),{spawn}=require('child_process'),{createInterface}=require('readline');
const cfg=require('../../engine/running.json');
const value=k=>cfg.args[cfg.args.indexOf(k)+1];
const prompt=fs.readFileSync(path.join(__dirname,'prompt.txt'),'utf8').trim();
const ids=prompt.split(/\s+/);
const tokenizer=require('../monitor/tokenizer')(cfg.tokenizer);
async function test(which,round){
 const old=which==='original';
 const launch=require('../monitor/launch')({...cfg,qwen4_mtp_mode:'off',args:cfg.args.slice(0,cfg.args.indexOf('--conversation-cache-mib')).filter(x=>x!=='--conversation-spill-persist')});
 const exe=old?path.resolve(__dirname,'../backup/strata.exe'):path.resolve(__dirname,'HyperLLM.exe');
 const args=old?launch.args:['--native','--ple-gguf','--expert-profile'].map(value);
 const now=()=>performance.now(),begin=now(),p=spawn(exe,args,{windowsHide:true,env:{...launch.env,STRATA_RESIDENT_HEADROOM_GIB:'4'}});
 const exit=new Promise(resolve=>p.on('exit',resolve));
 const timeout=setTimeout(()=>p.kill(),100000);
 let ready,first,token,internal,loaded,log='';
 const lineReader=createInterface({input:p.stderr});
 lineReader.on('line',s=>{
  log+=s+'\n';
  if(s.startsWith('All 40 layers ready')){ready=now();loaded=+s.split(' ')[4]}
  if(s.startsWith('Forward '))internal=+s.split(' ')[1];
 });
 if(!old)p.stdin.end(prompt+'\n');
 try{
  for await(const line of createInterface({input:p.stdout})){
   if(line.startsWith('READY ')){ready=now();p.stdin.write('GEN 1 '+prompt+'\n')}
   if(line.startsWith('T ')){first=now();token=parseInt(line.slice(2))}
   if(line.startsWith('DONE ')){internal=+line.split(' ')[3]+ +line.split(' ')[4];p.stdin.end()}
   if(line.startsWith('ERR')){console.error(line);p.stdin.end()}
  }
  const code=await exit;
  fs.writeFileSync(path.join(__dirname,which+round+'.log'),log);
  if(code||!first)throw Error('Engine stopped '+code+' '+log.slice(-400));
  let row={which,round,prompt:ids.length,token,text:tokenizer.decode[token].toString(),startup_ms:Math.round(ready-begin),forward_ms:Math.round(first-ready),total_ms:Math.round(first-begin),internal,loaded};
  console.log(row);fs.appendFileSync(path.join(__dirname,'timing.jsonl'),JSON.stringify(row)+'\n');
 }finally{clearTimeout(timeout);if(p.exitCode===null)p.kill()}
}
(async()=>{let i=1;for(const name of process.argv.slice(2)){await test(name,i++);await new Promise(r=>setTimeout(r,1000))}})().catch(e=>{console.error(e);process.exitCode=1});
