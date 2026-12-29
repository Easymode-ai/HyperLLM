'use strict';
// node tests/run.js <exe|old> <out.json> [--experimental] [--ctx N] [--env K=V] case...   case = name:maxTokens, optional "+" prefix = append to the running conversation
const fs=require('fs'),path=require('path'),{spawn}=require('child_process'),{createInterface}=require('readline');
const root=path.resolve(__dirname,'../../..'),cfg=JSON.parse(fs.readFileSync(path.join(root,'engine/running.json'),'utf8'));
const dir=path.join(root,'native/out/testeng');
const load=n=>{
 if(/^long\d+$/.test(n)){const chat=load('prompt_chat'),all=load('tokens_long'),want=+n.slice(4)-chat.length;let a=[];while(a.length<want)a=a.concat(all.slice(0,want-a.length));return a.concat(chat)}
 if(fs.existsSync(n))return fs.readFileSync(n,'utf8').trim().split(/\s+/).map(Number);
 return fs.readFileSync(path.join(dir,n+'.txt'),'utf8').trim().split(/\s+/).map(Number)};
const argv=process.argv.slice(2),which=argv.shift(),out=argv.shift(),env={};let ctx=null;const cases=[];
const experimental=argv.includes('--experimental');
if(experimental)argv.splice(argv.indexOf('--experimental'),1);
while(argv.length){const a=argv.shift();if(a==='--ctx')ctx=argv.shift();else if(a==='--env'){const [k,v]=argv.shift().split('=');env[k]=v}else cases.push(a)}
const old=which==='old',exe=old?path.resolve(__dirname,'../../backup/strata.exe'):path.resolve(which);
if(which!=='old'&&!process.env.APPDRAFT)cfg.env={...cfg.env,STRATA_DMTP:'0'}; // the test decides, not the app's switch
const at=cfg.args.indexOf('--conversation-cache-mib');
const base={...cfg,args:cfg.args.slice(0,at<0?undefined:at).filter(x=>x!=='--conversation-spill-persist')};
if(process.env.NODRAFT)base.qwen4_mtp_mode='off';
if(process.env.SPEC)base.qwen4_mtp_spec=+process.env.SPEC;
if(process.env.MINP)base.qwen4_mtp_min_p=+process.env.MINP;
const launch=require('../../monitor/launch')(base);
launch.args=launch.args.filter(x=>x!=='--experimental');
if(experimental)launch.args.push('--experimental');
if(process.env.DMTP)launch.args.push('--dmtp','C:/strata-data/packs/qwen4-35b-a3b-gsq-rco-iq3_xxs/Qwen4-35B-A3B-dmtp-Q8_0.gguf','--dmtp-sure',process.env.DMTP);
if(ctx)launch.args[launch.args.indexOf('--max-context')+1]=ctx;
// Match profile.js for paired tests without editing the monitor's configuration.
if(process.env.RES){
 const value=process.env.RES,i=launch.args.indexOf('--vram-reserve-mib');
 if(!/^\d+$/.test(value))throw Error('RES must be a whole number of MiB');
 if(i<0)launch.args.push('--vram-reserve-mib',value);else launch.args[i+1]=value;
}
const log=fs.openSync(out+'.log','w'),t0=performance.now();
const p=spawn(exe,launch.args,{env:{...launch.env,STRATA_RESIDENT_HEADROOM_GIB:'4',...env},stdio:['pipe','pipe',log],windowsHide:true});
const rows=[];let i=-1,seq=[],toks=[],t,first,last,gap=0;
function next(){
 if(++i>=cases.length){p.stdin.end();return}
 let [,name,max]=cases[i].match(/^(.*?)(?::(\d+))?$/);if(name[0]==='+')seq=[...seq,...toks,...load(name.slice(1))];else seq=load(name);
 toks=[];first=0;gap=0;t=performance.now();p.stdin.write('GEN '+(max||64)+' '+seq.join(' ')+'\n')}
createInterface({input:p.stdout}).on('line',l=>{
 if(l.startsWith('READY')){console.log(l,Math.round(performance.now()-t0)+' ms');next()}
 else if(l.startsWith('T ')){const n=performance.now();if(!first)first=n-t;else gap=Math.max(gap,n-last);last=n;toks.push(parseInt(l.slice(2)))}
 else if(l.startsWith('PP')&&process.env.PP)console.log(Math.round(performance.now()-t)+' ms',l);
 else if(l.startsWith('ERR')){console.log(cases[i],l);rows.push({case:cases[i],err:l});next()}
 else if(l.startsWith('DONE')){const x=l.split(' '),r={case:cases[i],n:+x[1],prompt:+x[2],reused:+x[8],pp_ms:+x[3],first_ms:Math.round(first),pp_tps:Math.round((x[2]-x[8])*1000/x[3]),tps:+(1000*x[1]/x[4]).toFixed(1),gap:Math.round(gap),why:x[5],acc:x[6]+'/'+x[7]};console.log(JSON.stringify(r));rows.push({...r,tokens:toks});next()}
});
const kill=setTimeout(()=>{console.log('TIMEOUT');p.kill()},+(process.env.LIMIT||400)*1000);
p.on('exit',c=>{clearTimeout(kill);fs.writeFileSync(out,JSON.stringify(rows));if(c){console.log('exit',c,fs.readFileSync(out+'.log','utf8').slice(-600));process.exitCode=1}});
