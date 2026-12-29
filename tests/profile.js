// node tests/profile.js <exe> <out dir> case...  : kernel times with Nsight Systems, split into reading and writing
const {spawnSync}=require('child_process'),fs=require('fs'),path=require('path');const [exe,out,ids,max,...env]=process.argv.slice(2);
const ns='C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.2/target-windows-x64/nsys.exe';
const M='c:/strata-data/models/qwen4-35b-a3b/';const t=fs.readFileSync(ids,'utf8').trim().split(/\s+/).join(' ');
const wrap=['profile','--trace=cuda','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node','--export=sqlite','--force-overwrite=true','-o',out,'cmd.exe','/c',out+'.cmd'];const args=['--native',M+'trunk40-GSQ-RCO-IQ3_XXS.gguf','--ple-gguf',M+'Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf','--expert-profile',M+'expert-profile-40x256.bin','--max-context',process.env.CTX||'65536','--vram-reserve-mib',process.env.RES||'768',...(process.env.MTP==='0'?[]:['--mtp',M+'mtp-rt-blk40','--spec',process.env.SPEC||'3'])];
if(process.env.DMTP)args.push('--dmtp','C:/strata-data/packs/qwen4-35b-a3b-gsq-rco-iq3_xxs/Qwen4-35B-A3B-dmtp-Q8_0.gguf','--dmtp-sure',process.env.DMTP);
fs.writeFileSync(out+'.txt',`GEN ${max} ${t}\nQUIT\n`);fs.writeFileSync(out+'.cmd','@"'+path.resolve(exe)+'" '+args.join(' ')+' <"'+out+'.txt"\r\n');
// nsys starts the engine through cmd.exe: a plain timeout would leave the engine running with its VRAM. The whole tree ends.
const drv="const {spawn,spawnSync}=require('child_process');const p=spawn(process.argv[1],process.argv.slice(2),{stdio:'inherit'});const k=setTimeout(()=>{console.error('TIMEOUT');spawnSync('taskkill',['/PID',String(p.pid),'/T','/F'],{stdio:'ignore'})},55000);p.on('exit',c=>{clearTimeout(k);process.exitCode=c??1})";
const r=spawnSync(process.execPath,['-e',drv,ns,...wrap],{encoding:'utf8',env:{...process.env,...Object.fromEntries(env.map(e=>e.split('=')))}});
{const q="Get-CimInstance Win32_Process | ? {$_.ExecutablePath -eq '"+path.resolve(exe)+"' -and $_.CreationDate -gt (Get-Date).AddSeconds(-120)} | % {$_.ProcessId}";
 const left=(spawnSync('powershell.exe',['-NoProfile','-Command',q],{encoding:'utf8'}).stdout||'').trim().split(/\s+/).filter(Boolean);
 for(const id of left){console.log('leftover engine stopped',id);spawnSync('taskkill',['/PID',id,'/T','/F'],{stdio:'ignore'})}}
console.log((r.stdout||'').split('\n').filter(l=>/^(DONE|ERR)/.test(l)).join('\n'),r.status,(r.stderr||'').slice(-1200));
const {DatabaseSync}=require('node:sqlite');const db=new DatabaseSync(out+'.sqlite');
const k=db.prepare('select k.start s,k.end e,n.value n from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n on n.id=k.shortName order by k.start').all();
const split=k.filter(x=>x.n==='bestAll')[0].e;const m=db.prepare('select start s,end e,bytes b,copyKind c from CUPTI_ACTIVITY_KIND_MEMCPY').all();
const steps=k.filter(x=>x.n==='windowPle').length/32||1,begin=k.find(x=>x.n==='start').s;
for(const [name,a,b,div] of [['reading',begin,split,1],['writing, per window',split,Infinity,k.filter(x=>x.n==='windowPle').length]]){const g={};let sum=0;
 for(const x of k)if(x.s>=a&&x.s<b){const o=g[x.n]||=[0,0];o[0]+=(x.e-x.s)/1e6;o[1]++;sum+=(x.e-x.s)/1e6}
 let c=0,cb=0;for(const x of m)if(x.s>=a&&x.s<b){c+=(x.e-x.s)/1e6;cb+=x.b}
 let end=0;for(const x of k)if(x.s>=a&&x.s<b&&x.e>end)end=x.e;console.log(`== ${name}: wall ${((end-a)/1e6/div).toFixed(2)} ms, kernels ${(sum/div).toFixed(2)} ms, copies ${(c/div).toFixed(2)} ms ${(cb/1048576/div).toFixed(1)} MiB`);
 for(const [n,o] of Object.entries(g).sort((x,y)=>y[1][0]-x[1][0]).slice(0,30))console.log(n.padEnd(16),(o[0]/div).toFixed(3).padStart(9),'ms',(o[1]/div).toFixed(0).padStart(6),'x',(o[0]/o[1]*1000).toFixed(1).padStart(8),'us')}
