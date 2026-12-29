// node tests/trace.js <traced exe> <out> <reserve MiB> <max tokens> <ids file> [count]: one request, quits when done
const {spawn}=require('child_process'),fs=require('fs');const [exe,out,res,max,ids,cnt]=process.argv.slice(2),M='c:/strata-data/models/qwen4-35b-a3b/';
let t=fs.readFileSync(ids,'utf8').trim().split(/\s+/);if(cnt)t=t.slice(0,+cnt);
const f=fs.openSync(out,'w');const p=spawn(exe,['--native',M+'trunk40-GSQ-RCO-IQ3_XXS.gguf','--ple-gguf',M+'Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf','--expert-profile',M+'expert-profile-40x256.bin','--max-context','8192','--vram-reserve-mib',res],{stdio:['pipe','pipe',f]});
let all='';p.stdout.on('data',d=>{all+=d;if(/^(DONE|ERR)/m.test(all))p.stdin.end('QUIT\n')});p.stdin.write(`GEN ${max} ${t.join(' ')}\n`);
const k=setTimeout(()=>{console.log('TIMEOUT');p.kill()},50000);p.on('exit',()=>{clearTimeout(k);console.log(all.split('\n').filter(l=>/^(T|DONE|ERR)/.test(l)).join('\n'))});
