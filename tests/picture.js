'use strict';
// node tests/picture.js <exe|old> <dir with *.bin from the encoder> : questions about pictures. Needs quad.bin (red green / blue yellow) and bill.bin.
const fs=require('fs'),path=require('path'),{spawn}=require('child_process'),{createInterface}=require('readline');
const cfg=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../../../engine/running.json'),'utf8')),tok=require('../../monitor/tokenizer')(cfg.tokenizer),{render}=require('../../monitor/chat');
const [which,dir]=process.argv.slice(2),old=which==='old',exe=old?path.resolve(__dirname,'../../backup/strata.exe'):path.resolve(which);
if(!old)cfg.env={...cfg.env,STRATA_DMTP:'0'};const at=cfg.args.indexOf('--conversation-cache-mib'),base={...cfg,args:cfg.args.slice(0,at<0?undefined:at).filter(x=>x!=='--conversation-spill-persist')},l=require('../../monitor/launch')(base);
const p=spawn(exe,l.args,{env:{...l.env,STRATA_RESIDENT_HEADROOM_GIB:'4'},stdio:['pipe','pipe','pipe'],windowsHide:true});let log='',on,r=null;p.stderr.on('data',d=>log+=d);
createInterface({input:p.stdout}).on('line',s=>{const x=s.split(' ');if(x[0]==='READY')on();if(!r)return;if(x[0]==='RESUME')r.reused=+x[1];if(x[0]==='T')r.toks.push(+x[1]);if(x[0]==='ERR'){r.err=s;on()}if(x[0]==='DONE'){r.ms=+x[3];if(old)r.reused=+x[8];on()}});
const wait=()=>new Promise(k=>on=k),size=f=>fs.readFileSync(path.join(dir,f)).readInt32LE(4),text=t=>Buffer.concat(t.filter(i=>i<248044).map(i=>tok.decode[i])).toString();
let head='';const ask=async(messages,files,n=60,effort='off')=>{
 let name='';if(files.length){name=path.join(dir,'all.tmp');fs.writeFileSync(name,Buffer.concat(files.map(f=>fs.readFileSync(path.join(dir,f)))))}
 const ids=render(tok,{messages,reasoning_effort:effort},files.map(size)).trim();r={toks:[]};const w=wait();p.stdin.write((name?'GENI '+n+' '+name:'GEN '+n)+' '+ids+'\n');await w;const o=r;r=null;o.text=o.err||text(o.toks);
 console.log(`${files.join('+')||'-'} | ${messages.at(-1).content.at?.(-1)?.text||messages.at(-1).content} | reused ${o.reused} of ${ids.split(' ').length} | ${o.ms} ms\n   ${JSON.stringify(o.text)}`);return o};
const pic={type:'image_url'},t=x=>({type:'text',text:x}),u=(...c)=>({role:'user',content:c});
setTimeout(()=>{console.log('TIMEOUT',log.slice(-600));p.kill();process.exit(1)},80000).unref();
(async()=>{
 await wait();const q1=u(pic,t('Name the colour of each corner: top left, top right, bottom left, bottom right.'));
 const a=await ask([q1],['quad.bin']);await ask([q1,{role:'assistant',content:a.text},u(t('Which colour is below the green one? One word.'))],['quad.bin']);
 const b=u(pic,t('Copy all text in this picture exactly, line by line.'));await ask([b],['bill.bin'],80);
 await ask([u(pic,t('Name the colour of each corner: top left, top right, bottom left, bottom right.'))],['bill.bin'],60);
 await ask([u(pic,pic,t('Which of the two pictures has a round shape, the first or the second, what colour is it and where in the picture?'))],['quad.bin','bill.bin'],80);
 await ask([u(t('What is 17 * 23? Only the number.'))],[],20);
 if(!old){await ask([q1],['quad.bin']);const ids=render(tok,{messages:[q1],reasoning_effort:'off'},[7]).trim();r={toks:[]};let w=wait();p.stdin.write('GENI 5 '+path.join(dir,'quad.bin')+' '+ids+'\n');await w;console.log('wrong count:',r.err);r={toks:[]};w=wait();p.stdin.write('GEN 5 '+ids+'\n');await w;console.log('no file:',r.err||'answered');r=null}
 p.stdin.end('QUIT\n');fs.rmSync(path.join(dir,'all.tmp'),{force:true});
})();
