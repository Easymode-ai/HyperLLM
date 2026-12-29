'use strict';
// node install.js [--restore] : puts HyperLLM.exe into the engine slot the app starts, or puts the previous files back.
const fs=require('fs'),path=require('path'),crypto=require('crypto'),{execFileSync}=require('child_process');
const slot=path.join(process.env.LOCALAPPDATA,'Strata/components/shapes/q4_lite/engine/0.1.78-windows-x86_64-cuda-cuda135-local'),keep=path.join(__dirname,'../backup/before-rewrite');
const names=['strata.exe','BUILD.json','engine-component.json'],sha=b=>crypto.createHash('sha256').update(b).digest('hex'),at=n=>path.join(slot,n),old=n=>path.join(keep,n);
if(/^"strata\.exe"/mi.test(execFileSync('tasklist',['/FI','IMAGENAME eq strata.exe','/FO','CSV','/NH'],{encoding:'utf8'})))throw Error('The engine is running. Stop it in the app first.');
const put=(n,b)=>{const t=at(n)+'.new';fs.writeFileSync(t,b);fs.renameSync(t,at(n));if(sha(fs.readFileSync(at(n)))!==sha(b))throw Error('Not written correctly: '+n)};
const seal=()=>{const f=path.join(__dirname,'../backup/installed.json'),j=JSON.parse(fs.readFileSync(f,'utf8'));for(const n of names)j[n]=sha(fs.readFileSync(at(n)));fs.writeFileSync(f,JSON.stringify(j,null,2))};
if(process.argv.includes('--restore')){for(const n of names)put(n,fs.readFileSync(old(n)));seal();console.log('Restored');process.exit(0)}
fs.mkdirSync(keep,{recursive:true});for(const n of names)if(!fs.existsSync(old(n)))fs.copyFileSync(at(n),old(n),fs.constants.COPYFILE_EXCL);
const exe=fs.readFileSync(path.join(__dirname,'HyperLLM.exe')),build=JSON.parse(fs.readFileSync(at('BUILD.json'),'utf8')),part=JSON.parse(fs.readFileSync(at('engine-component.json'),'utf8'));
build.source='HyperLLM rewrite (own C++/CUDA engine)';build.sha256=sha(exe);const b=Buffer.from(JSON.stringify(build,null,2));
part.build_id='local:hyperllm-rewrite-'+sha(exe).slice(0,12);part.notes='HyperLLM rewrite, local unsigned build.';
for(const f of part.files||[]){const x=f.path==='strata.exe'?exe:f.path==='BUILD.json'?b:null;if(x)Object.assign(f,{bytes:x.length,sha256:sha(x)})}
put('strata.exe',exe);put('BUILD.json',b);put('engine-component.json',Buffer.from(JSON.stringify(part,null,2)));seal();console.log('Installed',sha(exe).slice(0,12),'previous files in',keep);
