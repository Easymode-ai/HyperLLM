// node tests/show.js a.json [b.json]: the replies as text, and how far two runs agree
const fs=require('fs'),path=require('path'),cfg=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../../../engine/running.json')));
const tok=require('../../monitor/tokenizer')(cfg.tokenizer),L=process.argv.slice(2).map(f=>JSON.parse(fs.readFileSync(f)));
for(const r of L[0]){const t=r.tokens||[];console.log('##',r.case,r.err||'');console.log(Buffer.concat(t.map(i=>tok.decode[i]||Buffer.from(''))).toString().slice(0,500));
 for(const o of L.slice(1)){const q=o.find(x=>x.case===r.case);if(q){let n=0;while(n<t.length&&t[n]===q.tokens[n])n++;console.log('-- same first',n,'of',t.length,'| other:',Buffer.concat(q.tokens.map(i=>tok.decode[i]||Buffer.from(''))).toString().slice(0,300))}}}
