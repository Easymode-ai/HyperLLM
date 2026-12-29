// node tests/pace.js <output of run.js with PP=1> : ms per prompt token at each position
const L=require('fs').readFileSync(process.argv[2],'utf8').split('\n').filter(l=>l.includes(' PP ')).map(l=>l.split(' ')).map(x=>[+x[3],+x[0]]);let o='';
for(let i=1;i<L.length;i++)o+=(L[i][0]/1000|0)+'k:'+((L[i][1]-L[i-1][1])/(L[i][0]-L[i-1][0])).toFixed(2)+' ';console.log(o);
