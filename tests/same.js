// node tests/same.js a.json b.json : where two runs of tests/run.js first differ
const f=require('fs'),[a,b]=process.argv.slice(2).map(x=>JSON.parse(f.readFileSync(x)));
a.forEach((x,i)=>{let k=0;const y=b[i];if(!y||!x.tokens||!y.tokens)return console.log(x.case,'missing');while(k<x.tokens.length&&x.tokens[k]===y.tokens[k])k++;console.log(x.case,k===x.tokens.length&&k===y.tokens.length?'identical':'DIFFERENT from '+k,x.tokens.length)});
