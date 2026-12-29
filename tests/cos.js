// node tests/cos.js <dirA> <dirB> : agreement of two dumps (HYPER_DUMP) per layer over all positions
const fs=require('fs'),[a,b]=process.argv.slice(2),F=f=>{const x=fs.readFileSync(f);return new Float32Array(x.buffer.slice(x.byteOffset,x.byteOffset+x.length))};
for(const l of [2,3,4,5,6,7,11,15,19,25,30,35,38]){if(!fs.existsSync(`${a}/R${l}.bin`)||!fs.existsSync(`${b}/R${l}.bin`))continue;const A=F(`${a}/R${l}.bin`),B=F(`${b}/R${l}.bin`),n=Math.min(A.length,B.length)/8192,c=[];
 for(let p=0;p<n;p++){let x=0,y=0,z=0;for(let i=p*8192;i<p*8192+8192;i++){x+=A[i]*B[i];y+=A[i]*A[i];z+=B[i]*B[i]}c.push(x/Math.sqrt(y*z))}
 const s=[...c].sort((x,y)=>x-y);console.log('layer',l,'positions',n,'worst',s[0].toFixed(4),'at',c.indexOf(s[0]),'median',s[n>>1].toFixed(5))}
