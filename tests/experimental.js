// Verify the monitor setting and its bridge arguments without changing the user's model.
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'../../..');
const options=require(path.join(root,'app/options.js')),launch=require('../../monitor/launch');
const flag='--experimental';
const model=options.load(path.join(root,'engine/models/strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json'));
const fixture={...model,args:['--max-context','262144'],args_written:[],user_args:[]};
assert.equal(options.read(fixture).experimental,false);
assert.throws(()=>options.write(fixture,{experimental:'false'}));
for(const initial of [fixture,model]){
 let c=initial;
 for(const enabled of [false,true,true,false]){
  c=options.write(c,{experimental:enabled});
  assert.equal(options.read(c).experimental,enabled);
  for(const args of [c.args,c.args_written,c.user_args,launch(c).args].filter(Array.isArray)){
   assert.equal(args.filter(x=>x===flag).length,Number(enabled));
  }
  assert.deepEqual(c.args.filter(x=>x!==flag),initial.args.filter(x=>x!==flag));
 }
}
const ui=fs.readFileSync(path.join(root,'app/options-view.js'),'utf8');
assert.match(ui,/k:'experimental'.*--experimental.*b:OO/);
assert.match(ui,/TESTED=\{[^}]*experimental:false/);
console.log('Experimental defaults, validation, settings round trip and bridge arguments passed.');
