// Compare the browser's model, endpoint field and exact direct dynamic program.
"use strict";
const fs=require("node:fs"), assert=require("node:assert/strict");
const engine=require("./quotation-core.js");
const args=JSON.parse(fs.readFileSync(0,"utf8"));
const net=engine.unpack(args.model);
const output=[], testFees=[8,4,2,1,0,-1,-2,-4,-8,net.cut];
let count=0, checkCount=0, fixed=0;
function audit(q, fees){
  const keep=q.retained.map(()=>false);
  for(const p of [...new Set(fees)].sort((a,b)=>b-a)){
    const fast=engine.select(q,p), direct=engine.reference(q.w,p);
    assert.deepEqual(fast.pairs,direct.pairs);
    for(let i=0;i<keep.length;i++){
      keep[i]=!!fast.active[i]||keep[i];
      if(fees.full) assert.equal(fast.held[i],keep[i]&&!fast.active[i]);
    }
    checkCount++;
  }
}
function every(q){
  // At each attainable threshold t, test both equality and the next lower
  // binary64 price. A fresh exact calculation checks the strict comparison.
  const dv=new DataView(new ArrayBuffer(8));
  const below=t=>{
    if(t===0) return -Number.MIN_VALUE;
    dv.setFloat64(0,t);
    dv.setBigUint64(0,dv.getBigUint64(0)+(t>0?-1n:1n));
    return dv.getFloat64(0);
  };
  const fees=[...testFees,...q.rate,...q.rate.map(below)];
  fees.full=true;
  return audit(q,fees);
}
for(const [title,source,steps,full] of args.cases){
  const input=engine.pack(title,source,net.vocab);
  const fields=engine.write(net,input,steps);
  const quotes=[];
  for(const q of fields){
    if(full) every(q);
    else audit(q,testFees);
    quotes.push(engine.calibrated(q,net.cut));
    count++;
  }
  output.push({
    ids:input.ids, flags:input.flags, offsets:input.tokens.map(t=>[t.start,t.end]),
    weights:fields.map(q=>q.w),raw:fields.map(q=>engine.select(q,0).pairs),quotes
  });
}
for(const problem of args.extra){
  const q=engine.compile(problem);
  every(q);fixed++;
}
for(const [title,source] of [["","a"],["a"," "],["[SEP]","a"],["a","word ".repeat(509)],["a ".repeat(41),"word"]])
  assert.throws(()=>engine.pack(title,source,net.vocab));
process.stdout.write(JSON.stringify({output,count,checkCount,fixed}));
