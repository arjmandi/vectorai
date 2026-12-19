/* Independent numerical tests from reports.cube_check. Run with Node. */
"use strict";
const fs = require("node:fs");
const assert = require("node:assert/strict");
const Cube = require("./cube-core.js");
const {rows,tests,tally} = JSON.parse(fs.readFileSync(0,"utf8"));
let count=0,max=0;
function match(a,b){
  if(typeof a==="number"){
    const d=Math.abs(a-b);
    assert.ok(Number.isFinite(a) && d<2e-10,"Difference "+a+" vs "+b);
    count++;max=Math.max(max,d);
    return;
  }
  if(Array.isArray(a)){
    assert.equal(a.length,b.length);
    a.forEach((v,i)=>match(v,b[i]));return;
  }
  assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort());
  Object.keys(a).forEach(k=>match(a[k],b[k]));
}
match(Cube.summarize(rows),tally);
for(const t of tests){
  const row=rows[t.q];
  const z=Cube.field(row,t.mode,t.order);
  match(z,t.z);
  match(Cube.value(z,t.p),t.value);
  const grad=Cube.gradient(z,t.p);
  match(grad,t.grad);
  for(const [rule,val] of Object.entries(t.steps)) match(Cube.integrate(z,t.p,t.n,rule),val);
  for(const [cap,best] of t.budget) assert.equal(Cube.winner(z,row.price,cap),best);
  const v=Cube.slice(z,t.p,t.a,t.b);
  match(v.value(t.p[t.a],t.p[t.b]),t.value);
  match(v.slope(t.p[t.a],t.p[t.b]),[grad[t.a],grad[t.b]]);
  for(const m of Cube.masks) match(Cube.value(z,Cube.point(m)),z[m]);
}
const ones=Array(16).fill(1);
assert.equal(Cube.winner(ones,ones,0),-1);
assert.equal(Cube.winner(ones,ones,2),1);
assert.equal(Cube.winner([1,1,1+1e-14,...ones.slice(3)],[1,2,...ones.slice(2)],2),2);
assert.throws(()=>Cube.gradient(ones,[0,0,-.1,0]));
assert.throws(()=>Cube.recover(ones));
assert.throws(()=>Cube.spectral(ones,5));
assert.throws(()=>Cube.slice(ones,[0,0,1,1],2,2));
assert.throws(()=>Cube.integrate(ones,[0,1,0,0],65537,"left"));
console.log(JSON.stringify({questions:rows.length,cases:tests.length,comparisons:count,max_error:max}));
