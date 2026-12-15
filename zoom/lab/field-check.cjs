"use strict";
const fs=require("node:fs");
require("./field-core.js");
const api=globalThis.VectorField;
const {data,problems,times,nodes}=JSON.parse(fs.readFileSync(0,"utf8"));
const solve=api.solver(data.law), ans=[];
for (const {p,j,bits} of problems) {
  const x=api.adjust(p,j,bits);
  const fields=[solve(x),api.predict(data.weights,x)];
  ans.push({p:x,fields:fields.map(f=>({
    g:times.map(t=>f.g.map(c=>f.read(c,t))),
    z:times.map(t=>f.z.map(c=>f.read(c,t))),
    final:api.endpoints(f),
    grid:nodes.map(n=>[false,true].map(m=>api.integrate(f,n,m))),
    paths:nodes.map(n=>[false,true].map(m=>api.path(f,j,n,m)[n]))
  }))});
}
function rankExample(c) {
  const single=solve(c.p), pred=api.predict(data.weights,c.p);
  return [api.endpoints(single),api.endpoints(pred),api.integrate(pred,1)].map(
    values=>api.ranking(values,c.fee).slice(0,8).map(x=>x+1));
}
process.stdout.write(JSON.stringify({answers:ans,ranking:data.cases.map(rankExample)}));
