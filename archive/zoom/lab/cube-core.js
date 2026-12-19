/* The 16 vertices are ordered by inclusion bits A, B, C and D. */
"use strict";
const Cube = (() => {
  const N = 16;
  const bits = [1, 2, 4, 8];
  const masks = Array.from({length: N}, (_, i) => i);
  const size = m => bits.reduce((x, b) => x + ((m & b) !== 0), 0);
  const arcs = masks.flatMap(m => bits.filter(b => !(m & b)).map(b => [m, m | b]));
  const score = z => {
    if (!Array.isArray(z) || z.length !== 16 || !z.every(Number.isFinite)) {
      throw new Error("Expected sixteen finite values");
    }
    return z;
  };
  const names = m => bits.map((b, i) => m & b ? "ABCD"[i] : "").join("") || "None";
  const point = m => bits.map(b => Number(!!(m & b)));
  const axis = p => {
    if (p.length !== 4 || p.some(x => !(x >= 0 && x <= 1))) throw new Error("Check probabilities");
  };
  const center = z => score(z).map(y => y - z[0]);
  const eigen = masks.map(s => masks.map(t => size(s & t) % 2 ? -0.25 : 0.25));
  function spectral(z, degree = 4, inverse = false) {
    score(z);
    if (!Number.isInteger(degree) || degree < 0 || degree > 4) throw new Error("Bad order");
    const out = Array(N).fill(0);
    for (let k = 1; k < N; k++) {
      const n = size(k);
      if (n > degree) continue;
      const u = eigen[k];
      const a = u.reduce((sum, v, j) => sum + v * z[j], 0) / (inverse ? 2 * n : 1);
      for (let j = 0; j < N; j++) out[j] += a * (u[j] - u[0]);
    }
    return out;
  }
  function recover(g, degree = 4) {
    if (g.length !== 32 || !g.every(Number.isFinite)) throw new Error("Bad edge vector");
    const rhs = Array(N).fill(0);
    arcs.forEach(([s, t], j) => {rhs[s] -= g[j]; rhs[t] += g[j];});
    return spectral(rhs, degree, true);
  }
  function field(row, mode, degree) {
    if (mode === "edge") return recover(row.edge, degree);
    if (!["actual", "direct"].includes(mode)) throw new Error("Missing field");
    return spectral(row[mode], degree);
  }
  // Multilinear extension. The selected draws are independent, with no fractional text.
  function value(z, p) {
    score(z); axis(p);
    let sum = 0;
    for (let m = 0; m < N; m++) {
      let w = 1;
      for (let j = 0; j < 4; j++) w *= m & (1 << j) ? p[j] : (1 - p[j]);
      sum += w * z[m];
    }
    return sum;
  }
  function gradient(z, p) {
    score(z); axis(p);
    return bits.map((b, i) => {
      let answer = 0;
      for (let m = 0; m < N; m++) {
        if (m & b) continue;
        let w = 1;
        for (let j = 0; j < 4; j++) {
          if (j !== i) w *= (m & (1 << j)) ? p[j] : (1 - p[j]);
        }
        answer += w * (z[m | b] - z[m]);
      }
      return answer;
    });
  }
  // Integrate p · gradient F(tp) on [0,1]. It is a cubic, so Simpson is exact.
  function integrate(z, p, n, rule) {
    score(z); axis(p);
    if (!Number.isInteger(n) || n < 1 || n > 65536) throw new Error("Check resolution");
    const derivative = t => gradient(z, p.map(x => t * x)).reduce((s, v, i) => s + v * p[i], 0);
    if (rule === "simpson") return (derivative(0) + 4 * derivative(.5) + derivative(1)) / 6;
    if (!["left", "mid"].includes(rule)) throw new Error("Check integration rule");
    const d = rule === "mid" ? .5 : 0;
    let a = 0;
    for (let j = 0; j < n; j++) a += derivative((j + d) / n);
    return a / n;
  }
  function winner(z, price, cap) {
    score(z);
    if (price.length !== N || price.some(x => !Number.isInteger(x) || x <= 0)) throw new Error("Check prices");
    let best = -1;
    for (const i of masks) {
      if (price[i] > cap || !i) continue; // at least one source, as in the reviewer test
      if (best < 0 || z[i] > z[best] + 1e-12 ||
          (Math.abs(z[i] - z[best]) <= 1e-12 && price[i] < price[best])) best = i;
    }
    return best;
  }
  function neighbors(m) {
    return bits.map((b,i) => ({letter: "ABCD"[i], add: !(m & b), next: m ^ b}));
  }
  function slice(z, p, a, b) {
    if (a === b || ![0,1,2,3].includes(a) || ![0,1,2,3].includes(b)) throw new Error("Check axes");
    const f = (x,y) => {
      const u = p.slice(); u[a]=x; u[b]=y; return value(z,u);
    };
    const k=f(0,0), dx=f(1,0)-k, dy=f(0,1)-k, d=f(1,1)-k-dx-dy;
    return {
      value: (x,y) => k + dx*x + dy*y + d*x*y,
      slope: (x,y) => [dx+d*y,dy+d*x],
      cross: d
    };
  }
  function summarize(data) {
    let calls=0, better=0, tied=0, worse=0, honest=0, sole=0;
    const mean=[0,0,0,0,0], n=[0,0,0,0,0];
    for (const w of data) {
      let mono=true;
      for (const [s,t] of arcs) {
        const d=w.actual[t]-w.actual[s];
        if (d<0) {worse++;mono=false;}
        else if (d>0) better++;
        else tied++;
      }
      if (mono) honest++;
      if (w.actual[15]>Math.max(...w.actual.slice(0,15))) sole++;
      for (const m of masks) {mean[size(m)]+=w.actual[m]; n[size(m)]++; calls++;}
    }
    return {better,tied,worse,calls,monotone:honest,sole,mean:mean.map((x,i)=>x/n[i])};
  }
  return {bits,masks,arcs,size,names,point,center,neighbors,recover,field,gradient,value,
          spectral,integrate,winner,slice,summarize};
})();
if (typeof module !== "undefined" && module.exports) module.exports = Cube;
