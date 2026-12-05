import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
const RW = [0.017137, 0.23668, 0.39925, 0.049869, 0.58259, -0.030553, 0.17328, 0.19549, 0.30944, -0.13526, -0.48582, 0.0035343, 0.23717, 0.14137, 0.23297, -0.015161, 0.098484, 0.019747, 0.0025073, 0.022562, 0.067599, 0.074401, -0.062744, 0.05469, -0.017461, -0.5543, 0.28931, -0.089753, 0.075167, 0.23672, 0.19963, -0.095769, -0.025579, -0.14477];
const RB = 8.0095;
const RXM = [11.447, 4.7275, 4.7502, 4.768, -3.3257, 0.16354, 0.015986, 0.015292, 0.012259, 0.00013914, 0.22419, 0.095484, 0.52529, 0.12081, -0.45892, 0.7804, 0.92398, -3.0762, 2.5577, -3.4859e-17, 6.0453e-17, 0.0069064, 3.6517, 0.25634, 0.45224, 0.015874, 8.1891, 0.12654, 0.45568, 0.85226, 0.077262, -0.0011667, -0.0024471, 0.056563];
const RXS = [0.071477, 1.571, 1.5602, 1.5495, 1.6343, 0.61419, 0.10018, 0.15101, 0.097459, 0.10288, 0.20559, 0.29388, 0.46889, 0.72728, 0.55871, 0.67317, 0.1893, 0.52127, 0.55738, 1.0, 1.0, 0.12471, 1.4809, 0.43661, 0.36987, 0.14861, 1.7711, 0.16841, 0.19391, 0.2877, 0.18532, 0.079249, 0.039928, 0.20597];
const CALW = [0.67616, 1.6366, 0.66552, 0.56088, 0.50047, -0.33832, -0.48829, -0.00052759, -0.22212, 0.68453, 0.39972, 1.4968];
const GMU = [-0.16677, -0.057356, 0.019989, 0.2017];
const GSD = 0.03;
const Q0W = [0.10809, 0.82557, 0.19428];
const Q0S = -0.91629;
const FBAR = 0.052467;
const RP75 = 0.19794;
const LPR = [Math.log(2 / 17), Math.log(6 / 17), Math.log(3 / 17), Math.log(6 / 17)];
const W10 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => 1 / Math.log2(i + 2));
type G = { id: string; visits: number; favorites?: number; avg_session_min?: number; days_since_release?: number; daily_visits: number[] };
type Stats = { fbar: number; residP75: number; favMean: number; favSd: number; sessMean: number; sessSd: number };
const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const mean = (a: number[]) => { let s = 0; for (const v of a) s += v; return a.length ? s / a.length : 0; };
const median = (a: number[]) => { const s = [...a].sort((x, y) => x - y); const n = s.length; if (!n) return 0; return n % 2 ? s[Math.floor(n / 2)] : 0.5 * (s[n / 2 - 1] + s[n / 2]); };
const tmean = (a: number[], trim: number) => { const s = [...a].sort((x, y) => x - y); const n = s.length; if (!n) return 0; const k = Math.trunc(n * trim); const c = n - 2 * k > 0 ? s.slice(k, n - k) : s; return mean(c); };
const olsFit = (xs: number[], ys: number[]) => { const n = xs.length; const mx = mean(xs); const my = mean(ys); let den = 0, num = 0; for (let i = 0; i < n; i++) { den += (xs[i] - mx) ** 2; num += (xs[i] - mx) * (ys[i] - my); } const sl = den === 0 ? 0 : num / den; return { sl, inter: my - sl * mx }; };
const olsSlope = (xs: number[], ys: number[]) => xs.length < 2 ? 0 : olsFit(xs, ys).sl;
const olsResid = (xs: number[], ys: number[]) => { const n = xs.length; if (n < 3) return null; const { sl, inter } = olsFit(xs, ys); let ss = 0; for (let i = 0; i < n; i++) { const r = ys[i] - (inter + sl * xs[i]); ss += r * r; } return Math.sqrt(ss / n); };
const sig = (z: number) => 1 / (1 + Math.exp(-clamp(z, -30, 30)));
const feats = (g: G, st: Stats, dd: number): number[] => {
  const d = g.daily_visits.map(Number);
  const L = d.length;
  const dsr = g.days_since_release ?? 1;
  const n = Math.min(L, Math.max(1, dsr));
  const a = d.slice(L - n);
  const v = g.visits;
  const f = g.favorites ?? 0;
  const sess = g.avg_session_min ?? 0;
  const gap = Math.max(100000 - v, 1);
  const logGap = Math.log(gap);
  const m3 = mean(a.slice(-3));
  const m7 = mean(a.slice(-7));
  const fL1 = Math.log1p(a[a.length - 1]);
  const fL3 = Math.log1p(m3);
  const fL7 = Math.log1p(m7);
  const reqMult = Math.log(Math.max(m3, 1) / (gap / 30));
  let halfRatio = 0;
  if (n >= 2) { const h = Math.floor(n / 2); halfRatio = clamp(Math.log((mean(a.slice(h)) + 10) / (mean(a.slice(0, h)) + 10)), -2.5, 2.5); }
  const la = a.map((x) => Math.log1p(x));
  const t = a.map((_, i) => i);
  const slopeAll = olsSlope(t, la);
  const m7n = Math.min(n, 7);
  const slope7 = olsSlope(t.slice(0, m7n), la.slice(-m7n));
  let slopeDes = slopeAll;
  if (n >= 5) { const { sl, inter } = olsFit(t, la); let drop = 0, br = -1; for (let i = 0; i < n; i++) { const r = Math.abs(la[i] - (inter + sl * t[i])); if (r > br) { br = r; drop = i; } } slopeDes = olsSlope(t.filter((_, i) => i !== drop), la.filter((_, i) => i !== drop)); }
  const accel = clamp(slope7 - slopeAll, -0.5, 0.5);
  let resid = olsResid(t, la);
  if (resid === null) resid = st.residP75;
  const shortHist = n < 4 ? 1 : 0;
  const mxA = Math.max(...a);
  const meanA = mean(a);
  const spikeRatio = mxA / Math.max(meanA, 1);
  const srt = [...a].sort((x, y) => x - y);
  const secondMax = n >= 2 ? srt[n - 2] : 0;
  const spikeDom = mxA / (secondMax + 10);
  const postPeak = Math.log((mean(a.slice(-2)) + 10) / (mxA + 10));
  let peakIdx = 0; for (let i = 1; i < n; i++) if (a[i] > a[peakIdx]) peakIdx = i;
  const dsp = (n - 1 - peakIdx) / 7;
  const medMean7 = median(a.slice(-7)) / Math.max(m7, 1);
  const favShrunk = (f + 200 * st.fbar) / (v + 200);
  const logFav = Math.log(Math.max(favShrunk, 1e-9));
  const logSess = Math.log1p(sess);
  const zFav = st.favSd > 0 ? (favShrunk - st.favMean) / st.favSd : 0;
  const zSess = st.sessSd > 0 ? (logSess - st.sessMean) / st.sessSd : 0;
  const normSlope = clamp(slope7, -0.3, 0.6) * (0.5 * zFav + 0.5 * zSess);
  const logDsr = Math.log1p(dsr);
  const isNew = dsr < 14 ? 1 : 0;
  let sumD = 0; for (const x of d) sumD += x;
  const pre14 = Math.max(0, v - sumD) / Math.max(v, 1);
  const relSlope = slope7 - dd;
  const trend = Math.exp(clamp(slope7, -0.05, 0.05));
  let proj = Math.abs(trend - 1) < 1e-9 ? m3 * 30 : m3 * (trend ** 30 - 1) / (trend - 1);
  proj = clamp(proj, 0, 1e7);
  const logV30 = Math.log1p(proj);
  let sumA = 0; for (const x of a) sumA += x;
  const firstShare = sumA > 0 ? a[0] / sumA : 0;
  let ramp = 0;
  if (n >= 2) { let c = 0; for (let i = 1; i < n; i++) if (a[i] > a[i - 1]) c++; ramp = c / (n - 1); }
  const excess = firstShare - 1 / n;
  const launchFade = dsr < 14 && n >= 2 ? Math.max(0, Math.log((a[0] + 10) / (mean(a.slice(-2)) + 10))) : 0;
  return [logGap, fL1, fL3, fL7, reqMult, halfRatio, slopeAll, slope7, slopeDes, accel, resid, shortHist, Math.log(Math.max(spikeRatio, 1e-9)), Math.log(Math.max(spikeDom, 1e-9)), postPeak, dsp, medMean7, logFav, logSess, zFav, zSess, normSlope, logDsr, isNew, pre14, relSlope, logV30, firstShare, ramp, n / 14, isNew * firstShare, isNew * slope7, excess, launchFade];
};
const drift = (games: G[]) => {
  const est = games.filter((g) => g.visits >= 25000 && (g.days_since_release ?? 0) >= 14 && g.daily_visits.length >= 14);
  if (!est.length) return { dwow: 0, dpair: 0 };
  const rs = est.map((g) => { let s0 = 0, s1 = 0; for (let i = 0; i < 7; i++) { s0 += g.daily_visits[i]; s1 += g.daily_visits[i + 7]; } return Math.log((s1 + 1) / (s0 + 1)); });
  const deltas: number[] = [];
  for (let t = 0; t < 7; t++) { const vals = est.map((g) => Math.log((g.daily_visits[t + 7] + 1) / (g.daily_visits[t] + 1))); deltas.push(median(vals)); }
  return { dwow: tmean(rs, 0.2), dpair: median(deltas) };
};
const snapStats = (elig: G[]): Stats => {
  const favs = elig.map((g) => ((g.favorites ?? 0) + 200 * FBAR) / (Math.max(g.visits, 1) + 200));
  const sess = elig.map((g) => Math.log1p(g.avg_session_min ?? 0));
  const ms = (xs: number[]) => { const m = mean(xs); let v = 0; for (const x of xs) v += (x - m) ** 2; const sd = xs.length ? Math.sqrt(v / xs.length) : 0; return [m, sd > 1e-9 ? sd : 1]; };
  const [fm, fs] = ms(favs);
  const [sm, ss] = ms(sess);
  return { fbar: FBAR, residP75: RP75, favMean: fm, favSd: fs, sessMean: sm, sessSd: ss };
};
const ridgePred = (X: number[][]) => X.map((row) => { let s = RB; for (let j = 0; j < 34; j++) { const z = clamp((row[j] - RXM[j]) / RXS[j], -5, 5); s += z * RW[j]; } return s; });
const calRow = (yhat: number, gap: number, dd: number, x: number[]) => [yhat - Math.log(gap), dd, clamp(x[12], 0, 2), x[7], x[32], x[33], x[28], x[23], x[17], x[18], x[14]];
const calP = (rows: number[][]) => rows.map((r) => { let z = CALW[0]; for (let j = 0; j < 11; j++) z += CALW[j + 1] * r[j]; return sig(z); });
const gaussProbs = (ds: number) => { const ll = [0, 1, 2, 3].map((c) => -0.5 * ((ds - GMU[c]) / GSD) ** 2 + LPR[c]); const mx = Math.max(...ll); const e = ll.map((v) => Math.exp(v - mx)); const s = e[0] + e[1] + e[2] + e[3]; return e.map((v) => v / s); };
const evPolicy = (pTop: number[], kp: number[], q0: number): [number[], number] => {
  const p = [...pTop];
  const kMax = p.length;
  const w = W10.slice(0, kMax);
  const W = [0];
  for (const x of w) W.push(W[W.length - 1] + x);
  const ranges: Record<number, [number, number]> = { 1: [2, 4], 2: [4, 8], 3: [11, 18] };
  const pn = kp[0];
  const denom = Math.max(1 - pn, 1e-9);
  const post: Record<number, number> = { 1: kp[1] / denom, 2: kp[2] / denom, 3: kp[3] / denom };
  const bars = [0.2, 0.4, 0.6];
  const gainDist = new Map<number, [number, number][]>();
  for (let k = 1; k <= kMax; k++) {
    const dist = new Map<number, number>();
    for (let mask = 0; mask < 1 << k; mask++) {
      let gsum = 0, pr = 1;
      for (let i = 0; i < k; i++) { if (mask & (1 << i)) { gsum += w[i]; pr *= p[i]; } else { pr *= (1 - p[i]); } }
      dist.set(gsum, (dist.get(gsum) ?? 0) + pr);
    }
    gainDist.set(k, [...dist.entries()].sort((a, b) => a[0] - b[0]));
  }
  const evs = new Array(11).fill(0);
  evs[0] = 5 * q0;
  for (let k = 1; k <= kMax; k++) {
    let tot = 0;
    for (const b of bars) {
      let pb = 0;
      for (const c of [1, 2, 3]) {
        const [lo, hi] = ranges[c];
        for (let t = lo; t <= hi; t++) {
          const den = W[Math.max(k, Math.min(t, 10))];
          const need = b * den;
          let ps = 0;
          const gd = gainDist.get(k) ?? [];
          for (const [gsum, pr] of gd) if (gsum >= need - 1e-12) ps += pr;
          pb += post[c] * (1 / (hi - lo + 1)) * ps;
        }
      }
      tot += pb;
    }
    evs[k] = 2 * (1 - q0) * tot;
  }
  for (let k = kMax + 1; k <= 10; k++) evs[k] = kMax > 0 ? evs[kMax] : 0;
  let best = 0;
  for (let k = 1; k <= 10; k++) if (evs[k] > evs[best] + 1e-12) best = k;
  return [evs, best];
};
const predict = (snap: { games: G[] }): string[] => {
  const games = snap.games;
  const L0 = games.length ? games[0].daily_visits.length : 0;
  if (games.length < 20 || L0 < 14) {
    const elig = games.filter((g) => g.visits < 25000);
    if (!elig.length) return [];
    let best = elig[0], bk = -Infinity;
    for (const g of elig) { const kin = g.visits + 30 * mean(g.daily_visits.slice(-3)); if (kin > bk) { bk = kin; best = g; } }
    return [best.id];
  }
  const dr = drift(games);
  const dd = dr.dwow / 7;
  const elig = games.filter((g) => g.visits < 25000);
  const st = snapStats(elig);
  const X = elig.map((g) => feats(g, st, dd));
  const yhat = ridgePred(X);
  const gaps = elig.map((g) => Math.max(100000 - g.visits, 1));
  const rows = X.map((x, i) => calRow(yhat[i], gaps[i], dd, x));
  const p = calP(rows);
  const order = elig.map((_, i) => i).sort((i, j) => p[j] - p[i] || (elig[i].id < elig[j].id ? -1 : elig[i].id > elig[j].id ? 1 : 0));
  const pSorted = order.map((i) => ({ id: elig[i].id, p: p[i] }));
  const ds = 0.5 * (dr.dwow + dr.dpair);
  const probs = gaussProbs(ds);
  const pn = clamp(probs[0], 0.01, 0.99);
  const top10 = pSorted.slice(0, 10).map((x) => x.p);
  let logprod = 0; for (const x of top10) logprod += Math.log(Math.max(1 - x, 1e-9));
  const logitNone = Math.log(pn / (1 - pn));
  const z = Q0W[0] + Q0S + Q0W[1] * logitNone + Q0W[2] * logprod;
  const q0 = sig(z);
  const [, kStar] = evPolicy(top10, probs, q0);
  return kStar > 0 ? pSorted.slice(0, kStar).map((x) => x.id) : [];
};
const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
if (!files.length) throw new Error("no .in file");
const snap = JSON.parse(readFileSync(`${inDir}/${files[0]}`, "utf8"));
const picks = predict(snap);
mkdirSync(outDir, { recursive: true });
writeFileSync(`${outDir}/${files[0].replace(/\.in$/, ".out")}`, JSON.stringify(picks));
