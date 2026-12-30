// Writes artificial training windows as JSON lines. Called by build_demo_model.py
const P = require('../docs/pipeline.js'), seed = +process.argv[2] || 1, reps = +process.argv[3] || 60;
const out = o => process.stdout.write(JSON.stringify(o) + '\n');
const r = P.rng(seed + 999);
for (const g of ['rest', 'bicep', 'wrist', 'other']) {
  const s = new P.EmgSim(seed * 10 + g.length + g.charCodeAt(0)); s.set(g);
  for (let i = 0; i < 400; i++) s.next();
  for (let k = 0; k < reps * 2; k++) { const w = Array.from({ length: 300 }, () => s.next()); out({ kind: 'emg', y: g, x: [w.map(v => v[0]), w.map(v => v[1])] }); }
}
for (const g of ['single', 'double', 'jaw', 'rest']) for (let k = 0; k < reps * (g === 'rest' ? 3 : 1); k++) {
  const s = new P.EegSim(seed * 1e5 + k * 7 + g.charCodeAt(0)), sig = [];
  const mid = g === 'rest' ? 1.5 : s.trigger(g, 1);
  for (let i = 0; i < 1500; i++) sig.push(s.next());
  const st = Math.round(mid * 500) - 200, w = sig.slice(st, st + 400);
  out({ kind: 'eeg', y: g, x: w[0].map((_, c) => w.map(v => v[c])) });
}
