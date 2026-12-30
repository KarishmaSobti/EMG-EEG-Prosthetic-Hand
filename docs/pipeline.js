/* JavaScript port of emg/emg_core.py and eeg/features_eeg.py, plus a generator
   of artificial signals. tests/test_demo.py checks the port against the Python. */
(function (root) {
  'use strict';
  const mean = a => { let s = 0; for (const v of a) s += v; return s / a.length; };
  const rms = a => { let s = 0; for (const v of a) s += v * v; return Math.sqrt(s / a.length); };
  const mav = a => { let s = 0; for (const v of a) s += Math.abs(v); return s / a.length; };
  const variance = a => { const m = mean(a); let s = 0; for (const v of a) s += (v - m) ** 2; return s / a.length; };
  const diff = a => { const d = new Float64Array(a.length - 1); for (let i = 0; i < d.length; i++) d[i] = a[i + 1] - a[i]; return d; };
  const signChanges = a => { let n = 0; for (let i = 1; i < a.length; i++) if (Math.sign(a[i]) !== Math.sign(a[i - 1])) n++; return n; };
  const wavelen = a => { let s = 0; for (let i = 1; i < a.length; i++) s += Math.abs(a[i] - a[i - 1]); return s; };

  // Direct form II transposed, same as scipy.signal.lfilter
  function lfilter(f, x, z0) {
    const { b, a } = f, n = b.length, z = z0 ? Float64Array.from(z0) : new Float64Array(n - 1), y = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) {
      const o = b[0] * x[i] + z[0];
      for (let k = 1; k < n - 1; k++) z[k - 1] = b[k] * x[i] + z[k] - a[k] * o;
      z[n - 2] = b[n - 1] * x[i] - a[n - 1] * o;
      y[i] = o;
    }
    return y;
  }
  // Zero-phase filtering with odd padding, same as scipy.signal.filtfilt
  function filtfilt(f, x) {
    const p = 3 * f.b.length, n = x.length, e = new Float64Array(n + 2 * p);
    for (let i = 0; i < p; i++) { e[i] = 2 * x[0] - x[p - i]; e[n + p + i] = 2 * x[n - 1] - x[n - 2 - i]; }
    e.set(x, p);
    let y = lfilter(f, e, f.zi.map(v => v * e[0])).reverse();
    y = lfilter(f, y, f.zi.map(v => v * y[0])).reverse();
    return y.slice(p, p + n);
  }
  function countPeaks(x, height, distance) {       // scipy.signal.find_peaks
    const p = [];
    for (let i = 1; i < x.length - 1; i++) if (x[i - 1] < x[i] && x[i + 1] < x[i] && x[i] >= height) p.push(i);
    const keep = p.map(() => true), order = p.map((_, i) => i).sort((i, j) => x[p[i]] - x[p[j]] || i - j);
    for (let o = order.length - 1; o >= 0; o--) {
      const j = order[o];
      if (!keep[j]) continue;
      for (let k = j - 1; k >= 0 && p[j] - p[k] < distance; k--) keep[k] = false;
      for (let k = j + 1; k < p.length && p[k] - p[j] < distance; k++) keep[k] = false;
    }
    return keep.filter(Boolean).length;
  }

  const EMG = { fs: 1000, win: 300, step: 50, confirm: 6, mid: 32768 };
  const EEG = { fs: 500, win: 400, step: 50, history: 5, threshold: 0.6 };

  function emgFeatures(F, r1, r2) {
    const ch = r => { const x = lfilter(F.emgNotch, lfilter(F.emgBand, r.map(v => v - EMG.mid))); return [mav(x), rms(x), signChanges(x), signChanges(diff(x)), variance(x), wavelen(x)]; };
    const a = ch(r1), b = ch(r2);
    return [...a, ...b, a[1] / (b[1] + 1e-6), a[0] / (b[0] + 1e-6), a[2] - b[2], a[5] - b[5]];
  }
  function eegFeatures(F, chans) {
    const whole = [], halves = [];
    for (const raw of chans) {
      const m = mean(raw), x = filtfilt(F.eegNotch, filtfilt(F.eegBand, raw.map(v => v - m)));
      const lf = rms(filtfilt(F.low, x)), hf = rms(filtfilt(F.high, x));
      const ab = x.map(Math.abs), top = ab.reduce((p, v) => Math.max(p, v), 0);
      whole.push(mav(x), rms(x), variance(x), wavelen(x), signChanges(x), signChanges(diff(x)), lf > 1e-9 ? hf / lf : 0, top > 0 ? countPeaks(ab, 0.5 * top, 50) : 0);
      const h = x.length >> 1, p = x.slice(0, h), q = x.slice(h);
      halves.push(mav(p), rms(p), mav(q), rms(q));
    }
    return whole.concat(halves);
  }
  function lda(model, feats) {                     // scaler + LDA -> probabilities
    const z = feats.map((v, i) => (v - model.mean[i]) / model.scale[i]);
    const s = model.coef.map((c, k) => c.reduce((t, w, i) => t + w * z[i], model.intercept[k]));
    const top = Math.max(...s), e = s.map(v => Math.exp(v - top)), sum = e.reduce((p, v) => p + v, 0);
    return e.map(v => v / sum);
  }

  // ---- Artificial signals. Shapes and sizes imitate the real recordings.
  function rng(seed) { let t = seed >>> 0; return () => { t = (t + 0x6D2B79F5) | 0; let r = Math.imul(t ^ (t >>> 15), 1 | t); r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r; return ((r ^ (r >>> 14)) >>> 0) / 4294967296; }; }
  const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185307 * r());

  class EmgSim {
    constructor(seed) { this.r = rng(seed); this.g = 'rest'; this.a = [120, 300]; this.t = [120, 300]; this.n = 0; this.hold = 0; }
    set(g) { if (g !== this.g) { this.g = g; this.hold = 0; } }
    retarget() {
      const u = (lo, hi) => lo + this.r() * (hi - lo);
      this.t = { rest: [u(90, 220), u(150, 700)], bicep: [u(4500, 8500), u(600, 1800)], wrist: [u(120, 350), u(7500, 13000)], other: [u(200, 1100), u(900, 4200)] }[this.g];
      this.hold = u(120, 420);
    }
    next() {
      if (this.hold-- <= 0) this.retarget();
      const hum = 40 * Math.sin(2 * Math.PI * 50 * this.n++ / EMG.fs);
      return this.t.map((t, i) => { this.a[i] += (t - this.a[i]) * 0.018; return EMG.mid + this.a[i] * gauss(this.r) + hum; });
    }
  }
  class EegSim {
    constructor(seed) { this.r = rng(seed); this.n = 0; this.ev = []; this.slow = 0; this.jaw = [0, 0]; this.gain = [1, 1.03, 0.9, 1.05, 0.98]; this.own = [0, 0, 0, 0, 0]; }
    trigger(kind, delay = 0) {
      const u = (lo, hi) => lo + this.r() * (hi - lo), t = this.n / EEG.fs + delay, b = c => this.ev.push({ k: 'b', c, w: u(0.045, 0.065), h: u(150, 300) });
      let mid = t + 0.2;
      if (kind === 'single') b(mid);
      if (kind === 'double') { const gap = u(0.24, 0.32); b(mid - 0.03); b(mid - 0.03 + gap); mid += gap / 2 - 0.03; }
      if (kind === 'jaw') { mid = t + 0.25; this.ev.push({ k: 'j', c: mid, w: u(0.17, 0.24), h: u(70, 120) }); this.ev.push({ k: 'b', c: mid, w: 0.09, h: u(20, 70) }); }
      return mid;                                   // centre of the event, in seconds
    }
    next() {
      const t = this.n++ / EEG.fs;
      this.slow = 0.985 * this.slow + 1.6 * gauss(this.r);
      const w = gauss(this.r); this.jaw = [w, this.jaw[0]];
      let s = this.slow + 3 * Math.sin(62.8 * t);
      for (const e of this.ev) {
        const d = (t - e.c) / e.w;
        if (e.k === 'b') { if (d > -5 && d < 14) s += e.h * (Math.exp(-d * d / 2) - 0.14 * Math.exp(-(((d - 4) / 2.6) ** 2) / 2)); }
        else if (Math.abs(d) < 1.6) s += e.h * Math.exp(-(d ** 6)) * Math.sin(2 * Math.PI * (27 + 6 * Math.sin(9 * t)) * t) * (1 + 0.5 * w);
      }
      if (this.ev.length && t - this.ev[0].c > 2) this.ev.shift();
      return this.gain.map((g, i) => { this.own[i] = 0.9 * this.own[i] + 1.2 * gauss(this.r); return 800 + g * s + this.own[i]; });
    }
  }
  const api = { EMG, EEG, lfilter, filtfilt, emgFeatures, eegFeatures, lda, EmgSim, EegSim, rng };
  if (typeof module !== 'undefined') module.exports = api; else root.Pipeline = api;
})(typeof self !== 'undefined' ? self : this);
