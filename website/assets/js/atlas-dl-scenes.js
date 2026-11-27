/* Algorithm Atlas, deep learning visuals: hands-on. Each scene runs the REAL
 * computation and re-runs it when a slider moves. Ink: 1 ink, 2 faint, 3 blue,
 * 4 purple, 5 orange.
 */
(function () {
  "use strict";
  const A = window.ASCII, R = A.register;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const PX = (x) => 3 + x * 58, PY = (y) => 1 + (1 - y) * 19;
  const UX = (gx) => clamp((gx - 3) / 58, 0, 1), UY = (gy) => clamp(1 - (gy - 1) / 19, 0, 1);
  const fmtNum = (v) => (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(1) : v.toFixed(3));
  const DL = "11_Algorithm_Atlas/02_Deep_Learning/";

  // mark the cells where f(x, y) changes sign: draws a boundary line of any angle
  function boundary(g, f, ch, ink) {
    for (let gy = 1; gy <= 20; gy++) for (let gx = 3; gx <= 61; gx++) {
      const v = f(UX(gx), UY(gy));
      if (Math.sign(v) !== Math.sign(f(UX(gx + 1), UY(gy))) || Math.sign(v) !== Math.sign(f(UX(gx), UY(gy + 1)))) g.set(gx, gy, ch, ink);
    }
  }

  // ============================================================== Perceptron
  R({
    id: "perceptron", group: "Deep Learning", title: "Perceptron: fix the line one mistake at a time",
    link: DL + "perceptron/", steps: 180, rate: 12, seed: 4,
    params: [{ id: "noise", label: "flipped labels", min: 0, max: 20, step: 5, value: 0, fmt: (v) => v + "%", reinit: true }],
    phases: [
      { name: "Correct: no change", text: "The point under <code>@</code> is already on the right side of the line, so the weights stay the same." },
      { name: "Mistake: move the line", text: "The point is on the wrong side. The perceptron adds it to the weights (<code>w &larr; w + y&middot;x</code>), which turns and shifts the line toward it." },
      { name: "A clean pass", text: "A full pass over the data with no mistakes: the line separates the two classes and stops moving. If some labels are flipped (slider), no straight line can be perfect, so this never happens and the line keeps jumping." },
    ],
    init(S, r) {
      const n = 30; S.pts = [];
      for (let i = 0; i < n; i++) {
        let x, y, d;
        do { x = r(); y = r(); d = y - (0.2 + 0.6 * x); } while (Math.abs(d) < 0.06);
        let c = d > 0 ? 1 : 0;
        if (r() * 100 < S.params.noise) c = 1 - c;
        S.pts.push([x, y, c]);
      }
      let w = [0, 0, 0], clean = 0, pass = 0; S.h = [];
      for (let k = 0; k < this.steps; k++) {
        const i = k % n, p = S.pts[i], x = [p[0] - 0.5, p[1] - 0.5, 1], t = p[2] ? 1 : -1;
        const s = w[0] * x[0] + w[1] * x[1] + w[2] * x[2], miss = s * t <= 0;
        if (miss) { w = w.map((v, j) => v + t * x[j]); pass++; }
        if (i === n - 1) { if (pass === 0) clean++; pass = 0; }
        S.h.push({ i, miss, w: w.slice(), clean });
      }
    },
    f: (w, x, y) => w[0] * (x - 0.5) + w[1] * (y - 0.5) + w[2],
    phase(S, k) { const h = S.h[k]; return h.clean > 0 ? 2 : h.miss ? 1 : 0; },
    readouts(S, k) {
      const h = S.h[k], acc = S.pts.filter((p) => (this.f(h.w, p[0], p[1]) > 0 ? 1 : 0) === p[2]).length;
      return [["pass", Math.floor(k / S.pts.length) + 1], ["updates so far", S.h.slice(0, k + 1).filter((q) => q.miss).length], ["points right now", `${acc} / ${S.pts.length}`], ["clean passes", h.clean]];
    },
    render(g, S, k) {
      const h = S.h[k];
      g.line(2, 0, 2, 21, "|", 2); g.line(2, 21, 62, 21, "-", 2);
      if (h.w.some((v) => v !== 0)) boundary(g, (x, y) => this.f(h.w, x, y), "#", h.miss ? 5 : 3);
      S.pts.forEach((p) => g.set(PX(p[0]), PY(p[1]), p[2] ? "x" : "o", 1));
      const p = S.pts[h.i]; g.set(PX(p[0]), PY(p[1]), "@", h.miss ? 5 : 3);
    },
  });

  // ==================================================== Activation functions
  const ACTS = [
    ["sigmoid", (x) => 1 / (1 + Math.exp(-x))],
    ["tanh", Math.tanh],
    ["ReLU", (x) => Math.max(0, x)],
    ["leaky ReLU", (x) => (x > 0 ? x : 0.1 * x)],
    ["GELU", (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)))],
  ];
  const deriv = (f, x) => (f(x + 1e-4) - f(x - 1e-4)) / 2e-4;
  R({
    id: "activations", group: "Deep Learning", title: "Activation functions and their slopes",
    link: DL + "activation_functions/", steps: 81, rate: 10,
    params: [{ id: "fn", label: "function", min: 0, max: 4, value: 0, fmt: (v) => ACTS[v][0] }],
    phases: [
      { name: "Flat: gradient stops", text: "The slope <code>f'(x)</code> (purple) is below 0.1 here, so backprop passes back almost nothing through this neuron. Sigmoid and tanh go flat for large |x|; ReLU is exactly flat for every negative x." },
      { name: "Sloped: gradient flows", text: "The slope here is at least 0.1, so the error signal gets through. The curve (blue) bends the straight weighted sum: without this bend, stacking layers would still give one straight line." },
    ],
    xs: (k) => -4 + k * 0.1,
    phase(S, k) { const f = ACTS[S.params.fn][1]; return deriv(f, this.xs(k)) < 0.0999 ? 0 : 1; },
    init() {},
    readouts(S, k) { const [n, f] = ACTS[S.params.fn], x = this.xs(k); return [["function", n], ["x", x.toFixed(1)], ["f(x)", f(x).toFixed(3)], ["slope f'(x)", deriv(f, x).toFixed(3)]]; },
    render(g, S, k) {
      const f = ACTS[S.params.fn][1], lo = -1.2, hi = 4.2;
      const X = (x) => 3 + (x + 4) / 8 * 58, Y = (y) => 1 + (hi - y) / (hi - lo) * 19;
      g.line(X(-4), Y(0), X(4), Y(0), "-", 2); g.line(X(0), Y(hi), X(0), Y(lo), "|", 2);
      g.text(X(4) - 1, Y(0) + 1, "x", 2); g.text(X(0) + 1, Y(hi), "y", 2);
      [1, 2, 3, 4].forEach((v) => g.text(X(0) - 2, Y(v), String(v), 2));
      for (let i = 0; i <= 116; i++) {
        const x = -4 + i / 116 * 8;
        g.set(X(x), Y(deriv(f, x)), ".", 4);
        g.set(X(x), Y(f(x)), "*", 3);
      }
      const x = this.xs(k); g.line(X(x), Y(hi), X(x), Y(lo), ":", 2);
      g.set(X(x), Y(f(x)), "@", 5); g.set(X(x), Y(deriv(f, x)), "o", 5);
      g.text(5, 1, "* f(x)", 3); g.text(5, 2, ". slope f'(x)", 4);
    },
  });

  // ============================================================== Optimizers
  // loss = 0.5 (x^2 + 10 y^2): a long, narrow valley
  const OPT = ["SGD", "Momentum", "Adam"], OCH = ["s", "m", "a"], OINK = [5, 4, 3];
  const LOSS = (x, y) => 0.5 * (x * x + 10 * y * y);
  R({
    id: "optimizers", group: "Deep Learning", title: "Optimizers race down a narrow valley",
    link: DL + "optimizers/", steps: 60, rate: 8,
    params: [{ id: "lr", label: "learning rate (same for all)", min: 0.01, max: 0.21, step: 0.01, value: 0.05, fmt: (v) => (+v).toFixed(2) }],
    phases: OPT.map((n, i) => ({
      name: `${n} is ahead`,
      text: [
        "Plain <b>SGD</b> has the lowest loss at this step. It steps straight down the slope: <code>w &larr; w &minus; lr&middot;g</code>. At lr = 0.2 it bounces between the steep walls forever, and above that it flies out.",
        "<b>Momentum</b> has the lowest loss at this step. It keeps a running velocity (<code>v &larr; 0.9v + g</code>), so it speeds up along the long gentle floor of the valley.",
        "<b>Adam</b> has the lowest loss at this step. It divides each step by a running size of that coordinate's gradient, so the steep and the gentle direction move at about the same speed (roughly lr per step).",
      ][i],
    })),
    init() {},
    compute(S) {
      const lr = S.params.lr, g = (p) => [p[0], 10 * p[1]], start = [-5, 1.2];
      S.path = OPT.map((_, o) => {
        let p = start.slice(), v = [0, 0], m = [0, 0], s = [0, 0]; const out = [p.slice()];
        for (let t = 1; t < this.steps; t++) {
          const gr = g(p);
          if (o === 0) p = p.map((w, j) => w - lr * gr[j]);
          if (o === 1) { v = v.map((q, j) => 0.9 * q + gr[j]); p = p.map((w, j) => w - lr * v[j]); }
          if (o === 2) {
            m = m.map((q, j) => 0.9 * q + 0.1 * gr[j]); s = s.map((q, j) => 0.999 * q + 0.001 * gr[j] ** 2);
            p = p.map((w, j) => w - lr * (m[j] / (1 - 0.9 ** t)) / (Math.sqrt(s[j] / (1 - 0.999 ** t)) + 1e-8));
          }
          if (!isFinite(p[0]) || !isFinite(p[1]) || Math.abs(p[1]) > 1e6) p = [NaN, NaN];
          out.push(p.slice());
        }
        return out;
      });
    },
    loss(S, o, k) { const p = S.path[o][k]; return isNaN(p[0]) ? Infinity : LOSS(p[0], p[1]); },
    phase(S, k) { let b = 0; for (let o = 1; o < 3; o++) if (this.loss(S, o, k) < this.loss(S, b, k)) b = o; return b; },
    readouts(S, k) { return [["step", k]].concat(OPT.map((n, o) => { const L = this.loss(S, o, k); return [n + " loss", isFinite(L) ? fmtNum(L) : "blew up"]; })); },
    render(g, S, k) {
      const X = (x) => 3 + (x + 6) / 8 * 58, Y = (y) => 1 + (1.6 - y) / 3.2 * 19;
      const UXo = (gx) => (gx - 3) / 58 * 8 - 6, UYo = (gy) => 1.6 - (gy - 1) / 19 * 3.2;
      const band = (gx, gy) => Math.floor(Math.log(LOSS(UXo(gx), UYo(gy)) + 1e-3) * 0.6);
      for (let gy = 1; gy <= 20; gy++) for (let gx = 3; gx <= 61; gx++) if (band(gx, gy) !== band(gx + 1, gy) || band(gx, gy) !== band(gx, gy + 1)) g.set(gx, gy, ".", 2);
      g.set(X(0), Y(0), "+", 1); g.text(X(0) + 1, Y(0) + 1, "min", 2);
      S.path.forEach((path, o) => {
        for (let t = 0; t < k; t++) { const q = path[t]; if (isNaN(q[0])) break; if (Math.abs(q[1]) <= 1.6 && q[0] >= -6 && q[0] <= 2) g.set(X(q[0]), Y(q[1]), "o", OINK[o]); }
        const p = path[k]; if (!isNaN(p[0])) g.set(X(clamp(p[0], -6, 2)), Y(clamp(p[1], -1.6, 1.6)), OCH[o], OINK[o]);
      });
      g.text(3, 21, "s SGD  m Momentum  a Adam  o earlier steps  start (-5,1.2)", 2);
    },
  });

  // ===================================================================== RNN
  const T = 40, PULSE = 3;
  R({
    id: "rnn-memory", group: "Deep Learning", title: "RNN: a memory that fades",
    link: DL + "rnn/", steps: T, rate: 5,
    params: [{ id: "w", label: "recurrent weight w", min: 0.5, max: 1.5, step: 0.05, value: 0.9, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Waiting", text: "One input (+1) arrives at step 3; every other input is 0. The hidden state <code>h</code> is the network's only memory: <code>h_t = tanh(w&middot;h_{t-1} + x_t)</code>." },
      { name: "Still remembers", text: "|h| is still above 0.1, so the network still carries a trace of the input. The purple number is the <b>gradient</b> &part;h_t/&part;h_3: how much a change at step 3 still matters now. It shrinks by w&middot;tanh' every step." },
      { name: "Stuck, gradient gone", text: "With w near or above 1, h gets stuck near a fixed value, but the gradient back to step 3 is under 0.01: tanh's flat ends shrink it at every step (<b>vanishing gradient</b>). The network holds a value but can no longer learn what caused it." },
      { name: "Forgotten", text: "|h| has dropped below 0.1 and the gradient back to step 3 is tiny (<b>vanishing gradient</b>), so training cannot link this step to the input. LSTMs were built to fix this." },
    ],
    init() {},
    compute(S) {
      const w = S.params.w; let h = 0, gr = 1; S.h = []; S.g = [];
      for (let t = 0; t < T; t++) {
        h = Math.tanh(w * h + (t === PULSE ? 1 : 0));
        if (t > PULSE) gr *= w * (1 - h * h);
        S.h.push(h); S.g.push(t >= PULSE ? gr : 0);
      }
    },
    phase(S, k) { return k < PULSE ? 0 : Math.abs(S.h[k]) < 0.1 ? 3 : Math.abs(S.g[k]) < 0.01 ? 2 : 1; },
    readouts(S, k) { return [["step t", k], ["input x_t", k === PULSE ? 1 : 0], ["memory h_t", S.h[k].toFixed(3)], ["gradient to step 3", k < PULSE ? "-" : fmtNum(S.g[k])]]; },
    render(g, S, k) {
      const X = (t) => 3 + t * 1.5, Y = (v) => 3 + (1 - v) * 12;
      g.text(0, Y(1), "1", 2); g.text(0, Y(0), "0", 2); g.line(3, Y(0), X(T - 1), Y(0), "-", 2);
      g.line(X(0.0), Y(0.1), X(T - 1), Y(0.1), ".", 2); g.text(X(T - 1) + 1, Y(0.1), "0.1", 2);
      for (let t = 0; t <= k; t++) g.set(X(t), Y(S.h[t]), t === k ? "@" : "*", t === k ? 5 : 3);
      g.text(X(PULSE) - 1, 1, "x=1", 5); g.set(X(PULSE), 2, "v", 5);
      for (let t = 0; t < T; t++) g.set(X(t), 17, t === PULSE ? "1" : "0", t === PULSE ? 5 : 2);
      g.text(3, 18, "inputs over time", 2);
      if (k >= PULSE) g.text(3, 20, "gradient back to the input: " + fmtNum(S.g[k]), 4);
    },
  });

  // ==================================================================== LSTM
  R({
    id: "lstm-cell", group: "Deep Learning", title: "LSTM: a forget gate controls the memory",
    link: DL + "lstm/", steps: T, rate: 5,
    params: [{ id: "f", label: "forget gate f", min: 0.5, max: 1, step: 0.01, value: 0.97, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Waiting", text: "At step 3 the <b>input gate</b> opens and writes +1 into the cell state <code>c</code>. The gates are set by hand here so you can see each one; a trained LSTM computes them from the data." },
      { name: "Kept in the cell", text: "Each step the cell keeps a share f of its old value: <code>c_t = f&middot;c_{t-1} + i&middot;g</code>. It is a plain multiply, not squashed through tanh, so with f near 1 the value and its gradient (f per step) survive for many steps." },
      { name: "Faded", text: "c is now below 0.1. A forget gate well below 1 wipes the memory quickly, which is what an LSTM wants when old information stops mattering. Compare the grey plain-RNN line (w = 0.9)." },
    ],
    init() {},
    compute(S) {
      const f = S.params.f; let c = 0, h = 0; S.c = []; S.r = [];
      for (let t = 0; t < T; t++) {
        c = f * c + (t === PULSE ? 1 : 0);
        h = Math.tanh(0.9 * h + (t === PULSE ? 1 : 0));
        S.c.push(c); S.r.push(h);
      }
    },
    phase(S, k) { return k < PULSE ? 0 : S.c[k] >= 0.1 ? 1 : 2; },
    readouts(S, k) { return [["step t", k], ["cell state c_t", S.c[k].toFixed(3)], ["gradient to step 3 (f^n)", k < PULSE ? "-" : fmtNum(S.params.f ** (k - PULSE))], ["plain RNN h_t", S.r[k].toFixed(3)]]; },
    render(g, S, k) {
      const X = (t) => 3 + t * 1.5, Y = (v) => 3 + (1 - v) * 12;
      g.text(0, Y(1), "1", 2); g.text(0, Y(0), "0", 2); g.line(3, Y(0), X(T - 1), Y(0), "-", 2);
      g.line(X(0), Y(0.1), X(T - 1), Y(0.1), ".", 2); g.text(X(T - 1) + 1, Y(0.1), "0.1", 2);
      for (let t = 0; t <= k; t++) { g.set(X(t), Y(S.r[t]), "+", 2); g.set(X(t), Y(S.c[t]), t === k ? "@" : "*", t === k ? 5 : 3); }
      g.text(X(PULSE) - 1, 1, "write +1", 5); g.set(X(PULSE), 2, "v", 5);
      const gate = (name, v, y) => { g.text(3, y, name.padEnd(9), 2); g.text(12, y, "#".repeat(Math.round(v * 20)).padEnd(20, "."), 4); g.text(33, y, v.toFixed(2), 4); };
      gate("forget", S.params.f, 17); gate("input", k === PULSE ? 1 : 0, 18);
      g.text(3, 20, "* LSTM cell state c    + plain RNN h (w = 0.9)", 2);
    },
  });

  // ============================================================= Autoencoder
  R({
    id: "autoencoder", group: "Deep Learning", title: "Autoencoder: squeeze, then rebuild",
    link: DL + "autoencoder/", steps: 80, rate: 6, seed: 6,
    params: [{ id: "z", label: "bottleneck size", min: 1, max: 2, value: 1, reinit: true }],
    phases: [
      { name: "Learning", text: "Each 2-number point <code>o</code> is squeezed by the <b>encoder</b> into the bottleneck, then the <b>decoder</b> tries to rebuild it (<code>x</code>, joined by a faint line). Gradient descent shrinks the rebuild error each step." },
      { name: "Learned", text: "The error is now within 0.0005 of the best possible for this bottleneck. With 1 number, every rebuild lands on one line (blue), the direction PCA would pick, and the sideways spread is lost. With 2 numbers there is no squeeze, so it can copy (almost) perfectly, but it takes longer; that is why real autoencoders keep the bottleneck small." },
    ],
    init(S, r) {
      const n = 40, a = 0.5; S.X = [];
      for (let i = 0; i < n; i++) { const u = r.normal() * 0.38, v = r.normal() * 0.09; S.X.push([u * Math.cos(a) - v * Math.sin(a), u * Math.sin(a) + v * Math.cos(a)]); }
      const m = [0, 1].map((j) => S.X.reduce((s, p) => s + p[j], 0) / n); S.X = S.X.map((p) => [p[0] - m[0], p[1] - m[1]]);
      const c = [[0, 0], [0, 0]]; S.X.forEach((p) => { for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) c[i][j] += p[i] * p[j] / n; });
      const tr = c[0][0] + c[1][1], det = c[0][0] * c[1][1] - c[0][1] ** 2, lam2 = tr / 2 - Math.sqrt(tr * tr / 4 - det);
      const z = S.params.z; S.best = z === 1 ? lam2 : 0;
      let E = Array.from({ length: z }, () => [r.normal() * 0.3, r.normal() * 0.3]), D = Array.from({ length: 2 }, () => Array.from({ length: z }, () => r.normal() * 0.3));
      const fwd = (E, D) => S.X.map((x) => { const h = E.map((e) => e[0] * x[0] + e[1] * x[1]); return { h, y: D.map((d) => d.reduce((s, w, j) => s + w * h[j], 0)) }; });
      const mse = (out) => out.reduce((s, o, i) => s + (o.y[0] - S.X[i][0]) ** 2 + (o.y[1] - S.X[i][1]) ** 2, 0) / n;
      S.hist = []; const lr = 1.0;
      for (let t = 0; t < this.steps; t++) {
        const out = fwd(E, D); S.hist.push({ y: out.map((o) => o.y), mse: mse(out), D: D.map((d) => d.slice()) });
        const gD = D.map((d) => d.map(() => 0)), gE = E.map(() => [0, 0]);
        out.forEach((o, i) => {
          const x = S.X[i], rr = [o.y[0] - x[0], o.y[1] - x[1]];
          for (let a2 = 0; a2 < 2; a2++) for (let j = 0; j < z; j++) gD[a2][j] += 2 * rr[a2] * o.h[j] / n;
          for (let j = 0; j < z; j++) { const back = 2 * (D[0][j] * rr[0] + D[1][j] * rr[1]) / n; gE[j][0] += back * x[0]; gE[j][1] += back * x[1]; }
        });
        D = D.map((d, a2) => d.map((w, j) => w - lr * gD[a2][j])); E = E.map((e, j) => e.map((w, q) => w - lr * gE[j][q]));
      }
      S.m0 = S.hist[0].mse;
    },
    phase(S, k) { return S.hist[k].mse <= S.best + 0.0005 ? 1 : 0; },
    readouts(S, k) { return [["training step", k], ["bottleneck", S.params.z + (S.params.z === 1 ? " number" : " numbers")], ["rebuild error", S.hist[k].mse.toFixed(4)], ["best possible", S.best.toFixed(4)]]; },
    render(g, S, k) {
      const X = (x) => 32 + x * 26, Y = (y) => 11 - y * 13;
      g.line(X(-1.1), Y(0), X(1.1), Y(0), "-", 2); g.line(X(0), Y(0.8), X(0), Y(-0.8), "|", 2);
      const h = S.hist[k];
      if (S.params.z === 1) { const d = h.D.map((r) => r[0]), L = Math.hypot(d[0], d[1]) || 1; g.line(X(-1.1 * d[0] / L), Y(-1.1 * d[1] / L), X(1.1 * d[0] / L), Y(1.1 * d[1] / L), "-", 3); }
      S.X.forEach((p, i) => g.line(X(p[0]), Y(p[1]), X(h.y[i][0]), Y(h.y[i][1]), ".", 2));
      S.X.forEach((p) => g.set(X(p[0]), Y(p[1]), "o", 1));
      h.y.forEach((p) => g.set(X(p[0]), Y(p[1]), "x", 5));
      g.text(1, 21, `o input (2 numbers)  ->  ${S.params.z} number${S.params.z > 1 ? "s" : ""}  ->  x rebuild`, 2);
    },
  });
})();
