/* Machine Learning visuals, part A: fundamentals and supervised learning.
 * SVG scenes (svg: true) drawn with viz-kit.js; every number on screen is computed here. */
(function () {
  "use strict";
  const R = window.ASCII.register, { ml, clamp, lerp, ease, fmt } = window.VIZ;
  const ML = "02_Machine_Learning/";
  const CL = ["blue", "orange", "purple", "green"];
  const byK = (cuts) => (S, k) => { let p = 0; cuts.forEach((c, i) => { if (k >= c) p = i; }); return p; };
  const pts = (V, P, list, o = {}) => list.forEach((q) => V.dot(P.X(q[0]), P.Y(q[1]), o.r || 4.5, CL[q[2] || 0], o));
  const polyRow = (x, d) => Array.from({ length: d + 1 }, (_, i) => x ** i);
  const polyFit = (xs, ys, d, lam = 1e-6) => ml.lstsq(xs.map((x) => polyRow(x, d)), ys, lam);
  const polyEval = (w, x) => ml.dot(w, polyRow(x, w.length - 1));
  const mse = (f, xs, ys) => ml.mean(xs.map((x, i) => (f(x) - ys[i]) ** 2));

  // ======================================================== 1. What is ML
  R({
    id: "ml-what-is-ml", svg: true, group: "Machine Learning", title: "Writing rules vs learning rules",
    link: ML + "01_Fundamentals/01_What_is_Machine_Learning/", steps: 60, rate: 6, seed: 3,
    params: [{ id: "n", label: "examples to learn from", min: 4, max: 60, step: 2, value: 20, reinit: true }],
    phases: [
      { name: "Traditional programming", text: "A person writes the rule by hand (<b>spam if more than 7 links</b>). The computer just follows it. The rule is only as good as the person's guess." },
      { name: "Machine learning", text: "We give the computer <b>examples with answers</b>. It tries every cut-off and keeps the one that makes the fewest mistakes on those examples. Give it more examples and the learned rule usually gets better on new emails." },
    ],
    phase: byK([0, 30]),
    init(S, r) {
      const gen = (n) => Array.from({ length: n }, (_, i) => { const c = i % 2; return [clamp((c ? 6 : 2.3) + r.normal() * (c ? 1.8 : 1.3), 0, 10), c]; });
      S.train = gen(S.params.n); S.test = gen(400);
      let best = [1e9, 0];
      for (let t = 0; t <= 10; t += 0.05) { const e = S.train.filter(([x, c]) => (x > t ? 1 : 0) !== c).length; if (e < best[0]) best = [e, t]; }
      S.learned = best[1]; S.hand = 7;
      S.acc = (t) => S.test.filter(([x, c]) => (x > t ? 1 : 0) === c).length / S.test.length;
    },
    readouts(S) { return [["hand-written rule", "links > 7"], ["learned rule", `links > ${S.learned.toFixed(1)}`], ["hand rule on 400 new emails", (S.acc(S.hand) * 100).toFixed(1) + "% right"], ["learned rule on the same emails", (S.acc(S.learned) * 100).toFixed(1) + "% right"]]; },
    draw(V, S, k, f) {
      const ph = k < 30 ? 0 : 1, on = (i) => (ph === i ? 1 : 0.35);
      const flow = (y, a, b, mid, out, i) => {
        V.group({ opacity: on(i) }, () => {
          V.box(20, y, 92, 30, "faint"); V.text(66, y + 15, a, "ink", { anchor: "middle", size: 12 });
          V.box(20, y + 38, 92, 30, "faint"); V.text(66, y + 53, b, "ink", { anchor: "middle", size: 12 });
          V.arrow(116, y + 15, 160, y + 32, "faint"); V.arrow(116, y + 53, 160, y + 36, "faint");
          V.box(164, y + 18, 120, 34, i ? "blue" : "ink", { w: 2 }); V.text(224, y + 35, mid, i ? "blue" : "ink", { anchor: "middle", bold: true });
          V.arrow(288, y + 35, 330, y + 35, "faint"); V.box(334, y + 18, 110, 34, "orange"); V.text(389, y + 35, out, "orange", { anchor: "middle", bold: true });
        });
      };
      flow(12, "rules", "data", "program", "answers", 0);
      flow(94, "data", "answers", "learning", "a rule", 1);
      // AI > ML > DL
      V.rect(470, 18, 155, 150, "soft", { rx: 14 }); V.text(482, 34, "AI", "faint", { bold: true });
      V.rect(486, 46, 124, 108, "blue", { rx: 12, opacity: 0.12 }); V.text(498, 62, "Machine learning", "blue", { bold: true, size: 11 });
      V.rect(504, 78, 88, 62, "purple", { rx: 10, opacity: 0.18 }); V.text(548, 103, "Deep", "purple", { anchor: "middle", bold: true, size: 11 }); V.text(548, 119, "learning", "purple", { anchor: "middle", bold: true, size: 11 });
      // number line of examples
      const P = V.plot({ x: 30, y: 196, w: 580, h: 110, xr: [0, 10], yr: [0, 1] });
      P.axes({ xt: [0, 2, 4, 6, 8, 10], xl: "number of links in the email", grid: false });
      const shown = ph ? S.train.length : 0;
      S.train.slice(0, shown).forEach(([x, c], i) => V.dot(P.X(x), P.Y(c ? 0.68 : 0.32) + ((i * 7) % 11 - 5), 5, CL[c]));
      V.text(36, 216, "spam (orange) and normal (blue) examples", "faint", { size: 11 });
      const thr = (t, c, lab, dash) => { V.line(P.X(t), 200, P.X(t), 300, c, 2.5, { "stroke-dasharray": dash }); V.label(P.X(t), 192, lab, c, { size: 10 }); };
      thr(S.hand, "ink", "hand rule", "5 4");
      if (ph) { const t = lerp(S.hand, S.learned, ease(clamp((k - 30 + f) / 12, 0, 1))); thr(t, "blue", "learned rule"); }
    },
  });

  // ======================================================== 2. How machines learn
  R({
    id: "ml-learning-loop", svg: true, group: "Machine Learning", title: "The learning loop: predict, measure, adjust",
    link: ML + "01_Fundamentals/02_How_Machines_Learn/", steps: 132, rate: 8, seed: 5,
    params: [
      { id: "lr", label: "learning rate (a hyperparameter)", min: 0.05, max: 1.95, step: 0.05, value: 0.5, fmt: (v) => (+v).toFixed(2) },
      { id: "xnew", label: "new student: hours studied", min: 0, max: 10, step: 0.5, value: 7, fmt: (v) => v + " h" },
    ],
    phases: [
      { name: "Predict", text: "The model guesses a score for every student with its current <b>parameters</b> (slope w and starting point b). At first they are 0, so the guesses are bad." },
      { name: "Measure the error", text: "Each red line is one mistake. The <b>loss</b> (mean squared error) adds them up into one number the computer can try to shrink." },
      { name: "Adjust", text: "Gradient descent nudges w and b in the direction that lowers the loss. The <b>learning rate</b> sets the size of the nudge: you choose it, the model does not learn it." },
      { name: "Repeat", text: "The same three moves run again and again (here 40 times). Each loop the line fits a little better and the loss curve drops. Too large a learning rate and the loss grows instead." },
      { name: "Inference", text: "Training is over and the parameters are frozen. A new student arrives: the model just applies the line (purple). No learning happens at this stage." },
    ],
    phase(S, k) { return k >= 102 ? 4 : k >= 72 ? 3 : Math.floor((k % 24) / 8); },
    stage(k) { return k >= 102 ? 3 : k >= 72 ? -1 : Math.floor((k % 24) / 8); },
    init(S, r) {
      S.data = Array.from({ length: 16 }, () => { const x = r() * 10; return [x, clamp(20 + 6.5 * x + r.normal() * 7, 0, 100)]; });
    },
    compute(S) {
      const X = S.data.map(([x]) => [1, x / 10]), y = S.data.map((q) => q[1] / 100);
      let w = [0, 0]; S.hist = [];
      for (let t = 0; t <= 40; t++) {
        const e = X.map((x, i) => ml.dot(w, x) - y[i]); S.hist.push({ w: w.slice(), loss: ml.mean(e.map((v) => v * v)) * 1e4 });
        const g = [0, 1].map((j) => 2 * ml.mean(e.map((v, i) => v * X[i][j])));
        w = w.map((v, j) => v - S.params.lr * g[j]); if (!isFinite(w[0]) || Math.abs(w[0]) > 1e6) w = [NaN, NaN];
      }
    },
    line(S, i, x) { const w = S.hist[i].w; return 100 * (w[0] + w[1] * x / 10); },
    it: (k) => (k >= 102 ? 40 : k >= 72 ? Math.min(40, 3 + Math.floor((k - 72) / 30 * 38)) : Math.floor(k / 24)),
    readouts(S, k) {
      const i = this.it(k), h = S.hist[i], ok = isFinite(h.loss);
      return [["training step", k >= 102 ? "done (40)" : i], ["slope w", ok ? (h.w[1] * 10).toFixed(2) + " pts/h" : "blew up"], ["start b", ok ? (h.w[0] * 100).toFixed(1) : "-"], ["loss (MSE)", ok ? fmt(h.loss, 1) : "blew up"],
        ["prediction for the new student", k >= 102 && ok ? this.line(S, 40, S.params.xnew).toFixed(1) + " points" : "-"]];
    },
    draw(V, S, k, f) {
      const P = V.plot({ x: 46, y: 16, w: 330, h: 300, xr: [0, 10], yr: [0, 110] }).axes({ xt: [0, 2, 4, 6, 8, 10], yt: [0, 50, 100], xl: "hours studied", yl: "exam score" });
      const i = this.it(k), st = this.stage(k), h = S.hist[i], ok = isFinite(h.loss), fz = ((k % 8) + f) / 8;
      if (ok && st === 1) S.data.forEach(([x, y]) => V.line(P.X(x), P.cy(y), P.X(x), P.cy(this.line(S, i, x)), "red", 2, { opacity: 0.8 }));
      if (ok && st === 2 && i < 40) { const a = ease(fz); V.line(P.X(0), P.cy(this.line(S, i, 0)), P.X(10), P.cy(this.line(S, i, 10)), "faint", 2, { "stroke-dasharray": "4 4" }); const n = S.hist[i + 1]; if (isFinite(n.loss)) V.line(P.X(0), P.cy(lerp(this.line(S, i, 0), this.line(S, i + 1, 0), a)), P.X(10), P.cy(lerp(this.line(S, i, 10), this.line(S, i + 1, 10), a)), "blue", 3); }
      else if (ok) V.line(P.X(0), P.cy(this.line(S, i, 0)), P.X(10), P.cy(this.line(S, i, 10)), k >= 102 ? "purple" : "blue", 3);
      S.data.forEach(([x, y]) => V.dot(P.X(x), P.Y(y), 5, "ink"));
      if (k >= 102 && ok) { const x = S.params.xnew, y = this.line(S, 40, x); V.line(P.X(x), P.Y(0), P.X(x), P.cy(y), "purple", 1.5, { "stroke-dasharray": "3 3" }); V.dot(P.X(x), P.cy(y), 8, "purple"); V.label(P.X(x), P.cy(y) - 18, "predict " + y.toFixed(0), "purple", { size: 10 }); }
      // loop diagram
      const cx = 510, cy = 96, rad = 58, names = ["Predict", "Measure error", "Adjust"];
      V.circle(cx, cy, rad, "grid", { ring: true, w: 10, opacity: 0.6 });
      names.forEach((n, j) => {
        const a = -Math.PI / 2 + j * 2 * Math.PI / 3, x = cx + rad * Math.cos(a), y = cy + rad * Math.sin(a), act = st === j || (st < 0 && j === Math.floor(k * 1.5) % 3);
        V.circle(x, y, act ? 11 : 8, act ? "blue" : "faint"); V.label(x, y + (j ? 24 : -22), n, act ? "blue" : "faint", { size: 11, bold: act });
      });
      V.text(cx, cy, k >= 102 ? "frozen" : st < 0 ? "×40" : "loop " + (i + 1), k >= 102 ? "purple" : st < 0 ? "blue" : "faint", { anchor: "middle", bold: true });
      // loss curve
      const L = V.plot({ x: 420, y: 205, w: 200, h: 100, xr: [0, 40], yr: [0, Math.max(...S.hist.filter((q) => isFinite(q.loss)).map((q) => q.loss)) * 1.05 || 1] }).axes({ xl: "training step", yl: "loss" });
      V.polyline(S.hist.slice(0, i + 1).map((q, t) => [L.X(t), L.cy(q.loss)]), "red", 2);
      if (ok) V.dot(L.X(i), L.cy(h.loss), 4, "red");
    },
  });

  // ======================================================== 3. Features and labels
  const FEATS = [["size (m²)", 40, 200], ["rooms", 1, 5], ["age (years)", 0, 50], ["distance to centre (km)", 1, 20]];
  R({
    id: "ml-features-labels", svg: true, group: "Machine Learning", title: "Features in, label out",
    link: ML + "01_Fundamentals/03_Features_and_Labels/", steps: 64, rate: 3, seed: 8,
    params: [{ id: "feat", label: "feature to plot", min: 0, max: 3, value: 0, fmt: (v) => FEATS[v][0] }],
    phases: [
      { name: "Strong signal", text: "Each row is one example (a house). The blue columns are <b>features</b>: what we know. The orange column is the <b>label</b>: what we want to predict. This feature moves with the price (|r| above 0.6), so it is a useful clue." },
      { name: "Weak signal", text: "This feature barely moves with the price on its own (|r| at most 0.6). It may still help together with other features, but alone it is a weak clue." },
    ],
    init(S, r) {
      S.rows = Array.from({ length: 40 }, () => {
        const size = 40 + r() * 160, rooms = clamp(Math.round(size / 45 + r.normal() * 0.6), 1, 5), age = Math.round(r() * 50), dist = 1 + r() * 19;
        return [Math.round(size), rooms, age, +dist.toFixed(1), Math.round(30 + 1.6 * size + 12 * rooms - 1.1 * age - 2.5 * dist + r.normal() * 25)];
      });
      S.r = FEATS.map((_, j) => { const a = S.rows.map((q) => q[j]), b = S.rows.map((q) => q[4]), ma = ml.mean(a), mb = ml.mean(b); return ml.mean(a.map((v, i) => (v - ma) * (b[i] - mb))) / (ml.std(a) * ml.std(b)); });
    },
    phase(S) { return Math.abs(S.r[S.params.feat]) > 0.6 ? 0 : 1; },
    readouts(S, k) { const j = S.params.feat, row = S.rows[k % 8]; return [["feature", FEATS[j][0]], ["correlation r with price", S.r[j].toFixed(2)], ["highlighted house", `${row[j]} → ${row[4]}k`], ["rows × features", "40 × 4"]]; },
    draw(V, S, k, f) {
      const j = S.params.feat, hi = k % 8, cols = ["size", "rooms", "age", "km", "price"], cx = [20, 72, 118, 158, 200];
      V.rect(14, 14, 238, 26, "soft", { rx: 6 });
      cols.forEach((c, i) => V.text(cx[i] + 18, 27, c, i === 4 ? "orange" : "blue", { anchor: "middle", bold: true, size: 12 }));
      V.label(84, 50, "features (inputs)", "blue", { size: 10 }); V.label(218, 50, "label", "orange", { size: 10 });
      S.rows.slice(0, 8).forEach((row, i) => {
        const y = 72 + i * 30;
        if (i === hi) V.rect(14, y - 13, 238, 26, "blue", { opacity: 0.1, rx: 6 });
        row.forEach((v, c) => V.text(cx[c] + 18, y, String(v), c === 4 ? "orange" : c === j ? "blue" : "ink", { anchor: "middle", mono: true, size: 12, bold: c === j || c === 4 }));
      });
      V.text(133, 318, "… 32 more rows", "faint", { anchor: "middle", size: 11 });
      const [name, lo, up] = FEATS[j], P = V.plot({ x: 320, y: 20, w: 300, h: 280, xr: [lo, up], yr: [50, 450] }).axes({ xt: [lo, up], yt: [100, 200, 300, 400], xl: name + " (feature)", yl: "price, thousands (label)" });
      const xs = S.rows.map((q) => q[j]), ys = S.rows.map((q) => q[4]), w = ml.lstsq(xs.map((x) => [1, x]), ys);
      V.line(P.X(lo), P.cy(w[0] + w[1] * lo), P.X(up), P.cy(w[0] + w[1] * up), "blue", 2, { opacity: 0.6 });
      S.rows.forEach((q, i) => V.dot(P.X(q[j]), P.Y(q[4]), i === hi ? 7 : 4.5, i === hi ? "orange" : "ink", { opacity: i === hi ? 1 : 0.75 }));
      V.label(P.x + P.w - 60, P.y + 16, "r = " + S.r[j].toFixed(2), "blue", { size: 11, mono: true });
    },
  });

  // ======================================================== 4. Train / validation / test
  R({
    id: "ml-data-split", svg: true, group: "Machine Learning", title: "Train, validation and test sets",
    link: ML + "01_Fundamentals/04_Train_Validation_Test/", steps: 80, rate: 8, seed: 21,
    params: [
      { id: "tr", label: "train share", min: 30, max: 80, step: 5, value: 60, fmt: (v) => v + "%", reinit: true },
      { id: "va", label: "validation share", min: 0, max: 30, step: 5, value: 20, fmt: (v) => v + "%", reinit: true },
    ],
    phases: [
      { name: "Shuffle", text: "First shuffle the rows, so each part gets a fair mix of easy and hard examples." },
      { name: "Split", text: "<b>Training set</b> (blue): the model learns from it. <b>Validation set</b> (purple): used to choose between models. <b>Test set</b> (orange): locked away until the very end." },
      { name: "Train and choose", text: "Polynomials of degree 1 to 9 are fitted on the training set. The one with the lowest <b>validation</b> error is chosen. With no validation set, the only guide is training error, which always prefers the wiggliest curve." },
      { name: "Final test", text: "Only now is the test set used, once, to report how the chosen model does on data it has never influenced." },
    ],
    phase: byK([0, 20, 40, 60]),
    init(S, r) {
      const n = 60; S.pts = Array.from({ length: n }, (_, i) => { const x = -1 + 2 * i / (n - 1); return [x, Math.sin(2.6 * x) + r.normal() * 0.28]; });
      S.order = ml.shuffle(r, [...Array(n).keys()]);
      const ntr = Math.round(n * S.params.tr / 100), nva = Math.min(n - ntr - 1, Math.round(n * S.params.va / 100));
      S.part = new Array(n); S.order.forEach((idx, pos) => { S.part[idx] = pos < ntr ? 0 : pos < ntr + nva ? 1 : 2; });
      const sel = (p) => S.pts.filter((_, i) => S.part[i] === p), tr = sel(0), va = sel(1), te = sel(2);
      S.n = [tr.length, va.length, te.length];
      S.fits = []; for (let d = 1; d <= 9; d++) { const w = polyFit(tr.map((q) => q[0]), tr.map((q) => q[1]), d), f = (x) => polyEval(w, x); S.fits.push({ d, w, tr: mse(f, tr.map((q) => q[0]), tr.map((q) => q[1])), va: va.length ? mse(f, va.map((q) => q[0]), va.map((q) => q[1])) : null, te: mse(f, te.map((q) => q[0]), te.map((q) => q[1])) }); }
      const key = va.length ? "va" : "tr"; S.best = S.fits.reduce((b, q) => (q[key] < b[key] ? q : b));
    },
    readouts(S, k) {
      const b = S.best; return [["rows: train / val / test", S.n.join(" / ")], ["chosen degree", k >= 40 ? b.d + (S.n[1] ? " (by validation)" : " (by training error!)") : "-"], ["train error", k >= 40 ? b.tr.toFixed(3) : "-"], ["validation error", k >= 40 && b.va != null ? b.va.toFixed(3) : "-"], ["test error", k >= 60 ? b.te.toFixed(3) : "locked"]];
    },
    draw(V, S, k, f) {
      const n = S.pts.length, cw = 9.6, colr = ["blue", "purple", "orange"], t = k < 20 ? ease(clamp((k + f) / 18, 0, 1)) : 1;
      V.text(20, 16, "60 rows", "faint", { size: 11 });
      S.pts.forEach((_, i) => {
        const pos = S.order.indexOf(i), x = 20 + lerp(i, pos, t) * cw;
        V.rect(x, 26, cw - 1.5, 16, k >= 20 ? colr[S.part[i]] : "faint", { rx: 2, opacity: k >= 20 ? 0.9 : 0.5 });
      });
      if (k >= 20) { let x = 20; ["train", "validation", "test"].forEach((nm, p) => { const w = S.n[p] * cw; if (w > 30) V.text(x + w / 2, 54, `${nm} (${S.n[p]})`, colr[p], { anchor: "middle", size: 11, bold: true }); x += w; }); }
      const P = V.plot({ x: 40, y: 72, w: 340, h: 250, xr: [-1, 1], yr: [-1.8, 1.8] }).axes({ xl: "x", yl: "y" });
      S.pts.forEach((q, i) => { const p = S.part[i]; if (k >= 60 || p !== 2 || k < 20) V.dot(P.X(q[0]), P.Y(q[1]), 4.5, k >= 20 ? colr[p] : "faint", { opacity: k < 60 && p === 2 ? 0.25 : 1 }); });
      if (k >= 40) {
        const show = k < 60 ? S.fits[Math.floor((k - 40) / 20 * 9) % 9] : S.best;
        if (k < 60) V.text(P.x + 8, P.y + 14, "trying degree " + show.d, "faint", { size: 11 });
        P.curve((x) => polyEval(show.w, x), k < 60 ? "faint" : "green", 3);
        if (k >= 60) P.curve((x) => polyEval(S.best.w, x), "green", 3);
      }
      // error bars by degree
      const B = V.plot({ x: 430, y: 80, w: 190, h: 200, xr: [0.5, 9.5], yr: [0, 0.4] }).axes({ xt: [1, 3, 5, 7, 9], xl: "polynomial degree", yl: "error" });
      if (k >= 40) {
        S.fits.forEach((q) => { V.rect(B.X(q.d) - 7, B.cy(q.tr), 6, B.Y(0) - B.cy(q.tr), "blue", { opacity: 0.8 }); if (q.va != null) V.rect(B.X(q.d) + 1, B.cy(q.va), 6, B.Y(0) - B.cy(q.va), "purple", { opacity: 0.8 }); });
        V.circle(B.X(S.best.d), B.y - 8, 5, "green"); V.text(B.X(S.best.d), B.y - 20, "chosen", "green", { anchor: "middle", size: 10, bold: true });
      }
      V.text(430, 336, "blue: train error   purple: validation error", "faint", { size: 10 });
    },
  });

  // ======================================================== 5. Bias and variance
  R({
    id: "ml-bias-variance", svg: true, group: "Machine Learning", title: "Underfitting, overfitting and the sweet spot",
    link: ML + "01_Fundamentals/05_Overfitting_and_Bias_Variance/", steps: 50, rate: 2.5, seed: 4,
    params: [{ id: "deg", label: "model complexity (degree)", min: 1, max: 12, value: 3 }],
    phases: [
      { name: "Underfitting (high bias)", text: "The curve is too simple to follow the pattern. Training <b>and</b> test errors are both high. The five faint curves, each trained on a different sample, all agree, but they are all wrong in the same way: that is <b>bias</b>." },
      { name: "Good fit", text: "Test error is close to its lowest. The curve follows the pattern and ignores most of the noise." },
      { name: "Overfitting (high variance)", text: "Training error keeps falling but test error rises: the curve memorises the noise. The five faint curves, each trained on a different sample, disagree wildly: that is <b>variance</b>." },
    ],
    init(S, r) {
      const truth = (x) => Math.sin(3 * x), gen = (n) => Array.from({ length: n }, () => { const x = -1 + 2 * r(); return [x, truth(x) + r.normal() * 0.3]; });
      S.truth = truth; S.sets = Array.from({ length: 6 }, () => gen(18)); S.test = gen(300);
      S.curve = []; for (let d = 1; d <= 12; d++) {
        const fits = S.sets.map((s) => polyFit(s.map((q) => q[0]), s.map((q) => q[1]), d, 1e-4));
        const f0 = (x) => polyEval(fits[0], x), tx = S.test.map((q) => q[0]), ty = S.test.map((q) => q[1]);
        S.curve.push({ fits, tr: mse(f0, S.sets[0].map((q) => q[0]), S.sets[0].map((q) => q[1])), te: mse(f0, tx, ty) });
      }
      S.best = S.curve.reduce((b, q, i) => (q.te < S.curve[b].te ? i : b), 0) + 1;
    },
    phase(S) { const d = S.params.deg, c = S.curve[d - 1].te, b = S.curve[S.best - 1].te; return c <= b * 1.3 ? 1 : d < S.best ? 0 : 2; },
    readouts(S) { const c = S.curve[S.params.deg - 1]; return [["degree", S.params.deg], ["training error", c.tr.toFixed(3)], ["test error", c.te.toFixed(3)], ["best degree on test", S.best]]; },
    draw(V, S, k, f) {
      const d = S.params.deg, c = S.curve[d - 1];
      const P = V.plot({ x: 40, y: 16, w: 340, h: 300, xr: [-1, 1], yr: [-2, 2] }).axes({ xl: "x", yl: "y" });
      P.curve(S.truth, "green", 2, 100, { "stroke-dasharray": "6 5", opacity: 0.8 });
      c.fits.slice(1).forEach((w, i) => P.curve((x) => polyEval(w, x), "purple", 1.5, 120, { opacity: (Math.floor(k / 10) % 5) === i ? 0.75 : 0.18 }));
      P.curve((x) => polyEval(c.fits[0], x), "blue", 3);
      pts(V, P, S.sets[0].map((q) => [q[0], q[1], 0]), { r: 5 });
      V.text(50, 30, "dashed green: true pattern", "green", { size: 11 });
      const mx = Math.max(...S.curve.map((q) => Math.min(q.te, 1.2)));
      const E = V.plot({ x: 430, y: 30, w: 190, h: 220, xr: [1, 12], yr: [0, mx * 1.05] }).axes({ xt: [1, 4, 8, 12], xl: "degree", yl: "error" });
      V.polyline(S.curve.map((q, i) => [E.X(i + 1), E.cy(q.tr)]), "blue", 2.5); V.polyline(S.curve.map((q, i) => [E.X(i + 1), E.cy(q.te)]), "orange", 2.5);
      V.line(E.X(d), E.y, E.X(d), E.y + E.h, "ink", 1.5, { "stroke-dasharray": "3 3" });
      V.dot(E.X(d), E.cy(c.tr), 5, "blue"); V.dot(E.X(d), E.cy(c.te), 5, "orange");
      V.text(430, 290, "blue: training error", "blue", { size: 11 }); V.text(430, 306, "orange: test error", "orange", { size: 11 });
      V.text(E.X(1.3), E.y + 12, "underfit", "faint", { size: 10 }); V.text(E.X(11.8), E.y + 12, "overfit", "faint", { size: 10, anchor: "end" });
    },
  });

  // ======================================================== 6. ML workflow
  const STAGES = [
    ["Define the problem", "What decision will the prediction support? What counts as success?"],
    ["Collect data", "Gather examples with the answer (label) attached."],
    ["Clean and explore", "Fix errors, handle gaps, plot everything."],
    ["Engineer features", "Turn raw columns into useful numbers."],
    ["Train models", "Start with a simple baseline, then try stronger models."],
    ["Evaluate", "Pick by validation score; test once at the end."],
    ["Deploy", "Put the model where it makes real predictions."],
    ["Monitor", "Watch for drift; collect new data and loop back."],
  ];
  R({
    id: "ml-workflow", svg: true, group: "Machine Learning", title: "The machine learning workflow",
    link: ML + "01_Fundamentals/06_The_ML_Workflow/", steps: 96, rate: 4,
    phases: STAGES.map(([n, t]) => ({ name: n, text: t })),
    phase: (S, k) => Math.floor(k / 12),
    init() {},
    readouts(S, k) { const i = Math.floor(k / 12); return [["stage", `${i + 1} of 8`], ["you are doing", STAGES[i][0]], ["loops back?", i === 7 ? "yes: to collecting data" : "no"]]; },
    draw(V, S, k, f) {
      const i = Math.floor(k / 12), pos = (j) => (j < 4 ? [40 + j * 150, 70] : [40 + (7 - j) * 150, 220]);
      for (let j = 0; j < 8; j++) {
        const [x, y] = pos(j), act = j === i, done = j < i;
        V.box(x, y, 124, 74, act ? "blue" : done ? "green" : "faint", { w: act ? 2.5 : 1.5 });
        V.circle(x + 18, y + 18, 11, act ? "blue" : done ? "green" : "grid"); V.text(x + 18, y + 18.5, String(j + 1), act || done ? "paper" : "faint", { anchor: "middle", bold: true, size: 11 });
        const lines = []; STAGES[j][0].split(" ").forEach((w) => { if (lines.length && (lines[lines.length - 1] + " " + w).length <= 11) lines[lines.length - 1] += " " + w; else lines.push(w); });
        lines.forEach((ln, li) => V.text(x + 36, y + 18 + li * 16, ln, act ? "blue" : "ink", { bold: true, size: 12 }));
        if (j < 7) { const [a, b] = pos(j), [c, d] = pos(j + 1); if (j === 3) V.arrow(a + 62, b + 78, c + 62, d - 4, "faint"); else if (j < 3) V.arrow(a + 128, b + 37, c - 4, d + 37, "faint"); else V.arrow(a - 4, b + 37, c + 128, d + 37, "faint"); }
      }
      V.path("M 40 257 C 6 257, 6 44, 60 44 L 252 44 L 252 64", "orange", 2, { "stroke-dasharray": "6 5", opacity: i === 7 ? 1 : 0.35 });
      V.text(20, 336, "monitoring feeds new data back into the loop", "orange", { size: 11, opacity: i === 7 ? 1 : 0.5 });
      const [x, y] = pos(i), [nx, ny] = pos(Math.min(7, i + 1)), t = ease(((k % 12) + f) / 12);
      V.circle(lerp(x + 62, i < 7 ? nx + 62 : x + 62, t > 0.8 ? (t - 0.8) * 5 : 0), lerp(y + 60, i < 7 ? ny + 60 : y + 60, t > 0.8 ? (t - 0.8) * 5 : 0), 6, "orange");
    },
  });

  // ======================================================== 7. Linear regression
  R({
    id: "ml-linear-regression", svg: true, group: "Machine Learning", title: "Linear regression: the line with the smallest squared errors",
    link: ML + "02_Supervised_Learning/01_Linear_Regression/", steps: 80, rate: 8, seed: 12, featured: true,
    hint: "drag a point, or click empty space to add one; hover to predict",
    params: [
      { id: "lr", label: "learning rate", min: 0.05, max: 1.3, step: 0.05, value: 0.5, fmt: (v) => (+v).toFixed(2) },
      { id: "sq", label: "show squared errors", min: 0, max: 1, value: 0, fmt: (v) => (v ? "on" : "off") },
    ],
    phases: [
      { name: "Learning", text: "The <b>red lines</b> are the errors (residuals): actual minus predicted. Gradient descent tilts and shifts the line to make the <b>mean of their squares</b> smaller at every step." },
      { name: "Best line found", text: "The loss is within 1% of the best possible line (dashed, found by least squares in one step). Drag a point far away: one outlier pulls the whole line because its error is squared." },
      { name: "Overshooting", text: "The learning rate is too large: each step jumps past the minimum and the loss grows. Lower the learning rate." },
    ],
    init(S, r) { S.data = Array.from({ length: 14 }, () => { const x = 0.5 + r() * 9; return [x, clamp(1.5 + 0.65 * x + r.normal() * 0.9, 0.2, 9.8)]; }); S.hover = null; },
    compute(S) {
      const X = S.data.map(([x]) => [1, x / 10]), y = S.data.map((q) => q[1] / 10);
      S.best = ml.lstsq(X, y); const bl = ml.mean(X.map((x, i) => (ml.dot(S.best, x) - y[i]) ** 2)) * 100; S.bestLoss = bl;
      let w = [0, 0]; S.hist = [];
      for (let t = 0; t < this.steps; t++) {
        const e = X.map((x, i) => ml.dot(w, x) - y[i]), L = ml.mean(e.map((v) => v * v)) * 100; S.hist.push({ w: w.slice(), L });
        const g = [0, 1].map((j) => 2 * ml.mean(e.map((v, i) => v * X[i][j]))); w = w.map((v, j) => v - S.params.lr * g[j]);
        if (!w.every(isFinite) || Math.abs(w[0]) > 1e8) w = [NaN, NaN];
      }
    },
    yhat(w, x) { return 10 * (w[0] + w[1] * x / 10); },
    phase(S, k) { const L = S.hist[k].L; if (!isFinite(L) || L > S.hist[0].L * 1.05) return 2; return L <= S.bestLoss * 1.01 + 1e-9 ? 1 : 0; },
    pointer(S, x, y, t) {
      const P = this.P; if (!P || !P.has(x, y)) { S.hover = null; return t === "hover"; }
      if (t === "hover") { S.hover = P.ux(x); return true; }
      if (t === "down") { const i = S.data.findIndex(([a, b]) => Math.hypot(P.X(a) - x, P.Y(b) - y) < 12); if (i >= 0) S.drag = i; else { S.data.push([P.ux(x), P.uy(y)]); S.drag = S.data.length - 1; } return "compute"; }
      if (t === "drag" && S.drag != null) { S.data[S.drag] = [clamp(P.ux(x), 0, 10), clamp(P.uy(y), 0, 10)]; return "compute"; }
      if (t === "up") S.drag = null; return false;
    },
    readouts(S, k) {
      const h = S.hist[k], ok = isFinite(h.L);
      return [["step", k], ["slope", ok ? (h.w[1]).toFixed(3) : "blew up"], ["intercept", ok ? (h.w[0] * 10).toFixed(2) : "-"], ["MSE now", ok ? fmt(h.L, 3) : "blew up"], ["best possible MSE", S.bestLoss.toFixed(3)],
        ["prediction at hover", S.hover != null && ok ? `x=${S.hover.toFixed(1)} → ${this.yhat(h.w, S.hover).toFixed(2)}` : "hover the plot"]];
    },
    draw(V, S, k) {
      const P = this.P = V.plot({ x: 44, y: 14, w: 380, h: 306, xr: [0, 10], yr: [0, 10] }).axes({ xt: [0, 2, 4, 6, 8, 10], yt: [0, 5, 10], xl: "x (feature)", yl: "y (target)" });
      const h = S.hist[k], ok = isFinite(h.L);
      V.line(P.X(0), P.cy(this.yhat(S.best, 0)), P.X(10), P.cy(this.yhat(S.best, 10)), "green", 1.5, { "stroke-dasharray": "6 5" });
      if (ok) {
        S.data.forEach(([x, y]) => {
          const yh = this.yhat(h.w, x);
          if (S.params.sq) { const s = Math.abs(P.Y(y) - P.cy(yh)); V.rect(P.X(x), Math.min(P.Y(y), P.cy(yh)), Math.min(s, P.x + P.w - P.X(x)), s, "red", { opacity: 0.12, rx: 0 }); }
          V.line(P.X(x), P.Y(y), P.X(x), P.cy(yh), "red", 2);
        });
        V.line(P.X(0), P.cy(this.yhat(h.w, 0)), P.X(10), P.cy(this.yhat(h.w, 10)), "blue", 3.5);
      }
      S.data.forEach(([x, y]) => V.dot(P.X(x), P.Y(y), 6, "ink"));
      if (S.hover != null && ok) { const yh = this.yhat(h.w, S.hover); V.line(P.X(S.hover), P.Y(0), P.X(S.hover), P.cy(yh), "purple", 1.5, { "stroke-dasharray": "3 3" }); V.dot(P.X(S.hover), P.cy(yh), 7, "purple"); V.label(P.X(S.hover), P.cy(yh) - 18, "ŷ = " + yh.toFixed(2), "purple", { size: 10 }); }
      const fin = S.hist.filter((q) => isFinite(q.L)).map((q) => q.L), top = Math.min(Math.max(...fin), S.hist[0].L * 1.5);
      const L = V.plot({ x: 466, y: 30, w: 160, h: 130, xr: [0, this.steps - 1], yr: [0, top * 1.05] }).axes({ xl: "step", yl: "MSE" });
      V.polyline(S.hist.slice(0, k + 1).map((q, t) => [L.X(t), L.cy(q.L)]), "red", 2);
      V.line(L.x, L.cy(S.bestLoss), L.x + L.w, L.cy(S.bestLoss), "green", 1, { "stroke-dasharray": "4 4" });
      V.text(466, 210, "blue: line being learned", "blue", { size: 11 }); V.text(466, 228, "dashed green: least-squares line", "green", { size: 11 }); V.text(466, 246, "red: errors (residuals)", "red", { size: 11 });
      if (ok) V.text(466, 280, `ŷ = ${(h.w[1]).toFixed(2)}x + ${(h.w[0] * 10).toFixed(2)}`, "ink", { mono: true, size: 13, bold: true });
    },
  });

  // ======================================================== 8. Multiple & polynomial regression
  R({
    id: "ml-poly-regression", svg: true, group: "Machine Learning", title: "Polynomial regression: a straight-line model on curved features",
    link: ML + "02_Supervised_Learning/02_Multiple_and_Polynomial_Regression/", steps: 40, rate: 4, seed: 9,
    params: [{ id: "deg", label: "degree (number of x-power features)", min: 1, max: 9, value: 3 }],
    phases: [
      { name: "Build features", text: "From one input x we make extra columns: x², x³, … Each is a new <b>feature</b>. This is the same as <b>multiple regression</b>: several inputs, one weight each." },
      { name: "Fit the weights", text: "Linear regression then finds one weight per feature (bars on the right). The model is still linear in its weights, but the curve it draws in x can bend. Too many powers and it starts to chase the noise (watch the test R²)." },
    ],
    phase: byK([0, 16]),
    init(S, r) {
      const truth = (x) => 0.3 + 1.2 * x - 1.8 * x ** 3, gen = (n) => Array.from({ length: n }, () => { const x = -1 + 2 * r(); return [x, truth(x) + r.normal() * 0.18]; });
      S.tr = gen(22); S.te = gen(200); S.truth = truth;
    },
    compute(S) {
      const d = S.params.deg; S.w = polyFit(S.tr.map((q) => q[0]), S.tr.map((q) => q[1]), d, 1e-6);
      const r2 = (set) => { const ys = set.map((q) => q[1]), m = ml.mean(ys); return 1 - ml.mean(set.map((q) => (polyEval(S.w, q[0]) - q[1]) ** 2)) / ml.mean(ys.map((v) => (v - m) ** 2)); };
      S.r2tr = r2(S.tr); S.r2te = r2(S.te);
    },
    readouts(S) { return [["features", ["x", "x²", "x³", "x⁴", "x⁵", "x⁶", "x⁷", "x⁸", "x⁹"].slice(0, S.params.deg).join(", ")], ["weights to learn", S.params.deg + 1], ["R² on training data", S.r2tr.toFixed(3)], ["R² on new data", S.r2te.toFixed(3)]]; },
    draw(V, S, k, f) {
      const d = S.params.deg, P = V.plot({ x: 40, y: 16, w: 330, h: 300, xr: [-1, 1], yr: [-1.8, 2] }).axes({ xl: "x", yl: "y" });
      if (k >= 16) P.curve((x) => polyEval(S.w, x), "blue", 3);
      pts(V, P, S.tr.map((q) => [q[0], q[1], 0]), { r: 5 });
      const sup = ["", "", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"], shown = k < 16 ? Math.min(d, Math.floor(k / 16 * (d + 1))) : d;
      V.text(400, 22, "input", "faint", { size: 11 }); V.box(400, 32, 46, 28, "ink"); V.text(423, 46, "x", "ink", { anchor: "middle", bold: true, mono: true });
      const mw = Math.max(...S.w.map(Math.abs));
      for (let i = 0; i <= d; i++) {
        const y = 80 + i * (230 / (d + 1)), on = i <= shown || k >= 16;
        V.arrow(446, 46, 476, y, "faint", 1, { opacity: on ? 0.6 : 0.15 });
        V.box(480, y - 11, 46, 22, on ? "blue" : "faint"); V.text(503, y, i ? "x" + sup[i] : "1", on ? "blue" : "faint", { anchor: "middle", mono: true, bold: true });
        if (k >= 16) { const len = 70 * Math.abs(S.w[i]) / mw; V.rect(S.w[i] >= 0 ? 562 : 562 - len, y - 6, len, 12, S.w[i] >= 0 ? "green" : "red", { rx: 2 }); V.text(632, y, S.w[i].toFixed(2), "faint", { size: 9.5, anchor: "end", mono: true }); }
      }
      V.line(562, 72, 562, 318, "faint", 1); V.text(562, 330, "weights (green +, red −)", "faint", { size: 10, anchor: "middle" });
    },
  });

  // ======================================================== 9. Logistic regression
  R({
    id: "ml-logistic-regression", svg: true, group: "Machine Learning", title: "Logistic regression: a score squashed into a probability",
    link: ML + "02_Supervised_Learning/03_Logistic_Regression/", steps: 60, rate: 8, seed: 6, hint: "hover the plot to see one point's score and probability",
    params: [
      { id: "thr", label: "decision threshold", min: 0.1, max: 0.9, step: 0.05, value: 0.5, fmt: (v) => (+v).toFixed(2) },
      { id: "sep", label: "class overlap", min: 0.06, max: 0.2, step: 0.02, value: 0.12, fmt: (v) => (+v).toFixed(2), reinit: true },
    ],
    phases: [
      { name: "Learning", text: "Each point gets a <b>score</b> z = w·x + b (a weighted sum). The <b>sigmoid</b> squashes z into a probability between 0 and 1 (right). Gradient descent on <b>log loss</b> moves the boundary to make confident correct probabilities." },
      { name: "Trained", text: "The shading shows P(orange). The solid line is where P equals the threshold. Lower the threshold and more points are called orange: you catch more orange points but also make more false alarms." },
    ],
    phase: byK([0, 40]),
    init(S, r) { S.pts = ml.blobs(r, 60, [[0.35, 0.38], [0.65, 0.62]], S.params.sep); S.hover = null; S.hist = ml.logreg(S.pts.map((q) => [1, (q[0] - 0.5) * 4, (q[1] - 0.5) * 4]), S.pts.map((q) => q[2]), { lr: 0.8, steps: 60 }); },
    z(w, x, y) { return w[0] + w[1] * (x - 0.5) * 4 + w[2] * (y - 0.5) * 4; },
    pointer(S, x, y) { const P = this.P; S.hover = P && P.has(x, y) ? [P.ux(x), P.uy(y)] : null; return true; },
    readouts(S, k) {
      const w = S.hist[k], thr = S.params.thr, z = this.z.bind(this);
      const c = ml.confusion(S.pts.map((q) => ml.sigmoid(z(w, q[0], q[1]))), S.pts.map((q) => q[2]), thr), ll = ml.mean(S.pts.map((q) => { const p = clamp(ml.sigmoid(z(w, q[0], q[1])), 1e-9, 1 - 1e-9); return -(q[2] ? Math.log(p) : Math.log(1 - p)); }));
      const h = S.hover ? z(w, S.hover[0], S.hover[1]) : null;
      return [["step", k], ["log loss", ll.toFixed(3)], ["accuracy", ((c.tp + c.tn) / S.pts.length * 100).toFixed(0) + "%"], ["hovered score z", h == null ? "hover a point" : h.toFixed(2)], ["P(orange) there", h == null ? "-" : ml.sigmoid(h).toFixed(3)]];
    },
    draw(V, S, k) {
      const w = S.hist[k], P = this.P = V.plot({ x: 30, y: 14, w: 330, h: 320, xr: [0, 1], yr: [0, 1] }).axes({ xl: "feature 1", yl: "feature 2" });
      P.heat((x, y) => { const p = ml.sigmoid(this.z(w, x, y)); return p >= 0.5 ? ["orange", (p - 0.5) * 0.6] : ["blue", (0.5 - p) * 0.6]; }, 30, 30);
      const thr = S.params.thr, zt = Math.log(thr / (1 - thr));
      if (Math.abs(w[2]) > 1e-6) { const yAt = (x, zz) => 0.5 + (zz - w[0] - w[1] * (x - 0.5) * 4) / (w[2] * 4); [[zt, "ink", 3, null], [Math.log(3), "faint", 1.5, "4 4"], [-Math.log(3), "faint", 1.5, "4 4"]].forEach(([zz, c, lw, da]) => { const a = P.clip(P.X(0), P.Y(yAt(0, zz))), b = P.clip(P.X(1), P.Y(yAt(1, zz))); V.line(a[0], a[1], b[0], b[1], c, lw, { "stroke-dasharray": da }); }); }
      S.pts.forEach((q) => { const p = ml.sigmoid(this.z(w, q[0], q[1])), wrong = (p >= thr ? 1 : 0) !== q[2]; V.dot(P.X(q[0]), P.Y(q[1]), 5, CL[q[2]]); if (wrong) V.circle(P.X(q[0]), P.Y(q[1]), 9, "red", { ring: true, w: 1.5 }); });
      // sigmoid panel
      const G = V.plot({ x: 410, y: 30, w: 210, h: 170, xr: [-8, 8], yr: [0, 1] }).axes({ xt: [-8, 0, 8], yt: [0, 0.5, 1], xl: "score z = w·x + b", yl: "probability" });
      G.curve(ml.sigmoid, "purple", 3);
      V.line(G.x, G.Y(thr), G.x + G.w, G.Y(thr), "ink", 1, { "stroke-dasharray": "4 4" }); V.text(G.x + G.w, G.Y(thr) - 8, "threshold", "faint", { size: 10, anchor: "end" });
      S.pts.forEach((q) => { const z = clamp(this.z(w, q[0], q[1]), -8, 8); V.dot(G.X(z), G.Y(ml.sigmoid(z)), 3, CL[q[2]], { opacity: 0.7 }); });
      if (S.hover) { const z = this.z(w, S.hover[0], S.hover[1]), zc = clamp(z, -8, 8); V.circle(P.X(S.hover[0]), P.Y(S.hover[1]), 7, "purple", { ring: true, w: 2.5 }); V.line(G.X(zc), G.Y(0), G.X(zc), G.Y(ml.sigmoid(zc)), "purple", 1.5); V.dot(G.X(zc), G.Y(ml.sigmoid(zc)), 7, "purple"); }
      V.text(410, 250, "red ring = misclassified at this threshold", "red", { size: 11 });
      V.text(410, 270, "dashed lines: P = 0.25 and P = 0.75", "faint", { size: 11 });
      V.text(410, 300, `p = σ(${w[1].toFixed(1)}·x₁ + ${w[2].toFixed(1)}·x₂ + …)`, "ink", { mono: true, size: 11 });
    },
  });

  // ======================================================== 10. k-NN
  R({
    id: "ml-knn", svg: true, group: "Machine Learning", title: "k-nearest neighbours: ask the closest examples",
    link: ML + "02_Supervised_Learning/04_K_Nearest_Neighbours/", steps: 40, rate: 4, seed: 5, hint: "drag the purple query point",
    params: [{ id: "k", label: "k (neighbours that vote)", min: 1, max: 21, step: 2, value: 5 }, { id: "map", label: "show decision map", min: 0, max: 1, value: 1, fmt: (v) => (v ? "on" : "off") }],
    phases: [
      { name: "Measure distances", text: "For the query point, measure the straight-line distance to every training example. There is no training step: k-NN just <b>stores</b> the data." },
      { name: "Vote", text: "The <b>k</b> closest examples vote (lines). The majority class wins. The circle reaches the k-th closest point. Small k gives a jagged map that follows single points; large k gives a smoother one." },
    ],
    phase: byK([0, 14]),
    init(S, r) { S.pts = ml.blobs(r, 50, [[0.36, 0.4], [0.64, 0.6]], 0.15); S.q = [0.5, 0.52]; },
    vote(S, p) { const near = S.pts.map((q, i) => [ml.d2(p, q), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, S.params.k), ones = near.filter(([, i]) => S.pts[i][2]).length; return { near, ones, pred: ones * 2 > S.params.k ? 1 : 0 }; },
    pointer(S, x, y, t) { const P = this.P; if ((t === "down" || t === "drag") && P && P.has(x, y)) { S.q = [P.ux(x), P.uy(y)]; return true; } return false; },
    readouts(S) { const v = this.vote(S, S.q); return [["k", S.params.k], ["votes blue : orange", `${S.params.k - v.ones} : ${v.ones}`], ["prediction", v.pred ? "orange" : "blue"], ["distance to k-th neighbour", Math.sqrt(v.near[v.near.length - 1][0]).toFixed(3)]]; },
    draw(V, S, k, f) {
      const P = this.P = V.plot({ x: 30, y: 14, w: 330, h: 320, xr: [0, 1], yr: [0, 1] }).axes({ xl: "feature 1", yl: "feature 2" });
      if (S.params.map) P.heat((x, y) => (this.vote(S, [x, y]).pred ? "orange" : "blue"), 33, 32, 0.16);
      const v = this.vote(S, S.q), qx = P.X(S.q[0]), qy = P.Y(S.q[1]);
      if (k < 14) S.pts.forEach((q) => V.line(qx, qy, P.X(q[0]), P.Y(q[1]), "faint", 0.8, { opacity: 0.4 * (1 - Math.abs((k + f) / 7 - 1)) + 0.1 }));
      else { const rad = Math.sqrt(v.near[v.near.length - 1][0]) * P.w; V.circle(qx, qy, rad, "purple", { ring: true, w: 1.5, "stroke-dasharray": "5 4" }); v.near.forEach(([, i]) => V.line(qx, qy, P.X(S.pts[i][0]), P.Y(S.pts[i][1]), CL[S.pts[i][2]], 2)); }
      S.pts.forEach((q, i) => V.dot(P.X(q[0]), P.Y(q[1]), v.near.some(([, j]) => j === i) && k >= 14 ? 7 : 5, CL[q[2]]));
      V.dot(qx, qy, 9, "purple"); V.text(qx + 12, qy - 10, "?", "purple", { bold: true, size: 14 });
      // vote bars
      V.text(410, 40, "the vote", "ink", { bold: true, size: 13 });
      const kk = S.params.k, b = kk - v.ones;
      V.rect(410, 60, 200 * b / kk, 26, "blue"); V.rect(410 + 200 * b / kk, 60, 200 * v.ones / kk, 26, "orange");
      V.text(410, 100, b + " blue", "blue", { bold: true, size: 12 }); V.text(610, 100, v.ones + " orange", "orange", { bold: true, size: 12, anchor: "end" });
      V.label(510, 126, "prediction: " + (v.pred ? "orange" : "blue"), v.pred ? "orange" : "blue", { bold: true, size: 12 });
      V.text(410, 158, "nearest neighbours (distance)", "faint", { size: 11 });
      v.near.slice(0, 8).forEach(([d2v, i], j) => { V.dot(418, 178 + j * 19, 5, CL[S.pts[i][2]]); V.text(430, 178 + j * 19, Math.sqrt(d2v).toFixed(3), "ink", { mono: true, size: 11 }); });
      if (kk > 8) V.text(430, 178 + 8 * 19, `… and ${kk - 8} more`, "faint", { size: 11 });
    },
  });

  // ======================================================== 11. Naive Bayes
  const gpdf = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));
  R({
    id: "ml-naive-bayes", svg: true, group: "Machine Learning", title: "Naive Bayes: prior × likelihoods, one feature at a time",
    link: ML + "02_Supervised_Learning/05_Naive_Bayes/", steps: 48, rate: 3, seed: 3,
    params: [
      { id: "x1", label: "new email: links", min: 0, max: 10, step: 0.5, value: 6 },
      { id: "x2", label: "new email: % CAPITALS", min: 0, max: 60, step: 2, value: 18 },
      { id: "prior", label: "P(spam) before reading", min: 0.05, max: 0.95, step: 0.05, value: 0.3, fmt: (v) => (+v).toFixed(2) },
    ],
    phases: [
      { name: "Start with the prior", text: "Before reading the email we only know how common spam is: the <b>prior</b>." },
      { name: "× likelihood of feature 1", text: "How typical is this number of links for spam, and for normal mail? Each class's training emails define a bell curve. Multiply the prior by the height of that curve." },
      { name: "× likelihood of feature 2", text: "Do the same for the share of capital letters. <b>Naive</b> means we multiply as if the features were independent, which is rarely exactly true but works surprisingly well." },
      { name: "Normalise", text: "Divide both products by their sum, so they add up to 1. That is P(spam | email)." },
    ],
    phase: (S, k) => Math.floor(k / 12),
    init(S, r) {
      const ham = Array.from({ length: 80 }, () => [clamp(2 + r.normal() * 1.4, 0, 10), clamp(8 + r.normal() * 5, 0, 60)]), spam = Array.from({ length: 80 }, () => [clamp(6 + r.normal() * 2, 0, 10), clamp(28 + r.normal() * 12, 0, 60)]);
      const fit = (a) => [ml.mean(a), ml.std(a)]; S.fit = [[fit(ham.map((q) => q[0])), fit(ham.map((q) => q[1]))], [fit(spam.map((q) => q[0])), fit(spam.map((q) => q[1]))]];
    },
    calc(S) {
      const pr = [1 - S.params.prior, S.params.prior], l1 = [0, 1].map((c) => gpdf(S.params.x1, ...S.fit[c][0])), l2 = [0, 1].map((c) => gpdf(S.params.x2, ...S.fit[c][1]));
      const p1 = pr.map((v, c) => v * l1[c]), p2 = p1.map((v, c) => v * l2[c]), z = p2[0] + p2[1]; return { pr, l1, l2, p1, p2, post: p2.map((v) => v / z) };
    },
    readouts(S) { const c = this.calc(S); return [["P(links | normal), P(links | spam)", `${fmt(c.l1[0], 3)}, ${fmt(c.l1[1], 3)}`], ["P(caps | normal), P(caps | spam)", `${fmt(c.l2[0], 4)}, ${fmt(c.l2[1], 4)}`], ["P(spam | email)", c.post[1].toFixed(3)], ["verdict", c.post[1] > 0.5 ? "spam" : "normal"]]; },
    draw(V, S, k) {
      const st = Math.floor(k / 12), c = this.calc(S);
      const bell = (y, j, xr, xv, lab) => {
        const P = V.plot({ x: 30, y, w: 300, h: 120, xr, yr: [0, Math.max(...[0, 1].map((cc) => gpdf(S.fit[cc][j][0], ...S.fit[cc][j]))) * 1.1] }).axes({ xt: [xr[0], xr[1]], xl: lab });
        [0, 1].forEach((cc) => P.curve((x) => gpdf(x, ...S.fit[cc][j]), CL[cc], 2.5));
        V.line(P.X(xv), P.y, P.X(xv), P.y + P.h, "purple", 2); [0, 1].forEach((cc) => V.dot(P.X(xv), P.cy(gpdf(xv, ...S.fit[cc][j])), 5, CL[cc]));
        return P;
      };
      bell(16, 0, [0, 10], S.params.x1, "links in the email"); bell(186, 1, [0, 60], S.params.x2, "% capital letters");
      V.text(322, 30, "normal", "blue", { bold: true, size: 11, anchor: "end" }); V.text(322, 46, "spam", "orange", { bold: true, size: 11, anchor: "end" });
      // multiplication chain
      const rows = [["prior", c.pr], ["× P(links | class)", c.p1], ["× P(caps | class)", c.p2], ["normalised", c.post]];
      V.text(370, 22, "class:  normal  vs  spam", "faint", { size: 11 });
      rows.forEach(([lab, v], i) => {
        const y = 52 + i * 72, on = i <= st, s = v[0] + v[1];
        V.text(370, y, lab, on ? "ink" : "faint", { bold: true, size: 12 });
        if (!on) return;
        V.rect(370, y + 12, 250 * v[0] / s, 22, "blue", { rx: 4 }); V.rect(370 + 250 * v[0] / s, y + 12, 250 * v[1] / s, 22, "orange", { rx: 4 });
        V.text(374, y + 23, i === 3 ? (v[0] * 100).toFixed(0) + "%" : fmt(v[0], 4), "paper", { size: 10, bold: true, mono: true });
        V.text(616, y + 23, i === 3 ? (v[1] * 100).toFixed(0) + "%" : fmt(v[1], 4), "paper", { size: 10, bold: true, mono: true, anchor: "end" });
      });
      V.text(370, 340, "bar widths show the share of each class at that stage", "faint", { size: 10 });
    },
  });

  // ======================================================== 12. SVM
  R({
    id: "ml-svm", svg: true, group: "Machine Learning", title: "Support vector machine: the widest street between classes",
    link: ML + "02_Supervised_Learning/06_Support_Vector_Machines/", steps: 60, rate: 8, seed: 7, hint: "click to add an orange point",
    params: [{ id: "C", label: "C (penalty for points inside the street)", min: 0, max: 6, value: 3, fmt: (v) => [0.01, 0.03, 0.1, 0.3, 1, 3, 10][v] }],
    phases: [
      { name: "Training", text: "The SVM looks for a boundary (solid) with the widest empty <b>street</b> (shaded) around it. Each step lowers <code>½‖w‖² + C·Σ hinge</code>: a wide street, but a penalty for every point inside it or on the wrong side." },
      { name: "Trained", text: "Ringed points are <b>support vectors</b>: the points on or inside the street. Only they decide where the boundary sits. Small C allows a wide street with many points inside; large C narrows the street to push points out." },
    ],
    phase: byK([0, 45]),
    init(S, r) { S.pts = ml.blobs(r, 40, [[0.33, 0.36], [0.67, 0.64]], 0.11); },
    compute(S) {
      const C = [0.01, 0.03, 0.1, 0.3, 1, 3, 10][S.params.C], X = S.pts.map((q) => [(q[0] - 0.5) * 4, (q[1] - 0.5) * 4]), y = S.pts.map((q) => (q[2] ? 1 : -1)), n = X.length;
      let w = [0, 0], b = 0; S.hist = [];
      for (let t = 1; t <= this.steps * 25; t++) {
        const eta = 0.6 / Math.sqrt(t), g = [w[0], w[1]]; let gb = 0;
        X.forEach((x, i) => { if (y[i] * (w[0] * x[0] + w[1] * x[1] + b) < 1) { g[0] -= C * y[i] * x[0]; g[1] -= C * y[i] * x[1]; gb -= C * y[i]; } });
        w = [w[0] - eta * g[0] / Math.max(1, C * n / 10), w[1] - eta * g[1] / Math.max(1, C * n / 10)]; b -= eta * gb / Math.max(1, C * n / 10);
        if (t % 25 === 0) S.hist.push({ w: w.slice(), b });
      }
      S.X = X; S.y = y;
    },
    m(h, q) { return h.w[0] * (q[0] - 0.5) * 4 + h.w[1] * (q[1] - 0.5) * 4 + h.b; },
    pointer(S, x, y, t) { const P = this.P; if (t === "down" && P && P.has(x, y)) { S.pts.push([P.ux(x), P.uy(y), 1]); return "compute"; } return false; },
    readouts(S, k) {
      const h = S.hist[k], nw = Math.hypot(...h.w), sv = S.pts.filter((q) => (q[2] ? 1 : -1) * this.m(h, q) <= 1 + 1e-6).length, wrong = S.pts.filter((q) => (q[2] ? 1 : -1) * this.m(h, q) < 0).length;
      return [["C", [0.01, 0.03, 0.1, 0.3, 1, 3, 10][S.params.C]], ["street width (2 / ‖w‖)", nw > 1e-9 ? (2 / nw / 4).toFixed(3) : "∞"], ["support vectors", sv], ["on the wrong side", wrong]];
    },
    draw(V, S, k) {
      const h = S.hist[k], P = this.P = V.plot({ x: 30, y: 14, w: 330, h: 320, xr: [0, 1], yr: [0, 1] }).axes({ xl: "feature 1", yl: "feature 2" });
      P.heat((x, y) => { const m = this.m(h, [x, y]); return Math.abs(m) < 1 ? ["purple", 0.13] : m > 0 ? ["orange", 0.07] : ["blue", 0.07]; }, 40, 40);
      if (Math.abs(h.w[1]) > 1e-9) [[0, "ink", 3, null], [1, "purple", 1.5, "6 4"], [-1, "purple", 1.5, "6 4"]].forEach(([m, c, lw, da]) => { const yAt = (x) => 0.5 + (m - h.b - h.w[0] * (x - 0.5) * 4) / (h.w[1] * 4); const a = P.clip(P.X(0), P.Y(yAt(0))), b = P.clip(P.X(1), P.Y(yAt(1))); V.line(a[0], a[1], b[0], b[1], c, lw, { "stroke-dasharray": da }); });
      S.pts.forEach((q) => { const mm = (q[2] ? 1 : -1) * this.m(h, q); V.dot(P.X(q[0]), P.Y(q[1]), 5, CL[q[2]]); if (mm <= 1 + 1e-6) V.circle(P.X(q[0]), P.Y(q[1]), 9, mm < 0 ? "red" : "ink", { ring: true, w: 1.8 }); });
      V.text(400, 40, "What the SVM balances", "ink", { bold: true, size: 13 });
      const nw = Math.hypot(...h.w), hinge = S.pts.reduce((s, q) => s + Math.max(0, 1 - (q[2] ? 1 : -1) * this.m(h, q)), 0), C = [0.01, 0.03, 0.1, 0.3, 1, 3, 10][S.params.C];
      V.text(400, 72, "½‖w‖²  (small = wide street)", "purple", { size: 11 }); V.meter(400, 82, 150, Math.min(1, 0.5 * nw * nw / 20), "purple", (0.5 * nw * nw).toFixed(2));
      V.text(400, 118, "C · Σ hinge  (points inside the street)", "red", { size: 11 }); V.meter(400, 128, 150, Math.min(1, C * hinge / 20), "red", (C * hinge).toFixed(2));
      V.text(400, 180, "ringed = support vector", "ink", { size: 11 }); V.text(400, 198, "red ring = wrong side of the line", "red", { size: 11 });
      V.text(400, 230, "dashed purple: edges of the street", "purple", { size: 11 });
    },
  });

  // ======================================================== 13. Decision tree
  R({
    id: "ml-decision-tree", svg: true, group: "Machine Learning", title: "Decision tree: a flowchart of yes/no questions",
    link: ML + "02_Supervised_Learning/07_Decision_Trees/", steps: 64, rate: 4, seed: 11, featured: true, hint: "hover the map to follow a point down the tree",
    params: [{ id: "depth", label: "max depth", min: 1, max: 4, value: 3 }],
    phases: [
      { name: "Root question", text: "The tree asks the single question that best separates the classes: the split with the biggest drop in <b>Gini impurity</b> (how mixed a group is: 0 = pure)." },
      { name: "Grow", text: "Each group is split again with its own best question. Every split is a straight cut on one feature, so the map becomes rectangles." },
      { name: "Predict", text: "A new point falls down the tree, answering one question per level, and takes the majority class of its leaf. Hover the map to see the path. Deeper trees fit the training data better but can memorise noise." },
    ],
    init(S, r) {
      S.pts = Array.from({ length: 70 }, () => { const x = r(), y = r(); let c = (x > 0.45 && y > 0.35) || (x < 0.2 && y > 0.7) ? 1 : 0; if (r() < 0.08) c = 1 - c; return [x, y, c]; });
      S.hover = null;
    },
    compute(S) { S.tree = ml.tree(S.pts, { maxDepth: S.params.depth }); },
    upto(S, k) { const n = S.tree.splits; return k >= 56 ? n : Math.min(n, Math.floor(k / 56 * (n + 1))); },
    phase(S, k) { return k >= 56 ? 2 : this.upto(S, k) <= 1 ? 0 : 1; },
    pointer(S, x, y) { const P = this.P; S.hover = P && P.has(x, y) ? [P.ux(x), P.uy(y)] : null; return true; },
    readouts(S, k) {
      const up = this.upto(S, k), acc = S.pts.filter((q) => ml.leaf(S.tree, q, up).pop().pred === q[2]).length / S.pts.length;
      const path = S.hover ? ml.leaf(S.tree, S.hover, up) : null;
      return [["splits shown", `${up} of ${S.tree.splits}`], ["training accuracy", (acc * 100).toFixed(0) + "%"], ["root Gini", S.tree.root.gini.toFixed(3)], ["hovered point →", path ? (path[path.length - 1].pred ? "orange" : "blue") + ` (depth ${path.length - 1})` : "hover the map"]];
    },
    draw(V, S, k) {
      const up = this.upto(S, k), P = this.P = V.plot({ x: 20, y: 14, w: 250, h: 320, xr: [0, 1], yr: [0, 1] }).axes({ xl: "feature x", yl: "feature y" });
      const leaves = []; const walk = (nd) => { if (nd.order < up && nd.L) { walk(nd.L); walk(nd.R); } else leaves.push(nd); }; walk(S.tree.root);
      leaves.forEach((nd) => { const [x0, x1, y0, y1] = nd.box; V.rect(P.X(x0), P.Y(y1), P.X(x1) - P.X(x0), P.Y(y0) - P.Y(y1), CL[nd.pred], { opacity: 0.14, rx: 0 }); });
      S.tree.nodes.forEach((nd) => { if (nd.order < up && nd.L) { const [x0, x1, y0, y1] = nd.box; if (nd.f === 0) V.line(P.X(nd.t), P.Y(y0), P.X(nd.t), P.Y(y1), "ink", 2); else V.line(P.X(x0), P.Y(nd.t), P.X(x1), P.Y(nd.t), "ink", 2); } });
      pts(V, P, S.pts, { r: 4 });
      const path = S.hover ? ml.leaf(S.tree, S.hover, up) : null;
      if (S.hover) V.dot(P.X(S.hover[0]), P.Y(S.hover[1]), 7, "purple");
      // tree diagram: x by in-order position of visible nodes, y by depth
      const vis = [], lv = []; const order = (nd) => { vis.push(nd); if (nd.order < up && nd.L) { order(nd.L); order(nd.R); } else lv.push(nd); }; order(S.tree.root);
      const X0 = 290, W = 340, dx = W / lv.length, maxD = Math.max(...vis.map((n) => n.depth)), dy = Math.min(78, 280 / Math.max(1, maxD)), pos = new Map();
      const place = (nd) => { if (nd.order < up && nd.L) { const a = place(nd.L), b = place(nd.R); pos.set(nd, [(a + b) / 2, 34 + nd.depth * dy]); return (a + b) / 2; } const x = X0 + dx * (lv.indexOf(nd) + 0.5); pos.set(nd, [x, 34 + nd.depth * dy]); return x; }; place(S.tree.root);
      vis.forEach((nd) => { if (nd.order < up && nd.L) { const [x, y] = pos.get(nd); [nd.L, nd.R].forEach((ch, j) => { const [cx, cy] = pos.get(ch), on = path && path.includes(nd) && path.includes(ch); V.line(x, y + 12, cx, cy - 12, on ? "purple" : "faint", on ? 3 : 1.5); V.text((x + cx) / 2 + (j ? 6 : -6), (y + cy) / 2, j ? "no" : "yes", "faint", { size: 9, anchor: j ? "start" : "end" }); }); } });
      vis.forEach((nd) => {
        const [x, y] = pos.get(nd), inner = nd.order < up && nd.L, on = path && path.includes(nd), bw = inner ? Math.min(66, dx * 1.75) : Math.min(56, dx - 6);
        if (inner) { V.box(x - bw / 2, y - 12, bw, 24, on ? "purple" : "ink", { w: on ? 2.5 : 1.5, rx: 6 }); V.text(x, y, `${"xy"[nd.f]}<${nd.t.toFixed(2)}`, on ? "purple" : "ink", { anchor: "middle", size: bw < 60 ? 9 : 10.5, mono: true, bold: true }); }
        else { const n = nd.counts[0] + nd.counts[1]; V.rect(x - bw / 2, y - 10, bw * nd.counts[0] / n, 20, "blue", { rx: 0, opacity: on ? 1 : 0.85 }); V.rect(x - bw / 2 + bw * nd.counts[0] / n, y - 10, bw * nd.counts[1] / n, 20, "orange", { rx: 0, opacity: on ? 1 : 0.85 }); if (on) V.rect(x - bw / 2 - 2, y - 12, bw + 4, 24, "purple", { outline: true, "stroke-width": 2.5 }); V.text(x, y + 22, nd.counts.join(":"), "faint", { anchor: "middle", size: 9, mono: true }); }
      });
      V.text(X0, 354, "leaves: bar = class mix (blue : orange)", "faint", { size: 10 });
    },
  });
})();
