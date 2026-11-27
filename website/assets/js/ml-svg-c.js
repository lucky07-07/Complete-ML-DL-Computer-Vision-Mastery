/* Machine Learning visuals, part C: feature engineering, model evaluation, hyperparameter tuning,
 * regularisation and optimisation, interpretability. Every number on screen is computed here. */
(function () {
  "use strict";
  const R = window.ASCII.register, { ml, clamp, lerp, ease, fmt } = window.VIZ;
  const ML = "02_Machine_Learning/";
  const CL = ["blue", "orange", "purple", "green", "red"];
  const byK = (cuts) => (S, k) => { let p = 0; cuts.forEach((c, i) => { if (k >= c) p = i; }); return p; };
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const sum = (a) => a.reduce((s, v) => s + v, 0);
  const r2 = (y, p) => { const m = ml.mean(y); return 1 - sum(y.map((v, i) => (v - p[i]) ** 2)) / sum(y.map((v) => (v - m) ** 2)); };
  const corr = (a, b) => { const ma = ml.mean(a), mb = ml.mean(b); let s = 0, sa = 0, sb = 0; a.forEach((v, i) => { s += (v - ma) * (b[i] - mb); sa += (v - ma) ** 2; sb += (b[i] - mb) ** 2; }); return s / Math.sqrt(sa * sb || 1e-12); };
  const fitLin = (X, y, lam = 1e-8) => ml.lstsq(X.map((r) => [1, ...r]), y, lam);
  const predLin = (w, x) => ml.dot(w, [1, ...x]);
  // small gradient-boosted regression trees, used by the interpretability scenes
  const gbFit = (X, y, { trees = 40, lr = 0.2, depth = 3 } = {}) => {
    const f0 = ml.mean(y); let F = y.map(() => f0); const ts = [];
    for (let m = 0; m < trees; m++) { const t = ml.rtree(X.map((x, i) => [...x, y[i] - F[i]]), { maxDepth: depth }); ts.push(t); F = F.map((v, i) => v + lr * ml.rpredict(t, X[i])); }
    return (x) => ts.reduce((s, t) => s + lr * ml.rpredict(t, x), f0);
  };

  // ======================================================== FEATURE ENGINEERING 1. Scaling
  const SCALERS = ["none", "min-max", "standard", "robust"];
  R({
    id: "ml-scaling", svg: true, group: "Machine Learning", title: "Feature scaling: why distances need features on the same scale",
    link: ML + "05_Feature_Engineering/01_Feature_Scaling/", steps: 50, rate: 5, seed: 14,
    params: [{ id: "sc", label: "scaler", min: 0, max: 3, step: 1, value: 2, fmt: (v) => SCALERS[v] }, { id: "out", label: "add one income outlier", min: 0, max: 1, value: 0, fmt: (v) => (v ? "yes" : "no") }],
    phases: [
      { name: "Raw units, drawn to scale", text: "Income runs from ₹2 lakh to ₹12 lakh; age from 20 to 65. Drawn <b>to scale</b> (one unit = one unit), age is a thin sliver: any distance is almost pure income." },
      { name: "Rescale", text: "Scaling puts every feature on a similar range. <b>Min-max</b> maps to 0..1. <b>Standard</b> subtracts the mean and divides by the standard deviation. <b>Robust</b> uses the median and the middle 50% (IQR), so one extreme value cannot squash everyone else." },
      { name: "Neighbours change", text: "The 5 nearest neighbours of the purple query person, before (left) and after scaling (right). In raw units they are just people with similar incomes; after scaling, age counts too. The k-NN test accuracy shows what that does." },
    ],
    phase: byK([0, 15, 32]),
    init(S, r) {
      const gen = (n) => Array.from({ length: n }, () => { const age = 20 + 45 * r(), inc = 200 + 1000 * r(); return [inc, age, age + r.normal() * 6 > 42 ? 1 : 0]; });
      S.pts = gen(60); S.test = gen(300); if (S.params.out) S.pts.push([6000, 40, 0]);
      S.q = [700, 48];
      const col = (j) => S.pts.map((p) => p[j]), sorted = (a) => a.slice().sort((x, y) => x - y), q = (a, f) => sorted(a)[Math.floor(f * (a.length - 1))];
      const st = [0, 1].map((j) => { const a = col(j); return { mn: Math.min(...a), mx: Math.max(...a), mu: ml.mean(a), sd: ml.std(a), med: q(a, 0.5), iqr: q(a, 0.75) - q(a, 0.25) }; });
      S.st = st;
      S.tf = (p) => [0, 1].map((j) => { const s = st[j], v = p[j]; return [v, (v - s.mn) / (s.mx - s.mn), (v - s.mu) / s.sd, (v - s.med) / s.iqr][S.params.sc]; });
      const knn = (tf, p) => { const z = tf(p); const nn = S.pts.map((t, i) => [ml.d2(z, tf(t)), i]).sort((a, b) => a[0] - b[0]).slice(0, 5); return nn.map((v) => v[1]); };
      S.nnRaw = knn((p) => [p[0], p[1]], S.q); S.nnSc = knn(S.tf, S.q);
      const acc = (tf) => ml.mean(S.test.map((t) => { const nn = knn(tf, t); return +((nn.filter((i) => S.pts[i][2]).length >= 3 ? 1 : 0) === t[2]); }));
      S.accRaw = acc((p) => [p[0], p[1]]); S.accSc = acc(S.tf);
    },
    readouts(S) {
      const z = S.pts.map(S.tf), m = [0, 1].map((j) => ml.mean(z.map((v) => v[j]))), s = [0, 1].map((j) => ml.std(z.map((v) => v[j])));
      const z0 = (v) => fmt(Math.abs(v) < 1e-9 ? 0 : v);
      return [["scaler", SCALERS[S.params.sc]], ["income after: mean / std", `${z0(m[0])} / ${z0(s[0])}`], ["age after: mean / std", `${z0(m[1])} / ${z0(s[1])}`], ["k-NN test accuracy, raw", pct(S.accRaw)], ["k-NN test accuracy, scaled", pct(S.accSc)]];
    },
    draw(V, S, k, f) {
      const raw = (p) => [p[0], p[1]];
      const panel = (x0, title, map, nn, t) => {
        const pts = S.pts.map(map), qq = map(S.q);
        const xs = pts.map((p) => p[0]).concat(qq[0]), ys = pts.map((p) => p[1]).concat(qq[1]);
        const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 1.08;
        const cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2;
        const P = V.plot({ x: x0, y: 30, w: 270, h: 270, xr: [cx - span / 2, cx + span / 2], yr: [cy - span / 2, cy + span / 2] }).axes({ xl: "income", yl: "age", grid: false });
        V.text(x0 + 135, 14, title, "ink", { bold: true, size: 12, anchor: "middle" });
        if (nn) nn.forEach((i) => V.line(P.X(qq[0]), P.Y(qq[1]), P.X(pts[i][0]), P.Y(pts[i][1]), "purple", 1.8));
        pts.forEach((p, i) => V.dot(P.X(p[0]), P.Y(p[1]), nn && nn.includes(i) ? 5.5 : 3.6, CL[S.pts[i][2]]));
        V.dot(P.X(qq[0]), P.Y(qq[1]), 7, "purple");
        return P;
      };
      const t = k < 15 ? 0 : ease(clamp((k - 15 + f) / 14, 0, 1));
      // the right panel morphs from raw-to-scale into the scaled space (normalised so the morph is visible)
      const rawN = (p) => [(p[0] - S.st[0].mn) / (S.st[0].mx - S.st[0].mn), ((p[1] - S.st[1].mn) / (S.st[0].mx - S.st[0].mn))];
      const scN = (p) => S.tf(p);
      const zs = S.pts.map(scN), sx = [Math.min(...zs.map((z) => z[0])), Math.max(...zs.map((z) => z[0]))], sy = [Math.min(...zs.map((z) => z[1])), Math.max(...zs.map((z) => z[1]))];
      const norm = (z) => [(z[0] - sx[0]) / (sx[1] - sx[0] || 1), (z[1] - sy[0]) / (sx[1] - sx[0] || 1)];
      const morph = (p) => { const a = rawN(p), b = norm(scN(p)); return [lerp(a[0], b[0], t), lerp(a[1], b[1], t)]; };
      panel(40, "before: raw units, to scale", raw, k >= 32 ? S.nnRaw : null);
      panel(355, k < 15 ? "after scaling" : `after scaling (${SCALERS[S.params.sc]})`, morph, k >= 32 ? S.nnSc : null);
      V.text(320, 344, "purple = query person, lines = its 5 nearest neighbours; colour = bought (orange) or not (blue)", "faint", { size: 10, anchor: "middle" });
    },
  });

  // ======================================================== FEATURE ENGINEERING 2. Encoding
  const CITIES = ["Agra", "Bhopal", "Chennai", "Delhi", "Indore", "Pune"], RENT = [12, 9, 22, 28, 10, 20];
  const ENC = ["label encoding", "one-hot encoding", "target encoding"];
  R({
    id: "ml-encoding", svg: true, group: "Machine Learning", title: "Encoding categories: label, one-hot and target encoding",
    link: ML + "05_Feature_Engineering/02_Encoding_Categorical_Features/", steps: 45, rate: 4, seed: 5,
    params: [{ id: "enc", label: "encoding", min: 0, max: 2, step: 1, value: 1, fmt: (v) => ENC[v] }],
    phases: [
      { name: "Categories are words", text: "A model needs numbers, but <b>city</b> is a word. We want to predict monthly rent (₹ thousand) from the city." },
      { name: "Encode", text: "<b>Label encoding</b> gives each city a code 0, 1, 2, … in alphabetical order, which invents a fake order (Delhi = 3 is not \"more\" than Bhopal = 1). <b>One-hot</b> makes one 0/1 column per city. <b>Target encoding</b> replaces the city with its average rent in the training data (smoothed towards the overall average)." },
      { name: "Fit a straight-line model", text: "A linear regression on each encoding. With label codes it must fit a straight line through cities in alphabetical order, so it misses badly. One-hot and target encoding let it get each city right. Compare the test errors." },
    ],
    phase: byK([0, 12, 28]),
    init(S, r) {
      const gen = (n) => Array.from({ length: n }, () => { const c = Math.floor(r() * 6); return [c, RENT[c] + r.normal() * 2.5]; });
      S.train = gen(80); S.test = gen(300);
      const g = ml.mean(S.train.map((t) => t[1])), m = 5;
      S.te = CITIES.map((_, c) => { const v = S.train.filter((t) => t[0] === c).map((t) => t[1]); return (sum(v) + m * g) / (v.length + m); });
      S.encode = (c, e) => (e === 0 ? [c] : e === 1 ? CITIES.map((_, j) => +(j === c)).slice(1) : [S.te[c]]);
      S.models = [0, 1, 2].map((e) => fitLin(S.train.map((t) => S.encode(t[0], e)), S.train.map((t) => t[1]), 1e-6));
      S.rmse = [0, 1, 2].map((e) => Math.sqrt(ml.mean(S.test.map((t) => (predLin(S.models[e], S.encode(t[0], e)) - t[1]) ** 2))));
      S.cityMean = CITIES.map((_, c) => ml.mean(S.train.filter((t) => t[0] === c).map((t) => t[1])));
    },
    readouts(S) { return [["new columns created", [1, 5, 1][S.params.enc]], ["test RMSE, label encoding", S.rmse[0].toFixed(2)], ["test RMSE, one-hot", S.rmse[1].toFixed(2)], ["test RMSE, target encoding", S.rmse[2].toFixed(2)]]; },
    draw(V, S, k) {
      const e = S.params.enc, rows = S.train.slice(0, 9);
      V.text(14, 16, "training rows", "ink", { bold: true, size: 12 });
      V.text(20, 38, "city", "faint", { size: 10 }); V.text(84, 38, "rent", "faint", { size: 10 });
      const heads = k < 12 ? [] : e === 0 ? ["code"] : e === 1 ? CITIES.slice(1).map((c) => c.slice(0, 3)) : ["avg rent"];
      heads.forEach((h, j) => V.text(140 + j * 36, 38, h, "purple", { size: 10, bold: true }));
      if (k >= 12 && e === 1) V.text(140, 26, "(Agra = all zeros)", "faint", { size: 9 });
      rows.forEach((t, i) => {
        const y = 58 + i * 24;
        V.text(20, y, CITIES[t[0]], "ink", { size: 11 }); V.text(84, y, t[1].toFixed(1), "ink", { size: 11, mono: true });
        if (k >= 12) S.encode(t[0], e).forEach((v, j) => { if (e === 1) V.rect(140 + j * 36, y - 8, 26, 16, v ? "purple" : "grid", { rx: 3, opacity: v ? 0.8 : 1 }); V.text(153 + j * 36 - (e === 1 ? 0 : 13), y, e === 2 ? v.toFixed(1) : String(v), e === 1 && v ? "paper" : "ink", { size: 11, mono: true, anchor: e === 1 ? "middle" : "start", bold: e === 1 && v === 1 }); });
      });
      if (k >= 28) {
        const P = V.plot({ x: 380, y: 30, w: 240, h: 250, xr: [-0.5, 5.5], yr: [0, 32] }).axes({ yl: "rent (₹ thousand)", yt: [0, 10, 20, 30], grid: false });
        V.text(500, 16, "city averages vs model", "ink", { bold: true, size: 12, anchor: "middle" });
        CITIES.forEach((c, j) => {
          const pr = predLin(S.models[e], S.encode(j, e));
          V.rect(P.X(j) - 12, P.Y(S.cityMean[j]), 11, P.Y(0) - P.Y(S.cityMean[j]), "grid", { rx: 2 });
          V.rect(P.X(j) + 1, P.Y(Math.max(0, pr)), 11, P.Y(0) - P.Y(Math.max(0, pr)), "purple", { rx: 2 });
          V.text(P.X(j), P.y + P.h + 12, c.slice(0, 3), "faint", { size: 10, anchor: "middle" });
        });
        if (e === 0) P.curve((x) => predLin(S.models[0], [x]), "red", 1.5, 40, { "stroke-dasharray": "5 4" });
        V.rect(392, 306, 10, 10, "grid"); V.text(406, 311, "true city average", "faint", { size: 10 }); V.rect(510, 306, 10, 10, "purple"); V.text(524, 311, "model prediction", "faint", { size: 10 });
      }
    },
  });

  // ======================================================== FEATURE ENGINEERING 3. Missing values
  const IMP = ["mean", "median", "k-NN (k = 5)", "regression"];
  R({
    id: "ml-imputation", svg: true, group: "Machine Learning", title: "Filling in missing values: mean, median, k-NN and regression imputation",
    link: ML + "05_Feature_Engineering/03_Missing_Values/", steps: 45, rate: 5, seed: 23,
    params: [{ id: "m", label: "method", min: 0, max: 3, step: 1, value: 0, fmt: (v) => IMP[v] }, { id: "rate", label: "share of feature 2 missing", min: 0.1, max: 0.5, step: 0.05, value: 0.3, fmt: (v) => pct(v) }],
    phases: [
      { name: "Some values are missing", text: "Feature 2 is missing for some rows (orange ticks on the bottom axis: we know their feature 1, not their feature 2). Most models cannot accept blanks." },
      { name: "Fill them in", text: "<b>Mean / median</b> put every missing value at the same height: simple, but it shrinks the spread and breaks the link with feature 1. <b>k-NN</b> copies the average of the 5 most similar complete rows. <b>Regression</b> predicts the missing value from feature 1." },
      { name: "How wrong were we?", text: "Because this data is synthetic, we know the hidden true values (hollow rings). The lines show each imputation error. Compare the error and how much of the real correlation survives." },
    ],
    phase: byK([0, 12, 30]),
    init(S, r) {
      S.pts = Array.from({ length: 90 }, () => { const a = r(); return [a, clamp(0.15 + 0.7 * a + r.normal() * 0.08, 0, 1)]; });
      S.miss = S.pts.map(() => r() < S.params.rate);
      const done = S.pts.filter((_, i) => !S.miss[i]), c2 = done.map((p) => p[1]).sort((a, b) => a - b);
      const mean = ml.mean(c2), med = c2[Math.floor(c2.length / 2)], w = fitLin(done.map((p) => [p[0]]), done.map((p) => p[1]));
      S.imp = S.pts.map((p, i) => {
        if (!S.miss[i]) return p[1];
        if (S.params.m === 0) return mean; if (S.params.m === 1) return med;
        if (S.params.m === 2) return ml.mean(done.map((q) => [Math.abs(q[0] - p[0]), q[1]]).sort((a, b) => a[0] - b[0]).slice(0, 5).map((v) => v[1]));
        return predLin(w, [p[0]]);
      });
      const idx = S.pts.map((_, i) => i).filter((i) => S.miss[i]);
      S.rmse = idx.length ? Math.sqrt(ml.mean(idx.map((i) => (S.imp[i] - S.pts[i][1]) ** 2))) : 0;
      S.corrTrue = corr(S.pts.map((p) => p[0]), S.pts.map((p) => p[1])); S.corrImp = corr(S.pts.map((p) => p[0]), S.imp);
      S.sdTrue = ml.std(S.pts.map((p) => p[1])); S.sdImp = ml.std(S.imp); S.nMiss = idx.length;
    },
    readouts(S) { return [["missing values", S.nMiss], ["imputation error (RMSE)", S.rmse.toFixed(3)], ["correlation: true / after", `${S.corrTrue.toFixed(2)} / ${S.corrImp.toFixed(2)}`], ["spread of feature 2: true / after", `${S.sdTrue.toFixed(3)} / ${S.sdImp.toFixed(3)}`]]; },
    draw(V, S, k, f) {
      const P = V.plot({ x: 40, y: 14, w: 360, h: 300 }).axes({ xl: "feature 1", yl: "feature 2" });
      const t = k < 12 ? 0 : ease(clamp((k - 12 + f) / 12, 0, 1));
      S.pts.forEach((p, i) => {
        if (!S.miss[i]) { V.dot(P.X(p[0]), P.Y(p[1]), 4, "blue"); return; }
        V.line(P.X(p[0]), P.y + P.h - 6, P.X(p[0]), P.y + P.h, "orange", 2);
        if (k >= 30) { V.circle(P.X(p[0]), P.Y(p[1]), 5, "ink", { ring: true, w: 1.2 }); V.line(P.X(p[0]), P.Y(p[1]), P.X(p[0]), P.Y(S.imp[i]), "red", 1.2); }
        if (k >= 12) V.dot(P.X(p[0]), lerp(P.y + P.h, P.Y(S.imp[i]), t), 4.5, "orange");
      });
      const X0 = 430;
      V.text(X0, 24, "legend", "ink", { bold: true, size: 12 });
      V.dot(X0 + 6, 46, 4, "blue"); V.text(X0 + 18, 46, "complete row", "ink", { size: 11 });
      V.line(X0 + 6, 64, X0 + 6, 72, "orange", 2); V.text(X0 + 18, 68, "row with feature 2 missing", "ink", { size: 11 });
      V.dot(X0 + 6, 90, 4.5, "orange"); V.text(X0 + 18, 90, "imputed value", "ink", { size: 11 });
      V.circle(X0 + 6, 112, 5, "ink", { ring: true, w: 1.2 }); V.text(X0 + 18, 112, "hidden true value", "ink", { size: 11 });
      V.text(X0, 160, "spread of feature 2", "faint", { size: 11 });
      V.meter(X0, 172, 120, S.sdTrue / 0.3, "grid", "true " + S.sdTrue.toFixed(3)); V.meter(X0, 192, 120, S.sdImp / 0.3, "orange", "after " + S.sdImp.toFixed(3));
      V.text(X0, 236, "correlation with feature 1", "faint", { size: 11 });
      V.meter(X0, 248, 120, S.corrTrue, "grid", "true " + S.corrTrue.toFixed(2)); V.meter(X0, 268, 120, S.corrImp, "orange", "after " + S.corrImp.toFixed(2));
    },
  });

  // ======================================================== FEATURE ENGINEERING 4. Feature selection
  const FNAMES = ["f0 strong", "f1 medium", "f2 weak", "f3 copy of f0", "f4 noise", "f5 noise", "f6 noise", "f7 noise", "f8 noise", "f9 noise"];
  R({
    id: "ml-feature-selection", svg: true, group: "Machine Learning", title: "Feature selection: filter scores and forward selection",
    link: ML + "05_Feature_Engineering/04_Feature_Selection/", steps: 60, rate: 4, seed: 31,
    phases: [
      { name: "Filter: score each feature alone", text: "A <b>filter</b> method scores each feature on its own, here by its correlation with the target. It is fast, but it cannot see that f3 is just a noisy copy of f0." },
      { name: "Wrapper: forward selection", text: "<b>Forward selection</b> starts with no features and, at every step, adds the one that improves the <b>validation</b> score the most. It judges features in the context of the ones already chosen." },
      { name: "Stop at the best validation score", text: "Training R² keeps creeping up with every extra feature, even pure noise. Validation R² peaks and then flattens or drops: that is where to stop." },
    ],
    phase: byK([0, 10, 50]),
    init(S, r) {
      const gen = (n) => Array.from({ length: n }, () => { const f = Array.from({ length: 10 }, () => r.normal()); f[3] = f[0] + r.normal() * 0.35; return [f, 3 * f[0] + 2 * f[1] + 1.2 * f[2] + r.normal() * 1.8]; });
      const tr = gen(60), va = gen(60);
      S.filter = FNAMES.map((_, j) => Math.abs(corr(tr.map((t) => t[0][j]), tr.map((t) => t[1]))));
      const score = (feats, data) => { if (!feats.length) return 0; const w = fitLin(tr.map((t) => feats.map((j) => t[0][j])), tr.map((t) => t[1]), 1e-6); return r2(data.map((t) => t[1]), data.map((t) => predLin(w, feats.map((j) => t[0][j])))); };
      S.order = []; S.trR2 = [0]; S.vaR2 = [0]; let left = [...Array(10).keys()];
      while (left.length) { let best = null; left.forEach((j) => { const s = score([...S.order, j], va); if (!best || s > best[1]) best = [j, s]; }); S.order.push(best[0]); left = left.filter((j) => j !== best[0]); S.trR2.push(score(S.order, tr)); S.vaR2.push(best[1]); }
      S.best = S.vaR2.indexOf(Math.max(...S.vaR2));
    },
    added(k) { return k < 10 ? 0 : Math.min(10, Math.floor((k - 10) / 4) + 1); },
    readouts(S, k) { const a = this.added(k); return [["features chosen", a], ["training R²", S.trR2[a].toFixed(3)], ["validation R²", S.vaR2[a].toFixed(3)], ["best validation at", `${S.best} features`]]; },
    draw(V, S, k) {
      const a = this.added(k), fmax = Math.max(...S.filter);
      V.text(16, 16, "feature", "ink", { bold: true, size: 12 }); V.text(118, 16, "filter score |corr|", "ink", { bold: true, size: 12 }); V.text(266, 16, "added", "ink", { bold: true, size: 12 });
      FNAMES.forEach((nm, j) => {
        const y = 40 + j * 29, pos = S.order.indexOf(j), on = pos >= 0 && pos < a;
        V.text(16, y, nm, on ? "purple" : j > 3 ? "faint" : "ink", { size: 11, bold: on });
        V.rect(118, y - 7, 120 * S.filter[j] / fmax, 14, "blue", { rx: 3, opacity: 0.8 }); V.text(122 + 120 * S.filter[j] / fmax, y, S.filter[j].toFixed(2), "faint", { size: 10, mono: true });
        if (on) V.label(282, y, "#" + (pos + 1), pos + 1 <= S.best ? "purple" : "faint", { size: 10, bold: true });
      });
      const ymin = Math.min(0, ...S.vaR2), P = V.plot({ x: 360, y: 30, w: 250, h: 230, xr: [0, 10], yr: [ymin, 1] }).axes({ xl: "number of features chosen", yl: "R²", xt: [0, 2, 4, 6, 8, 10], yt: [0, 0.5, 1] });
      V.text(360, 14, "forward selection", "ink", { bold: true, size: 12 });
      if (k >= 10) { V.polyline(S.trR2.slice(0, a + 1).map((v, i) => [P.X(i), P.Y(v)]), "blue", 2.5); V.polyline(S.vaR2.slice(0, a + 1).map((v, i) => [P.X(i), P.Y(v)]), "orange", 2.5); }
      if (k >= 50) { V.line(P.X(S.best), P.y, P.X(S.best), P.y + P.h, "purple", 1.5, { "stroke-dasharray": "5 4" }); V.label(P.X(S.best), P.y + 12, "stop here", "purple", { size: 10 }); }
      V.text(366, 300, "training R²", "blue", { size: 11, bold: true }); V.text(456, 300, "validation R²", "orange", { size: 11, bold: true });
    },
  });

  // ======================================================== FEATURE ENGINEERING 5. Feature creation
  R({
    id: "ml-feature-creation", svg: true, group: "Machine Learning", title: "Creating features: one new column turns a circle into a straight line",
    link: ML + "05_Feature_Engineering/05_Feature_Creation/", steps: 45, rate: 4, seed: 2,
    params: [{ id: "add", label: "add the feature r² = x² + y²", min: 0, max: 1, value: 1, fmt: (v) => (v ? "yes" : "no") }],
    phases: [
      { name: "A straight line can't do it", text: "The orange class sits inside a ring of blue. Logistic regression on the raw x and y can only draw a straight boundary, so it fails." },
      { name: "Create a feature", text: "Add a new column: <b>r² = x² + y²</b>, the squared distance from the centre. Now look at the data with r² on the vertical axis (right): the classes separate along it." },
      { name: "Straight in the new space, curved in the old", text: "The same linear model now finds a flat cut in r², which is a <b>circle</b> back in the original picture. Good features often matter more than a fancier model." },
    ],
    phase: byK([0, 15, 30]),
    init(S, r) {
      const gen = (n) => Array.from({ length: n }, () => { const x = r() * 2 - 1, y = r() * 2 - 1; let c = x * x + y * y < 0.38 ? 1 : 0; if (r() < 0.04) c = 1 - c; return [x, y, c]; });
      S.train = gen(160); S.test = gen(400);
      const feats = (p, add) => (add ? [1, p[0], p[1], 3 * (p[0] * p[0] + p[1] * p[1]) - 1] : [1, p[0], p[1]]);
      S.feats = feats;
      S.w = [0, 1].map((add) => ml.logreg(S.train.map((p) => feats(p, add)), S.train.map((p) => p[2]), { lr: 1.5, steps: 400 }).pop());
      S.prob = (p, add) => ml.sigmoid(ml.dot(S.w[add], feats(p, add)));
      S.acc = [0, 1].map((add) => ml.mean(S.test.map((p) => +((S.prob(p, add) >= 0.5 ? 1 : 0) === p[2]))));
    },
    readouts(S) { return [["test accuracy, raw x and y", pct(S.acc[0])], ["test accuracy, with r²", pct(S.acc[1])], ["using", S.params.add ? "x, y and r²" : "x and y only"]]; },
    draw(V, S, k) {
      const add = k >= 30 ? S.params.add : 0;
      const P = V.plot({ x: 30, y: 24, w: 280, h: 280, xr: [-1, 1], yr: [-1, 1] }).axes({ xl: "x", yl: "y" });
      V.text(170, 12, k >= 30 && add ? "original space: boundary is a circle" : "original space", "ink", { bold: true, size: 12, anchor: "middle" });
      P.heat((x, y) => [S.prob([x, y], add) >= 0.5 ? "orange" : "blue", 0.16], 36, 36);
      S.train.forEach((p) => V.dot(P.X(p[0]), P.Y(p[1]), 3.4, CL[p[2]]));
      if (k >= 15) {
        const Q = V.plot({ x: 380, y: 24, w: 240, h: 280, xr: [-1, 1], yr: [0, 2] }).axes({ xl: "x", yl: "new feature r² = x² + y²", yt: [0, 1, 2] });
        V.text(500, 12, "new view: x against r²", "ink", { bold: true, size: 12, anchor: "middle" });
        S.train.forEach((p) => V.dot(Q.X(p[0]), Q.Y(p[0] * p[0] + p[1] * p[1]), 3.4, CL[p[2]]));
        if (k >= 30 && add) { const w = S.w[1]; Q.curve((x) => ((-w[0] - w[1] * x) / w[3] + 1) / 3, "purple", 2.5, 60); V.label(Q.x + Q.w - 6, Q.y + 14, "a straight cut here", "purple", { anchor: "end", size: 10 }); }
      }
    },
  });

  // ======================================================== EVALUATION 1. Confusion matrix
  const scoresData = (r, n, share, sep) => Array.from({ length: n }, (_, i) => { const y = i < Math.round(n * share) ? 1 : 0; return [clamp(0.5 + (y ? 1 : -1) * sep / 2 + r.normal() * 0.15, 0.001, 0.999), y]; });
  R({
    id: "ml-confusion", svg: true, group: "Machine Learning", title: "Confusion matrix, precision, recall and F1",
    link: ML + "06_Model_Evaluation/01_Confusion_Matrix_Precision_Recall/", steps: 40, rate: 4, seed: 10,
    params: [{ id: "thr", label: "decision threshold", min: 0.05, max: 0.95, step: 0.01, value: 0.5, fmt: (v) => v.toFixed(2) }, { id: "share", label: "share of positives (sick)", min: 0.05, max: 0.5, step: 0.05, value: 0.2, fmt: (v) => pct(v) }],
    phases: [
      { name: "Scores", text: "A model gives each of 200 patients a score between 0 and 1. Orange dots are truly sick (positives), blue dots are healthy (negatives)." },
      { name: "Cut at a threshold", text: "Everyone right of the threshold is <b>predicted sick</b>. Four outcomes: <b>TP</b> (sick, caught), <b>FN</b> (sick, missed), <b>FP</b> (healthy, false alarm), <b>TN</b> (healthy, cleared)." },
      { name: "Metrics from the four boxes", text: "<b>Precision</b> = TP ÷ (TP + FP): of those flagged, how many are really sick. <b>Recall</b> = TP ÷ (TP + FN): of the sick, how many we caught. <b>F1</b> balances the two. Move the threshold: precision and recall pull in opposite directions." },
    ],
    phase: byK([0, 10, 22]),
    init(S, r) { S.d = scoresData(r, 200, S.params.share, 0.32); },
    cm(S) { return ml.confusion(S.d.map((d) => d[0]), S.d.map((d) => d[1]), S.params.thr); },
    readouts(S) { const c = this.cm(S), m = ml.prf(c); return [["accuracy", pct((c.tp + c.tn) / S.d.length)], ["precision", pct(m.p)], ["recall (sensitivity)", pct(m.r)], ["F1", m.f1.toFixed(3)], ["specificity", pct(c.tn / Math.max(1, c.tn + c.fp))]]; },
    draw(V, S, k) {
      const thr = S.params.thr, c = this.cm(S), m = ml.prf(c), show = k >= 10;
      const P = V.plot({ x: 30, y: 20, w: 580, h: 130, xr: [0, 1], yr: [0, 1] }).axes({ xl: "model score", xt: [0, 0.25, 0.5, 0.75, 1], grid: false });
      if (show) { V.rect(P.X(thr), P.y, P.X(1) - P.X(thr), P.h, "purple", { rx: 0, opacity: 0.07 }); V.line(P.X(thr), P.y - 6, P.X(thr), P.y + P.h, "purple", 2.5); V.label(P.X(thr), P.y - 8, "threshold " + thr.toFixed(2), "purple", { size: 10 }); V.text(P.X(thr) + 6, P.y + 12, "predicted sick →", "purple", { size: 10 }); V.text(P.X(thr) - 6, P.y + 12, "← predicted healthy", "faint", { size: 10, anchor: "end" }); }
      S.d.forEach((d, i) => { const y = d[1] ? 0.68 : 0.3, jit = ((i * 37) % 23) / 23 - 0.5; const wrong = show && (d[0] >= thr) !== !!d[1]; V.dot(P.X(d[0]), P.Y(y + jit * 0.26), wrong ? 4.2 : 3.4, CL[d[1]], { opacity: wrong || !show ? 1 : 0.55 }); });
      V.text(P.x + 4, P.Y(0.68) - 26, "sick", "orange", { size: 10, bold: true }); V.text(P.x + 4, P.Y(0.3) + 26, "healthy", "blue", { size: 10, bold: true });
      if (!show) return;
      const mx = 140, my = 210, cw = 112, ch = 56;
      V.text(mx + cw, my - 16, "predicted", "faint", { size: 11, anchor: "middle" }); V.text(mx + cw / 2, my - 2, "sick", "ink", { size: 10, anchor: "middle" }); V.text(mx + 1.5 * cw, my - 2, "healthy", "ink", { size: 10, anchor: "middle" });
      V.text(mx - 46, my + ch, "actual", "faint", { size: 11, anchor: "middle", rotate: -90 }); V.text(mx - 10, my + ch / 2 + 6, "sick", "ink", { size: 10, anchor: "end" }); V.text(mx - 10, my + 1.5 * ch + 6, "healthy", "ink", { size: 10, anchor: "end" });
      [["TP", c.tp, "green", 0, 0], ["FN", c.fn, "red", 1, 0], ["FP", c.fp, "red", 0, 1], ["TN", c.tn, "green", 1, 1]].forEach(([nm, v, col, cx, cy]) => {
        V.rect(mx + cx * cw + 2, my + 6 + cy * ch, cw - 4, ch - 4, col, { rx: 6, opacity: 0.16 });
        V.text(mx + cx * cw + cw / 2, my + 24 + cy * ch, nm, col, { size: 11, anchor: "middle", bold: true }); V.text(mx + cx * cw + cw / 2, my + 42 + cy * ch, String(v), "ink", { size: 15, anchor: "middle", bold: true, mono: true });
      });
      if (k >= 22) [["precision", m.p], ["recall", m.r], ["F1", m.f1], ["accuracy", (c.tp + c.tn) / S.d.length]].forEach(([nm, v], i) => { const y = 206 + i * 28; V.text(410, y, nm, "ink", { size: 11 }); V.meter(480, y - 4, 100, v, i < 3 ? "purple" : "faint", pct(v)); });
    },
  });

  // ======================================================== EVALUATION 2. Multi-class metrics
  const CLS = ["cat", "dog", "rabbit"];
  R({
    id: "ml-multiclass-f1", svg: true, group: "Machine Learning", title: "Macro, weighted and micro F1 for many classes",
    link: ML + "06_Model_Evaluation/02_Multiclass_Metrics/", steps: 36, rate: 4, seed: 1,
    params: [{ id: "rare", label: "recall on the rare class (rabbit)", min: 0, max: 1, step: 0.05, value: 0.2, fmt: (v) => pct(v) }],
    phases: [
      { name: "A 3 × 3 confusion matrix", text: "Rows are the true class, columns the prediction. 140 cats, 45 dogs and only 15 rabbits. The diagonal holds the correct answers." },
      { name: "One score per class", text: "Treat each class in turn as \"positive\" and the rest as \"negative\" to get its own precision, recall and F1." },
      { name: "Three ways to average", text: "<b>Macro</b> F1 = plain average of the class F1s: every class counts equally, so a rare class done badly pulls it down. <b>Weighted</b> F1 weights by class size. <b>Micro</b> F1 pools all decisions (equal to accuracy here). Lower the rabbit recall: accuracy and weighted F1 barely move; macro F1 drops." },
    ],
    phase: byK([0, 10, 22]),
    init(S) {
      const n = [140, 45, 15], rec = [0.95, 0.8, S.params.rare];
      S.M = n.map((cnt, i) => { const ok = Math.round(cnt * rec[i]), rest = cnt - ok, row = [0, 0, 0]; row[i] = ok; const others = [0, 1, 2].filter((j) => j !== i); row[others[0]] = Math.ceil(rest * (i === 2 ? 0.7 : 0.6)); row[others[1]] = rest - row[others[0]]; return row; });
      const col = [0, 1, 2].map((j) => S.M.reduce((s, r) => s + r[j], 0));
      S.per = [0, 1, 2].map((i) => { const tp = S.M[i][i], p = col[i] ? tp / col[i] : 0, r = tp / n[i]; return { p, r, f1: p + r ? (2 * p * r) / (p + r) : 0 }; });
      S.n = n; const N = sum(n);
      S.macro = ml.mean(S.per.map((v) => v.f1)); S.weighted = sum(S.per.map((v, i) => (v.f1 * n[i]) / N)); S.micro = sum([0, 1, 2].map((i) => S.M[i][i])) / N;
    },
    readouts(S) { return [["accuracy (= micro F1)", pct(S.micro)], ["weighted F1", S.weighted.toFixed(3)], ["macro F1", S.macro.toFixed(3)], ["rabbit F1", S.per[2].f1.toFixed(3)]]; },
    draw(V, S, k) {
      const mx = 90, my = 50, c = 62, mmax = Math.max(...S.M.flat());
      V.text(mx + 1.5 * c, 18, "predicted", "faint", { size: 11, anchor: "middle" });
      CLS.forEach((nm, j) => { V.text(mx + j * c + c / 2, 36, nm, "ink", { size: 11, anchor: "middle", bold: true }); V.text(mx - 8, my + j * c + c / 2, `${nm} (${S.n[j]})`, "ink", { size: 11, anchor: "end", bold: true }); });
      V.text(20, my + 1.5 * c, "true", "faint", { size: 11, anchor: "middle", rotate: -90 });
      S.M.forEach((row, i) => row.forEach((v, j) => { V.rect(mx + j * c + 2, my + i * c + 2, c - 4, c - 4, i === j ? "green" : "red", { rx: 6, opacity: 0.08 + 0.6 * (v / mmax) }); V.text(mx + j * c + c / 2, my + i * c + c / 2, String(v), "ink", { size: 15, bold: true, anchor: "middle", mono: true }); }));
      if (k >= 10) {
        V.text(330, 30, "class", "faint", { size: 11 }); ["precision", "recall", "F1"].forEach((h, j) => V.text(400 + j * 72, 30, h, "faint", { size: 11 }));
        S.per.forEach((v, i) => { const y = 56 + i * 30; V.text(330, y, CLS[i], "ink", { size: 12, bold: true }); [v.p, v.r, v.f1].forEach((x, j) => { V.rect(400 + j * 72, y - 6, 54 * x, 12, j === 2 ? "purple" : "blue", { rx: 2 }); V.text(400 + j * 72, y + 14, x.toFixed(2), "faint", { size: 9, mono: true }); }); });
      }
      if (k >= 22) {
        V.text(330, 186, "averages", "ink", { bold: true, size: 12 });
        [["micro F1 = accuracy", S.micro, "faint"], ["weighted F1", S.weighted, "blue"], ["macro F1", S.macro, "purple"]].forEach(([nm, v, col], i) => { const y = 212 + i * 34; V.text(330, y, nm, col, { size: 12, bold: true }); V.meter(470, y - 4, 110, v, col, v.toFixed(3)); });
      }
    },
  });

  // ======================================================== EVALUATION 3. ROC and PR curves
  function curves(d) {
    const s = d.slice().sort((a, b) => b[0] - a[0]), P = d.filter((v) => v[1]).length, N = d.length - P;
    let tp = 0, fp = 0; const roc = [[0, 0]], pr = [], thr = [];
    s.forEach((v, i) => { if (v[1]) tp++; else fp++; if (i === s.length - 1 || s[i + 1][0] !== v[0]) { roc.push([fp / N, tp / P]); pr.push([tp / P, tp / (tp + fp)]); thr.push(v[0]); } });
    let ap = 0, prevR = 0; pr.forEach(([rc, pc]) => { ap += (rc - prevR) * pc; prevR = rc; });
    return { roc, pr, thr, auc: ml.auc(roc), ap, base: P / d.length };
  }
  R({
    id: "ml-roc-pr", svg: true, group: "Machine Learning", title: "ROC and precision-recall curves: every threshold at once",
    link: ML + "06_Model_Evaluation/03_ROC_and_PR_Curves/", steps: 60, rate: 5, seed: 4,
    params: [{ id: "sep", label: "how well the model separates the classes", min: 0, max: 0.6, step: 0.05, value: 0.3, fmt: (v) => v.toFixed(2) }, { id: "share", label: "share of positives", min: 0.05, max: 0.5, step: 0.05, value: 0.15, fmt: (v) => pct(v) }],
    phases: [
      { name: "Sweep the threshold", text: "Slide the threshold from 1 down to 0. At each position, count the true-positive rate (recall) and the false-positive rate, and the precision." },
      { name: "ROC curve", text: "The <b>ROC</b> curve plots true-positive rate against false-positive rate for every threshold. The area under it, <b>ROC-AUC</b>, is the chance that a random positive scores higher than a random negative: 0.5 is guessing, 1 is perfect." },
      { name: "Precision-recall curve", text: "The <b>PR</b> curve plots precision against recall. With rare positives it is more honest: ROC-AUC can look great while precision is poor. Its baseline is the share of positives, not 0.5. Lower <i>share of positives</i> and compare the two areas." },
    ],
    phase: byK([0, 20, 40]),
    init(S, r) { S.d = scoresData(r, 300, S.params.share, S.params.sep); S.c = curves(S.d); },
    idx(S, k, f) { return Math.min(S.c.thr.length - 1, Math.floor(((k + f) / 59) * (S.c.thr.length - 1))); },
    readouts(S, k) { const i = this.idx(S, k, 0), c = S.c; return [["threshold", c.thr[i].toFixed(3)], ["recall (TPR)", pct(c.roc[i + 1][1])], ["false-positive rate", pct(c.roc[i + 1][0])], ["precision", pct(c.pr[i][1])], ["ROC-AUC / PR-AUC (AP)", `${c.auc.toFixed(3)} / ${c.ap.toFixed(3)}`]]; },
    draw(V, S, k, f) {
      const c = S.c, i = this.idx(S, k, f), thr = c.thr[i];
      const H = V.plot({ x: 30, y: 16, w: 580, h: 70, xr: [0, 1], yr: [0, 1] }).axes({ xt: [0, 0.5, 1], grid: false });
      V.rect(H.X(thr), H.y, H.X(1) - H.X(thr), H.h, "purple", { rx: 0, opacity: 0.08 }); V.line(H.X(thr), H.y, H.X(thr), H.y + H.h, "purple", 2);
      S.d.forEach((d, j) => V.dot(H.X(d[0]), H.Y(d[1] ? 0.7 : 0.3) + (((j * 29) % 17) - 8) * 1.1, 2.6, CL[d[1]]));
      const roc = V.plot({ x: 60, y: 126, w: 200, h: 200 }).axes({ xl: "false-positive rate", yl: "true-positive rate", xt: [0, 1], yt: [0, 1] });
      V.line(roc.X(0), roc.Y(0), roc.X(1), roc.Y(1), "faint", 1, { "stroke-dasharray": "4 4" });
      V.text(160, 114, `ROC curve · AUC ${c.auc.toFixed(3)}`, "ink", { bold: true, size: 12, anchor: "middle" });
      V.polyline(c.roc.slice(0, i + 2).map((p) => [roc.X(p[0]), roc.Y(p[1])]), "purple", 2.5); V.dot(roc.X(c.roc[i + 1][0]), roc.Y(c.roc[i + 1][1]), 5, "purple");
      const pr = V.plot({ x: 370, y: 126, w: 200, h: 200 }).axes({ xl: "recall", yl: "precision", xt: [0, 1], yt: [0, 1] });
      V.line(pr.X(0), pr.Y(c.base), pr.X(1), pr.Y(c.base), "faint", 1, { "stroke-dasharray": "4 4" }); V.text(pr.X(1) - 2, pr.Y(c.base) - 7, "baseline " + c.base.toFixed(2), "faint", { size: 9, anchor: "end" });
      V.text(470, 114, `PR curve · AP ${c.ap.toFixed(3)}`, "ink", { bold: true, size: 12, anchor: "middle" });
      V.polyline(c.pr.slice(0, i + 1).map((p) => [pr.X(p[0]), pr.Y(p[1])]), "orange", 2.5); V.dot(pr.X(c.pr[i][0]), pr.Y(c.pr[i][1]), 5, "orange");
    },
  });

  // ======================================================== EVALUATION 4. Log loss
  R({
    id: "ml-log-loss", svg: true, group: "Machine Learning", title: "Log loss: confident mistakes cost the most",
    link: ML + "06_Model_Evaluation/04_Log_Loss/", steps: 40, rate: 4, seed: 1,
    params: [{ id: "c", label: "confidence of the one wrong answer", min: 0.5, max: 0.999, step: 0.005, value: 0.95, fmt: (v) => v.toFixed(3) }],
    phases: [
      { name: "Loss of one prediction", text: "Log loss looks only at the probability given to the <b>true</b> class, p. Its cost is −log(p): about 0 when p is near 1, and it shoots towards infinity as p goes to 0." },
      { name: "Ten predictions", text: "Nine predictions are right with p between 0.7 and 0.95. One is wrong: the model gave the true class only 1 − confidence. Each dot sits on the curve at its p." },
      { name: "Same accuracy, very different loss", text: "Accuracy is 90% whatever the confidence of the mistake. Log loss is the <b>average</b> of the ten costs, and the one confident mistake can dominate it. Push the slider to 0.999." },
    ],
    phase: byK([0, 12, 26]),
    init(S) { S.p = [0.95, 0.9, 0.92, 0.8, 0.85, 0.7, 0.93, 0.88, 0.75, 1 - S.params.c]; S.loss = S.p.map((p) => -Math.log(p)); },
    readouts(S) { return [["accuracy (p > 0.5)", pct(ml.mean(S.p.map((p) => +(p > 0.5))))], ["log loss (average)", ml.mean(S.loss).toFixed(3)], ["cost of the wrong one", S.loss[9].toFixed(3)], ["cost of the nine right ones", sum(S.loss.slice(0, 9)).toFixed(3)]]; },
    draw(V, S, k) {
      const P = V.plot({ x: 50, y: 20, w: 320, h: 290, xr: [0, 1], yr: [0, 7] }).axes({ xl: "p = probability given to the true class", yl: "cost  −log(p)", xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 2, 4, 6] });
      P.curve((p) => -Math.log(Math.max(p, 1e-4)), "purple", 3, 200);
      if (k >= 12) S.p.forEach((p, i) => { V.line(P.X(p), P.Y(0), P.X(p), P.cy(S.loss[i]), i === 9 ? "red" : "faint", 1.2, { "stroke-dasharray": "3 3" }); V.dot(P.X(p), P.cy(S.loss[i]), i === 9 ? 6 : 4.5, i === 9 ? "red" : "green"); });
      if (k >= 12) { const yRed = P.cy(S.loss[9]) + 26; V.label(clamp(P.X(S.p[9]) + 70, P.x + 70, P.x + P.w - 70), Math.min(P.y + P.h - 14, yRed), `wrong: p = ${S.p[9].toFixed(3)}`, "red", { size: 10 }); }
      if (k >= 26) {
        V.text(410, 30, "cost of each prediction", "ink", { bold: true, size: 12 });
        const mx = Math.max(...S.loss, 1);
        S.loss.forEach((l, i) => { const y = 52 + i * 21; V.text(410, y, `#${i + 1}`, i === 9 ? "red" : "faint", { size: 10, mono: true }); V.rect(440, y - 6, 140 * l / mx, 12, i === 9 ? "red" : "green", { rx: 2 }); V.text(444 + 140 * l / mx, y, l.toFixed(2), "faint", { size: 10, mono: true }); });
        V.text(410, 280, "average = log loss", "faint", { size: 11 }); V.text(410, 302, ml.mean(S.loss).toFixed(3), "purple", { size: 20, bold: true, mono: true });
      }
    },
  });

  // ======================================================== EVALUATION 5. Cross-validation
  R({
    id: "ml-cross-validation", svg: true, group: "Machine Learning", title: "k-fold cross-validation (and why to stratify)",
    link: ML + "06_Model_Evaluation/05_Cross_Validation/", steps: 60, rate: 4, seed: 18,
    params: [{ id: "K", label: "number of folds k", min: 3, max: 10, step: 1, value: 5 }, { id: "strat", label: "stratified folds", min: 0, max: 1, value: 1, fmt: (v) => (v ? "yes" : "no (rows sorted by class)") }],
    phases: [
      { name: "Split into k folds", text: "Cut the training data into k equal <b>folds</b>. Each row (square) is coloured by its class; this dataset is stored <b>sorted by class</b>, as many real files are." },
      { name: "Each fold takes a turn", text: "Train on k − 1 folds, score on the remaining one (purple frame). Repeat until every fold has been the validation fold once. Every row is used for validation exactly once." },
      { name: "Average the k scores", text: "Report the mean and the spread of the k scores. Turn <i>stratified</i> off: without shuffling or stratifying, some folds have no orange rows at all and the scores swing wildly." },
    ],
    phase: byK([0, 8, 50]),
    init(S, r) {
      const n = 80, pos = 24;
      S.rows = Array.from({ length: n }, (_, i) => { const y = i >= n - pos ? 1 : 0; return [0.35 + y * 0.3 + r.normal() * 0.17, 0.4 + y * 0.2 + r.normal() * 0.17, y]; });
      const K = S.params.K;
      if (S.params.strat) { const idx0 = S.rows.map((_, i) => i).filter((i) => !S.rows[i][2]), idx1 = S.rows.map((_, i) => i).filter((i) => S.rows[i][2]); S.fold = new Array(n); idx0.forEach((i, j) => (S.fold[i] = j % K)); idx1.forEach((i, j) => (S.fold[i] = j % K)); }
      else S.fold = S.rows.map((_, i) => Math.min(K - 1, Math.floor((i * K) / n)));
      S.scores = [...Array(K).keys()].map((fo) => {
        const tr = S.rows.filter((_, i) => S.fold[i] !== fo), va = S.rows.filter((_, i) => S.fold[i] === fo);
        const w = ml.logreg(tr.map((q) => [1, q[0] * 3, q[1] * 3]), tr.map((q) => q[2]), { lr: 1, steps: 300 }).pop();
        return { acc: ml.mean(va.map((q) => +((ml.sigmoid(ml.dot(w, [1, q[0] * 3, q[1] * 3])) >= 0.5 ? 1 : 0) === q[2]))), pos: va.filter((q) => q[2]).length, n: va.length };
      });
    },
    cur(S, k) { return k < 8 ? -1 : Math.min(S.params.K - 1, Math.floor(((k - 8) * S.params.K) / 42)); },
    readouts(S, k) { const a = S.scores.map((s) => s.acc), c = this.cur(S, k); return [["folds", S.params.K], ["mean accuracy", pct(ml.mean(a))], ["spread (std)", pct(ml.std(a))], ["orange rows in each validation fold", S.scores.map((s) => s.pos).join(" / ")], ["current fold", c < 0 ? "-" : `${c + 1}`]]; },
    draw(V, S, k) {
      const K = S.params.K, c = this.cur(S, k), n = S.rows.length, cell = 4.6, gx = 78;
      V.text(16, 16, "fold →", "faint", { size: 10 });
      for (let fo = 0; fo < K; fo++) {
        const y = 30 + fo * 30, active = k >= 50 || fo <= c;
        V.text(16, y + 8, `round ${fo + 1}`, fo === c ? "purple" : "faint", { size: 10, bold: fo === c });
        let x = gx;
        for (let g = 0; g < K; g++) {
          const members = S.rows.map((_, i) => i).filter((i) => S.fold[i] === g);
          members.forEach((i, j) => V.rect(x + j * cell, y + 2, cell - 1.2, 12, S.rows[i][2] ? "orange" : "blue", { rx: 1, opacity: g === fo && active ? 0.95 : 0.3 }));
          if (g === fo && active) V.rect(x - 2, y - 1, members.length * cell + 2.8, 18, "purple", { outline: true, rx: 3, "stroke-width": 2 });
          x += members.length * cell + 6;
        }
        if (active) { const s = S.scores[fo]; V.rect(gx + n * cell + K * 6 + 8, y + 2, 50 * s.acc, 12, "purple", { rx: 2 }); V.text(gx + n * cell + K * 6 + 62, y + 8, pct(s.acc), "ink", { size: 10, mono: true }); }
      }
      V.text(gx, 30 + K * 30 + 8, "train on the faded folds, score on the framed one", "faint", { size: 10 });
      if (k >= 50) { const a = S.scores.map((s) => s.acc); V.text(gx, 30 + K * 30 + 34, `mean ${pct(ml.mean(a))}  ±  ${pct(ml.std(a))}`, "purple", { size: 15, bold: true }); }
    },
  });

  // ======================================================== EVALUATION 6. Data leakage
  R({
    id: "ml-leakage", svg: true, group: "Machine Learning", title: "Data leakage: a perfect score on pure noise",
    link: ML + "06_Model_Evaluation/06_Data_Leakage/", steps: 48, rate: 4, seed: 77,
    params: [{ id: "p", label: "number of random (useless) features", min: 100, max: 2000, step: 100, value: 1000 }],
    phases: [
      { name: "There is nothing to learn", text: "60 patients, a random yes/no label, and features that are <b>pure random numbers</b>. No model can honestly beat 50% here." },
      { name: "Leaky pipeline", text: "Pick the 10 features most correlated with the label <b>using all rows</b>, then cross-validate. The selection has already peeked at the validation rows, so by luck those features fit them, and the score looks impressive." },
      { name: "Correct pipeline", text: "Do the feature selection <b>inside</b> each fold, using only that fold's training rows. Now the validation rows are truly unseen." },
      { name: "Compare", text: "Same data, same model, very different scores. Every step that learns from data (scaling, imputing, selecting, tuning) must happen inside the training part only. A scikit-learn <code>Pipeline</code> does this for you." },
    ],
    phase: byK([0, 10, 24, 38]),
    init(S, r) {
      const n = 60, p = S.params.p;
      S.X = Array.from({ length: n }, () => Array.from({ length: p }, () => r.normal())); S.y = Array.from({ length: n }, (_, i) => i % 2);
      S.y = ml.shuffle(r, S.y);
      const top = (rows) => { const ys = rows.map((i) => S.y[i]); const sc = []; for (let j = 0; j < p; j++) sc.push([Math.abs(corr(rows.map((i) => S.X[i][j]), ys)), j]); return sc.sort((a, b) => b[0] - a[0]).slice(0, 10).map((v) => v[1]); };
      const fold = S.y.map((_, i) => i % 5);
      const centroidAcc = (feats, tr, va) => { const m = [0, 1].map((c) => feats.map((j) => ml.mean(tr.filter((i) => S.y[i] === c).map((i) => S.X[i][j])))); return ml.mean(va.map((i) => { const x = feats.map((j) => S.X[i][j]); return +((ml.d2(x, m[1]) < ml.d2(x, m[0]) ? 1 : 0) === S.y[i]); })); };
      const all = S.y.map((_, i) => i), leakFeats = top(all);
      S.leak = [0, 1, 2, 3, 4].map((fo) => centroidAcc(leakFeats, all.filter((i) => fold[i] !== fo), all.filter((i) => fold[i] === fo)));
      S.right = [0, 1, 2, 3, 4].map((fo) => { const tr = all.filter((i) => fold[i] !== fo); return centroidAcc(top(tr), tr, all.filter((i) => fold[i] === fo)); });
    },
    readouts(S) { return [["features (all random)", S.params.p], ["leaky CV accuracy", pct(ml.mean(S.leak))], ["correct CV accuracy", pct(ml.mean(S.right))], ["honest chance level", "50.0%"]]; },
    draw(V, S, k) {
      const flow = (x, y, steps, col, on) => V.group({ opacity: on ? 1 : 0.3 }, () => steps.forEach((s, i) => { const w = 160, h = 34, yy = y + i * 50; V.box(x, yy, w, h, s[1] || col, { w: s[1] ? 2.2 : 1.5 }); V.text(x + w / 2, yy + h / 2, s[0], s[1] || "ink", { size: 11, anchor: "middle", bold: !!s[1] }); if (i < steps.length - 1) V.arrow(x + w / 2, yy + h, x + w / 2, yy + 48, "faint", 1.5); }));
      V.text(100, 16, "leaky", "red", { bold: true, size: 13, anchor: "middle" }); V.text(310, 16, "correct", "green", { bold: true, size: 13, anchor: "middle" });
      flow(20, 30, [["all 60 rows"], ["pick top 10 features", "red"], ["split into 5 folds"], ["train → score"]], "faint", k >= 10);
      flow(230, 30, [["all 60 rows"], ["split into 5 folds"], ["pick top 10 (train rows only)", "green"], ["train → score"]], "faint", k >= 24);
      if (k >= 10) V.text(100, 240, "selection saw the validation rows", "red", { size: 10, anchor: "middle" });
      if (k >= 24) V.text(310, 240, "validation rows stay unseen", "green", { size: 10, anchor: "middle" });
      const B = V.plot({ x: 440, y: 40, w: 170, h: 220, xr: [0, 2], yr: [0, 1] }).axes({ yl: "cross-validated accuracy", yt: [0, 0.5, 1], grid: false });
      V.line(B.x, B.Y(0.5), B.x + B.w, B.Y(0.5), "ink", 1, { "stroke-dasharray": "4 4" }); V.text(B.x + 3, B.Y(0.5) - 6, "chance 50%", "faint", { size: 9 });
      [[S.leak, "red", "leaky", 10], [S.right, "green", "correct", 24]].forEach(([v, col, nm, kk], i) => { if (k < kk) return; const a = ml.mean(v); V.rect(B.X(i + 0.2), B.Y(a), B.X(0.6) - B.X(0), B.Y(0) - B.Y(a), col, { rx: 3 }); V.text(B.X(i + 0.5), B.y + B.h + 30, pct(a), col, { size: 13, bold: true, anchor: "middle" }); V.text(B.X(i + 0.5), B.y + B.h + 12, nm, "faint", { size: 10, anchor: "middle" }); });
    },
  });

  // ======================================================== EVALUATION 7. Class imbalance
  const IMB = ["do nothing", "class weights", "lower the threshold to 0.2"];
  R({
    id: "ml-imbalance", svg: true, group: "Machine Learning", title: "Class imbalance: when 95% accuracy means nothing",
    link: ML + "06_Model_Evaluation/07_Class_Imbalance/", steps: 40, rate: 4, seed: 12,
    params: [{ id: "m", label: "fix", min: 0, max: 2, step: 1, value: 0, fmt: (v) => IMB[v] }, { id: "share", label: "share of the rare class", min: 0.02, max: 0.3, step: 0.01, value: 0.05, fmt: (v) => pct(v) }],
    phases: [
      { name: "A rare class", text: "Only a few percent of the points are orange (for example, fraud). A model that always says \"blue\" is right most of the time and completely useless." },
      { name: "The plain model ignores it", text: "Ordinary training minimises the total error, and orange points are too few to matter much, so the boundary is pushed against them: high accuracy, low <b>recall</b> for orange." },
      { name: "Fixes", text: "<b>Class weights</b> make each orange mistake cost more (here: in proportion to how rare it is). <b>Lowering the threshold</b> flags more cases as orange without retraining. Both trade precision for recall. Judge with recall, precision, F1 or PR-AUC, never accuracy alone." },
    ],
    phase: byK([0, 10, 24]),
    init(S, r) {
      const gen = (n) => Array.from({ length: n }, () => { const y = r() < S.params.share ? 1 : 0; return [clamp((y ? 0.62 : 0.4) + r.normal() * 0.13, 0, 1), clamp((y ? 0.6 : 0.42) + r.normal() * 0.13, 0, 1), y]; });
      S.train = gen(400); S.test = gen(1500);
      const X = S.train.map((p) => [1, p[0] * 4 - 2, p[1] * 4 - 2]), y = S.train.map((p) => p[2]), pos = sum(y) || 1;
      const wts = y.map((v) => (v ? S.train.length / (2 * pos) : S.train.length / (2 * (S.train.length - pos))));
      S.w = [ml.logreg(X, y, { lr: 1, steps: 500 }).pop(), ml.logreg(X, y, { lr: 1, steps: 500, weights: wts }).pop()];
      S.p = (p, m) => ml.sigmoid(ml.dot(S.w[m === 1 ? 1 : 0], [1, p[0] * 4 - 2, p[1] * 4 - 2]));
      S.thr = (m) => (m === 2 ? 0.2 : 0.5);
      S.stats = [0, 1, 2].map((m) => { const c = ml.confusion(S.test.map((p) => S.p(p, m)), S.test.map((p) => p[2]), S.thr(m)), q = ml.prf(c); return { acc: (c.tp + c.tn) / S.test.length, ...q }; });
      S.always = 1 - ml.mean(S.test.map((p) => p[2]));
    },
    readouts(S) { const s = S.stats[S.params.m]; return [["always say blue: accuracy", pct(S.always)], ["accuracy", pct(s.acc)], ["recall (orange caught)", pct(s.r)], ["precision (orange flags right)", pct(s.p)], ["F1", s.f1.toFixed(3)]]; },
    draw(V, S, k) {
      const m = k < 24 ? 0 : S.params.m;
      const P = V.plot({ x: 30, y: 14, w: 300, h: 300 }).axes({ xl: "feature 1", yl: "feature 2" });
      if (k >= 10) P.heat((x, y) => [S.p([x, y], m) >= S.thr(m) ? "orange" : "blue", 0.14], 34, 34);
      S.train.forEach((p) => { if (!p[2]) V.dot(P.X(p[0]), P.Y(p[1]), 2.8, "blue", { opacity: 0.6 }); });
      S.train.forEach((p) => { if (p[2]) V.dot(P.X(p[0]), P.Y(p[1]), 4.5, "orange"); });
      V.text(370, 24, k < 24 ? "plain model" : IMB[m], "ink", { bold: true, size: 13 });
      const names = ["do nothing", "class weights", "threshold 0.2"];
      V.text(370, 62, "test results", "faint", { size: 11 });
      ["accuracy", "recall", "precision"].forEach((h, j) => V.text(470 + j * 52, 84, h, "faint", { size: 9, anchor: "middle" }));
      S.stats.forEach((s, i) => { if (k < 24 && i) return; const y = 108 + i * 30; V.text(370, y, names[i], i === m ? "purple" : "ink", { size: 11, bold: i === m }); [s.acc, s.r, s.p].forEach((v, j) => V.text(470 + j * 52, y, pct(v), j === 1 ? "orange" : "ink", { size: 11, mono: true, anchor: "middle", bold: j === 1 })); });
      V.text(370, 230, `"always blue" baseline accuracy: ${pct(S.always)}`, "faint", { size: 11 });
      V.text(370, 250, "accuracy hides what happens to orange", "faint", { size: 11 });
    },
  });

  // ======================================================== TUNING shared: kernel ridge regression validation error
  function krrData(r) {
    const f = (x) => Math.sin(3 * Math.PI * x) + 0.4 * x;
    const tr = Array.from({ length: 36 }, () => { const x = r(); return [x, f(x) + r.normal() * 0.25]; }), va = Array.from({ length: 60 }, () => { const x = r(); return [x, f(x) + r.normal() * 0.25]; });
    const err = (lw, ll) => { const w = 10 ** lw, lam = 10 ** ll, K = tr.map((a) => tr.map((b) => Math.exp(-((a[0] - b[0]) ** 2) / (2 * w * w)))); K.forEach((row, i) => (row[i] += lam)); const al = ml.solve(K, tr.map((t) => t[1])); return Math.sqrt(ml.mean(va.map((v) => (sum(tr.map((t, i) => al[i] * Math.exp(-((v[0] - t[0]) ** 2) / (2 * w * w)))) - v[1]) ** 2))); };
    return err;
  }
  const LW = [-2.3, 0], LL = [-6, 0];
  R({
    id: "ml-grid-random", svg: true, group: "Machine Learning", title: "Grid search vs random search",
    link: ML + "07_Hyperparameter_Tuning/01_Grid_and_Random_Search/", steps: 50, rate: 4, seed: 9,
    params: [{ id: "n", label: "trials (budget)", min: 4, max: 25, step: 1, value: 9 }],
    phases: [
      { name: "The validation-error landscape", text: "Each spot is one setting of two hyperparameters of a kernel ridge model: the <b>kernel width</b> (up) and the <b>regularisation strength λ</b> (across). Colour = validation error, computed for real (dark green = low error). Width matters a lot; λ hardly matters." },
      { name: "Try the settings", text: "Both methods get the same number of trials. <b>Grid search</b> tries an even lattice. <b>Random search</b> samples points at random." },
      { name: "Compare", text: "With a 3 × 3 grid, only <b>3 different widths</b> are ever tried, because the grid repeats them for each λ. Random search tries a new width every time (ticks on the right edge), so it covers the parameter that matters much more densely for the same budget. On this smooth landscape both still land close to the best; when the good region is narrow, a grid can miss it completely." },
    ],
    phase: byK([0, 8, 40]),
    init(S, r) {
      const err = krrData(r), G = 22;
      S.G = G; S.surf = []; for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) S.surf.push(err(lerp(LW[0], LW[1], (G - 1 - j + 0.5) / G), lerp(LL[0], LL[1], (i + 0.5) / G)));
      S.lo = Math.min(...S.surf); S.hi = Math.min(Math.max(...S.surf), S.lo * 4);
      const n = S.params.n, g = Math.max(2, Math.round(Math.sqrt(n)));
      S.grid = []; for (let a = 0; a < g; a++) for (let b = 0; b < g; b++) if (S.grid.length < n) S.grid.push([lerp(LW[0], LW[1], (a + 0.5) / g), lerp(LL[0], LL[1], (b + 0.5) / g)]);
      S.rand = Array.from({ length: n }, () => [lerp(LW[0], LW[1], r()), lerp(LL[0], LL[1], r())]);
      S.gE = S.grid.map((p) => err(p[0], p[1])); S.rE = S.rand.map((p) => err(p[0], p[1]));
      S.best = (E, upto) => Math.min(...E.slice(0, Math.max(1, upto)));
    },
    shown(S, k) { return k < 8 ? 0 : Math.min(S.params.n, Math.floor(((k - 8) / 30) * S.params.n) + 1); },
    readouts(S, k) { const s = this.shown(S, k); return [["trials used", s], ["best grid error", s ? S.best(S.gE, s).toFixed(3) : "-"], ["best random error", s ? S.best(S.rE, s).toFixed(3) : "-"], ["distinct widths tried: grid / random", `${new Set(S.grid.slice(0, s).map((p) => p[0].toFixed(3))).size} / ${s}`], ["lowest error anywhere on the map", S.lo.toFixed(3)]]; },
    draw(V, S, k) {
      const s = this.shown(S, k);
      const panel = (x0, title, pts, E) => {
        const P = V.plot({ x: x0, y: 30, w: 250, h: 250, xr: LL, yr: LW });
        const cw = 250 / S.G;
        P.axes({ xl: "log₁₀ λ (regularisation)", yl: "log₁₀ kernel width", xt: [-6, -3, 0], yt: [-2, -1, 0], grid: false });
        S.surf.forEach((e, i) => V.rect(x0 + (i % S.G) * cw, 30 + Math.floor(i / S.G) * cw, cw + 0.5, cw + 0.5, "green", { rx: 0, opacity: 0.05 + 0.7 * clamp((S.hi - e) / (S.hi - S.lo), 0, 1) ** 1.5 }));
        V.text(x0 + 125, 16, title, "ink", { bold: true, size: 12, anchor: "middle" });
        pts.slice(0, s).forEach((p, i) => { V.dot(P.X(p[1]), P.Y(p[0]), 5, "purple"); V.line(x0 + 252, P.Y(p[0]), x0 + 262, P.Y(p[0]), "purple", 2); });
        if (s) { const bi = E.slice(0, s).indexOf(S.best(E, s)); const p = pts[bi]; V.circle(P.X(p[1]), P.Y(p[0]), 10, "orange", { ring: true, w: 3 }); }
      };
      panel(50, "grid search", S.grid, S.gE); panel(370, "random search", S.rand, S.rE);
      V.text(320, 334, "orange ring = best trial so far · ticks on the right edge = widths tried", "faint", { size: 10, anchor: "middle" });
    },
  });

  // ======================================================== TUNING 2. Bayesian optimisation
  R({
    id: "ml-bayes-opt", svg: true, group: "Machine Learning", title: "Bayesian optimisation: a surrogate model chooses the next trial",
    link: ML + "07_Hyperparameter_Tuning/02_Bayesian_Optimisation/", steps: 44, rate: 3, seed: 9,
    phases: [
      { name: "Start with a few trials", text: "We want the kernel width with the lowest validation error, but every trial costs a full training run. We start with 2 trials (dots). The dashed grey curve is the true error, hidden from the optimiser; it is drawn only for you." },
      { name: "Fit a surrogate, pick the next trial", text: "A <b>Gaussian process</b> guesses the error everywhere (purple line) with an uncertainty band. The <b>expected improvement</b> (bottom) is high where the guess is low <b>or</b> very uncertain. The next trial goes to its peak." },
      { name: "Converge with few trials", text: "Each new result updates the surrogate. Within about 10 trials the search homes in on the best width, without trying every value." },
    ],
    phase: byK([0, 4, 32]),
    init(S, r) {
      const err = krrData(r), N = 120; S.xs = Array.from({ length: N }, (_, i) => lerp(LW[0], LW[1], i / (N - 1)));
      S.true = S.xs.map((x) => err(x, -3)); const mu0 = ml.mean(S.true), sd0 = ml.std(S.true);
      const kern = (a, b) => Math.exp(-((a - b) ** 2) / (2 * 0.25 * 0.25));
      let obs = [[S.xs[15], S.true[15]], [S.xs[100], S.true[100]]]; S.iters = [];
      for (let it = 0; it < 10; it++) {
        const X = obs.map((o) => o[0]), Y = obs.map((o) => (o[1] - mu0) / sd0), K = X.map((a) => X.map((b) => kern(a, b))); K.forEach((row, i) => (row[i] += 1e-6));
        const al = ml.solve(K, Y), best = Math.min(...Y);
        const mu = [], sd = [], ei = [];
        S.xs.forEach((x) => { const ks = X.map((a) => kern(a, x)), m = ml.dot(ks, al), v = Math.max(1e-9, 1 - ml.dot(ks, ml.solve(K, ks))), s = Math.sqrt(v), z = (best - m) / s, cdf = 0.5 * (1 + erf(z / Math.SQRT2)), pdf = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI); mu.push(m * sd0 + mu0); sd.push(s * sd0); ei.push(Math.max(0, (best - m) * cdf + s * pdf)); });
        const nx = ml.argmax(ei); S.iters.push({ obs: obs.map((o) => o.slice()), mu, sd, ei, next: nx });
        obs = obs.concat([[S.xs[nx], S.true[nx]]]);
      }
      S.trueBest = Math.min(...S.true);
    },
    it(k) { return Math.min(9, Math.floor(k / 4)); },
    readouts(S, k) { const I = S.iters[this.it(k)], b = Math.min(...I.obs.map((o) => o[1])); return [["trials so far", I.obs.length], ["best error found", b.toFixed(4)], ["true best (hidden)", S.trueBest.toFixed(4)], ["next trial: log₁₀ width", S.xs[I.next].toFixed(2)]]; },
    draw(V, S, k) {
      const I = S.iters[this.it(k)], ylo = Math.min(...S.true) * 0.8, yhi = Math.max(...S.true) * 1.1;
      const P = V.plot({ x: 60, y: 16, w: 540, h: 200, xr: LW, yr: [ylo, yhi] }).axes({ yl: "validation error", xt: [], grid: false });
      if (k >= 4) V.path(`M ${S.xs.map((x, i) => `${P.X(x)} ${P.cy(I.mu[i] + 2 * I.sd[i])}`).join(" L ")} L ${S.xs.slice().reverse().map((x, i) => `${P.X(x)} ${P.cy(I.mu[S.xs.length - 1 - i] - 2 * I.sd[S.xs.length - 1 - i])}`).join(" L ")} Z`, "purple", 1, { fill: true, opacity: 0.13 });
      V.polyline(S.xs.map((x, i) => [P.X(x), P.cy(S.true[i])]), "faint", 1.5, { "stroke-dasharray": "5 4" });
      if (k >= 4) V.polyline(S.xs.map((x, i) => [P.X(x), P.cy(I.mu[i])]), "purple", 2.5);
      I.obs.forEach((o, i) => V.dot(P.X(o[0]), P.cy(o[1]), 5.5, i === I.obs.length - 1 && k >= 4 ? "orange" : "ink"));
      const E = V.plot({ x: 60, y: 250, w: 540, h: 80, xr: LW, yr: [0, Math.max(1e-9, ...I.ei) * 1.1] }).axes({ xl: "log₁₀ kernel width", yl: "exp. improvement", xt: [-2, -1.5, -1, -0.5, 0], grid: false });
      if (k >= 4) { V.polyline(S.xs.map((x, i) => [E.X(x), E.Y(I.ei[i])]), "green", 2); V.line(E.X(S.xs[I.next]), E.y, E.X(S.xs[I.next]), E.y + E.h, "orange", 2, { "stroke-dasharray": "4 3" }); V.line(P.X(S.xs[I.next]), P.y, P.X(S.xs[I.next]), P.y + P.h, "orange", 1, { "stroke-dasharray": "4 3" }); V.label(E.X(S.xs[I.next]), E.y - 6, "next trial", "orange", { size: 10 }); }
    },
  });
  function erf(x) { const t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; }

  // ======================================================== TUNING 3. Successive halving
  R({
    id: "ml-successive-halving", svg: true, group: "Machine Learning", title: "Successive halving: spend the budget on the promising settings",
    link: ML + "07_Hyperparameter_Tuning/03_Successive_Halving/", steps: 52, rate: 4, seed: 6,
    phases: [
      { name: "27 settings, tiny budget each", text: "27 settings of learning rate and regularisation for a logistic regression. Each one trains for only <b>3 steps</b>, and we measure its validation loss." },
      { name: "Keep the best third, triple the budget", text: "Drop the worst two thirds. The 9 survivors train to <b>9 steps</b>, then 3 survivors to <b>27</b>, then the last one to <b>81</b>. Faded curves were stopped early." },
      { name: "Same winner, far less compute", text: "Training all 27 settings to 81 steps would cost 2,187 steps. Successive halving spends only 243, and its winner's loss comes within about 1% of the best setting found by the full search. The risk: a slow starter can be dropped too early." },
    ],
    phase: byK([0, 10, 44]),
    init(S, r) {
      const gen = (n) => Array.from({ length: n }, () => { const y = r() < 0.5 ? 1 : 0; return [1, (y ? 0.6 : -0.6) + r.normal() * 1.1, (y ? 0.4 : -0.4) + r.normal() * 1.1, y]; });
      const tr = gen(120), va = gen(300), lrs = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5], l2s = [0, 0.1, 1];
      S.cfg = []; lrs.forEach((lr) => l2s.forEach((l2) => S.cfg.push({ lr, l2 })));
      const vloss = (w) => ml.mean(va.map((q) => { const p = clamp(ml.sigmoid(ml.dot(w, q.slice(0, 3))), 1e-6, 1 - 1e-6); return -(q[3] ? Math.log(p) : Math.log(1 - p)); }));
      S.cfg.forEach((c) => { const h = ml.logreg(tr.map((q) => q.slice(0, 3)), tr.map((q) => q[3]), { lr: c.lr, steps: 81, l2: c.l2 }); c.curve = h.map(vloss); });
      S.rungs = [3, 9, 27, 81]; let alive = S.cfg.map((_, i) => i); S.stop = S.cfg.map(() => 81);
      S.rungs.forEach((b, ri) => { if (ri === 3) return; const keep = alive.slice().sort((a, c) => S.cfg[a].curve[b] - S.cfg[c].curve[b] || a - c).slice(0, alive.length / 3); alive.forEach((i) => { if (!keep.includes(i)) S.stop[i] = b; }); alive = keep; });
      S.win = alive[0]; S.full = S.cfg.map((c, i) => [c.curve[81], i]).sort((a, b) => a[0] - b[0])[0][1];
      S.ymax = 0.72; S.ymin = Math.min(...S.cfg.map((c) => Math.min(...c.curve)));
    },
    rung(k) { return k < 10 ? 0 : Math.min(3, Math.floor((k - 10) / 9) + 1); },
    readouts(S, k) { const ru = this.rung(k), b = S.rungs[ru], alive = S.stop.filter((s) => s >= b).length; const used = S.cfg.reduce((s, c, i) => s + Math.min(S.stop[i], b), 0); const w = S.cfg[S.win], fb = S.cfg[S.full]; return [["budget per survivor", `${b} steps`], ["settings still running", alive], ["steps used so far", used], ["winner: learning rate, L2", ru === 3 ? `${w.lr}, ${w.l2}` : "-"], ["winner vs full-search best loss", ru === 3 ? `${w.curve[81].toFixed(4)} vs ${fb.curve[81].toFixed(4)}` : "-"]]; },
    draw(V, S, k) {
      const ru = this.rung(k), b = S.rungs[ru], lx = (t) => Math.log(t + 1) / Math.log(82);
      const P = V.plot({ x: 60, y: 20, w: 400, h: 270, xr: [0, 1], yr: [S.ymin - 0.01, S.ymax] }).axes({ yl: "validation log loss", xt: [] });
      V.text(P.x + P.w / 2, P.y + P.h + 34, "training steps (log scale)", "faint", { size: 11, anchor: "middle" });
      S.rungs.forEach((rb, i) => { V.line(P.X(lx(rb)), P.y, P.X(lx(rb)), P.y + P.h, i <= ru ? "purple" : "grid", 1, { "stroke-dasharray": "4 4" }); V.text(P.X(lx(rb)), P.y + P.h + 12, String(rb), i <= ru ? "purple" : "faint", { size: 10, anchor: "middle", bold: i <= ru }); });
      S.cfg.forEach((c, i) => { const end = Math.min(S.stop[i], b), alive = S.stop[i] >= b; V.polyline(c.curve.slice(0, end + 1).map((v, t) => [P.X(lx(t)), P.cy(v)]), i === S.win && ru === 3 ? "orange" : alive ? "blue" : "faint", i === S.win && ru === 3 ? 3 : alive ? 1.8 : 1, { opacity: alive ? 1 : 0.45 }); });
      const X0 = 490;
      V.text(X0, 30, "compute (training steps)", "ink", { bold: true, size: 11 });
      const used = S.cfg.reduce((s, c, i) => s + Math.min(S.stop[i], b), 0);
      V.text(X0, 56, "full grid", "faint", { size: 10 }); V.rect(X0, 64, 120, 12, "grid", { rx: 2 }); V.text(X0 + 124, 70, "2187", "faint", { size: 10, mono: true });
      V.text(X0, 94, "successive halving", "faint", { size: 10 }); V.rect(X0, 102, 120 * used / 2187, 12, "purple", { rx: 2 }); V.text(X0 + 124 * used / 2187 + 4, 108, String(used), "ink", { size: 10, mono: true });
      V.text(X0, 150, "survivors", "ink", { bold: true, size: 11 });
      [27, 9, 3, 1].forEach((n, i) => { V.text(X0, 172 + i * 22, `${S.rungs[i]} steps:`, i <= ru ? "ink" : "faint", { size: 10 }); for (let j = 0; j < n; j++) V.rect(X0 + 60 + (j % 14) * 5, 166 + i * 22 + Math.floor(j / 14) * 5, 4, 4, i <= ru ? "blue" : "grid", { rx: 1 }); });
    },
  });

  // ======================================================== REGULARISATION 1. Gradient descent variants
  R({
    id: "ml-gd-variants", svg: true, group: "Machine Learning", title: "Batch, stochastic and mini-batch gradient descent",
    link: ML + "08_Regularisation_and_Optimisation/01_Gradient_Descent_Variants/", steps: 60, rate: 6, seed: 3,
    params: [{ id: "lr", label: "learning rate", min: 0.02, max: 0.5, step: 0.01, value: 0.15, fmt: (v) => v.toFixed(2) }, { id: "mom", label: "momentum", min: 0, max: 0.9, step: 0.1, value: 0, fmt: (v) => v.toFixed(1) }],
    phases: [
      { name: "The loss landscape", text: "Fitting a line y = w·x + b. The contours show the mean squared error for every (w, b); the best line is at the centre (star). All three methods start at the same corner." },
      { name: "Three ways to take a step", text: "<b>Batch</b> GD (blue) uses all 80 rows per step: smooth but each step is expensive. <b>Stochastic</b> GD (orange) uses one row: cheap, noisy steps. <b>Mini-batch</b> (purple) uses 8 rows: the usual compromise." },
      { name: "Speed vs noise", text: "Per step, batch descends most steadily; SGD zig-zags and keeps jittering near the minimum unless the learning rate shrinks. Add <b>momentum</b> to smooth the path and speed up along the long valley." },
    ],
    phase: byK([0, 6, 40]),
    init(S, r) {
      S.data = Array.from({ length: 80 }, () => { const x = 2 * r(); return [x, 1.5 * x - 1 + r.normal() * 0.4]; });
      const L = (w, b, rows = S.data) => ml.mean(rows.map(([x, y]) => (w * x + b - y) ** 2));
      S.L = L; const ws = fitLin(S.data.map((d) => [d[0]]), S.data.map((d) => d[1])); S.opt = [ws[1], ws[0]];
      const run = (bs) => { let w = -1, b = 3.5, vw = 0, vb = 0; const path = [[w, b]]; let order = []; for (let t = 0; t < 60; t++) { if (order.length < bs) order = order.concat(ml.shuffle(r, S.data.map((_, i) => i))); const idx = order.splice(0, bs), rows = idx.map((i) => S.data[i]); const gw = ml.mean(rows.map(([x, y]) => 2 * (w * x + b - y) * x)), gb = ml.mean(rows.map(([x, y]) => 2 * (w * x + b - y))); vw = S.params.mom * vw - S.params.lr * gw; vb = S.params.mom * vb - S.params.lr * gb; w = clamp(w + vw, -50, 50); b = clamp(b + vb, -50, 50); path.push([w, b]); } return path; };
      S.paths = [run(80), run(1), run(8)];
    },
    readouts(S, k) { const t = Math.min(60, k); return [["step", t], ["loss: batch", S.L(...S.paths[0][t]).toFixed(3)], ["loss: stochastic (1 row)", S.L(...S.paths[1][t]).toFixed(3)], ["loss: mini-batch (8 rows)", S.L(...S.paths[2][t]).toFixed(3)], ["best possible loss", S.L(...S.opt).toFixed(3)]]; },
    draw(V, S, k, f) {
      const t = Math.min(60, k), P = V.plot({ x: 40, y: 14, w: 320, h: 300, xr: [-1.5, 3.5], yr: [-4, 4.5] }).axes({ xl: "slope w", yl: "intercept b", xt: [-1, 0, 1, 2, 3], yt: [-4, -2, 0, 2, 4] });
      const lmin = S.L(...S.opt);
      P.heat((w, b) => { const l = Math.log(S.L(w, b) / lmin); const band = Math.floor(l * 2.2); return [band % 2 ? "blue" : "purple", 0.05 + 0.18 * Math.max(0, 1 - l / 8)]; }, 50, 46);
      V.text(P.X(S.opt[0]), P.Y(S.opt[1]) + 1, "★", "ink", { size: 16, anchor: "middle" });
      const cols = ["blue", "orange", "purple"];
      if (k >= 6) S.paths.forEach((p, i) => { V.polyline(p.slice(0, t + 1).map(([w, b]) => P.clip(P.X(w), P.Y(b))), cols[i], i === 1 ? 1.4 : 2.2); const [w, b] = p[t]; V.dot(...P.clip(P.X(w), P.Y(b)), 5, cols[i]); });
      else V.dot(P.X(-1), P.Y(3.5), 6, "ink");
      const Q = V.plot({ x: 420, y: 30, w: 190, h: 200, xr: [0, 60], yr: [0, Math.log10(S.L(-1, 3.5) / lmin) + 0.2] }).axes({ xl: "step", yl: "log₁₀(loss ÷ best)", xt: [0, 30, 60], grid: false });
      V.text(420, 16, "loss per step", "ink", { bold: true, size: 11 });
      if (k >= 6) S.paths.forEach((p, i) => V.polyline(p.slice(0, t + 1).map(([w, b], j) => [Q.X(j), Q.cy(Math.log10(S.L(w, b) / lmin))]), cols[i], 1.8));
      [["batch (80 rows)", 0], ["stochastic (1 row)", 1], ["mini-batch (8 rows)", 2]].forEach(([nm, i]) => { V.rect(420, 270 + i * 20, 12, 4, cols[i]); V.text(438, 272 + i * 20, nm, "ink", { size: 11 }); });
    },
  });

  // ======================================================== REGULARISATION 2. Ridge, lasso, elastic net
  function penFit(X, y, lam, alpha, iters = 200) { // coordinate descent on standardised X: (1/2n)||y-Xw||² + lam(alpha|w|₁ + (1-alpha)/2 ||w||²)
    const n = X.length, d = X[0].length; let w = new Array(d).fill(0); const res = y.slice();
    for (let it = 0; it < iters; it++) for (let j = 0; j < d; j++) {
      let rho = 0; for (let i = 0; i < n; i++) rho += X[i][j] * (res[i] + X[i][j] * w[j]); rho /= n;
      const z = ml.mean(X.map((x) => x[j] * x[j])), nw = Math.sign(rho) * Math.max(0, Math.abs(rho) - lam * alpha) / (z + lam * (1 - alpha));
      for (let i = 0; i < n; i++) res[i] -= X[i][j] * (nw - w[j]); w[j] = nw;
    }
    return w;
  }
  const PEN = ["ridge (L2)", "lasso (L1)", "elastic net (½ L1 + ½ L2)"];
  R({
    id: "ml-ridge-lasso", svg: true, group: "Machine Learning", title: "Ridge, lasso and elastic net: shrinking the weights",
    link: ML + "08_Regularisation_and_Optimisation/02_Ridge_Lasso_Elastic_Net/", steps: 60, rate: 5, seed: 8,
    params: [{ id: "pen", label: "penalty", min: 0, max: 2, step: 1, value: 1, fmt: (v) => PEN[v] }],
    phases: [
      { name: "Weak penalty", text: "With a tiny λ the model is ordinary least squares: the weights are wherever the data puts them (centre of the ellipses, left)." },
      { name: "Raise λ", text: "The penalty pulls the weights towards 0. Geometrically, the solution is where the error ellipses first touch the penalty shape: a <b>circle</b> for ridge, a <b>diamond</b> for lasso. A diamond has corners on the axes, so lasso often lands exactly on one: a weight of <b>exactly 0</b>." },
      { name: "Paths of all weights", text: "Right: every weight as λ grows. Ridge shrinks them all smoothly but never to zero. Lasso sets them to zero one by one, which <b>selects features</b>. Elastic net mixes both and keeps groups of correlated features together." },
    ],
    phase: byK([0, 8, 30]),
    init(S, r) {
      const n = 80, d = 8, beta = [3, -2, 1.5, 0, 0, 0.8, 0, 0];
      const gen = (m) => Array.from({ length: m }, () => { const x = Array.from({ length: d }, () => r.normal()); x[1] = 0.7 * x[0] + 0.7 * x[1]; return [x, ml.dot(beta, x) + r.normal() * 2]; });
      const tr = gen(n), va = gen(200);
      const mu = [...Array(d).keys()].map((j) => ml.mean(tr.map((t) => t[0][j]))), sd = [...Array(d).keys()].map((j) => ml.std(tr.map((t) => t[0][j])));
      const zs = (x) => x.map((v, j) => (v - mu[j]) / sd[j]), ym = ml.mean(tr.map((t) => t[1]));
      const X = tr.map((t) => zs(t[0])), y = tr.map((t) => t[1] - ym), Xv = va.map((t) => zs(t[0]));
      S.lams = Array.from({ length: 60 }, (_, i) => 10 ** lerp(-2.5, 1, i / 59));
      const alpha = [0, 1, 0.5][S.params.pen];
      S.paths = S.lams.map((lam) => penFit(X, y, lam, alpha, 120));
      S.val = S.paths.map((w) => ml.mean(va.map((t, i) => (ml.dot(w, Xv[i]) + ym - t[1]) ** 2)));
      // 2-feature picture: features 0 and 2 only
      const X2 = X.map((x) => [x[0], x[2]]); S.X2 = X2; S.y2 = y;
      S.ols2 = penFit(X2, y, 1e-9, 0, 200); S.two = S.lams.map((lam) => penFit(X2, y, lam * 2, alpha, 150));
      S.loss2 = (w) => ml.mean(X2.map((x, i) => (ml.dot(w, x) - y[i]) ** 2)) / 2;
    },
    readouts(S, k) { const w = S.paths[k]; return [["λ", fmt(S.lams[k], 3)], ["weights exactly 0", `${w.filter((v) => Math.abs(v) < 1e-9).length} of 8`], ["validation MSE", S.val[k].toFixed(2)], ["best validation MSE at λ", fmt(S.lams[S.val.indexOf(Math.min(...S.val))], 3)]]; },
    draw(V, S, k) {
      const pen = S.params.pen, w2 = S.two[k];
      const P = V.plot({ x: 40, y: 20, w: 260, h: 260, xr: [-3, 3.5], yr: [-3, 3.5] }).axes({ xl: "weight 1", yl: "weight 2", xt: [-2, 0, 2], yt: [-2, 0, 2] });
      V.line(P.X(0), P.y, P.X(0), P.y + P.h, "faint", 1); V.line(P.x, P.Y(0), P.x + P.w, P.Y(0), "faint", 1);
      const lvl = S.loss2(w2), base = S.loss2(S.ols2);
      [1.0, 1.7].forEach((m) => { const L = base + (lvl - base) * m; const ptsC = []; for (let a = 0; a <= 64; a++) { const th = (a / 64) * 2 * Math.PI, dir = [Math.cos(th), Math.sin(th)]; let lo = 0, hi = 10; for (let it = 0; it < 30; it++) { const mid = (lo + hi) / 2; if (S.loss2([S.ols2[0] + mid * dir[0], S.ols2[1] + mid * dir[1]]) < L) lo = mid; else hi = mid; } ptsC.push([P.X(S.ols2[0] + lo * dir[0]), P.cy(S.ols2[1] + lo * dir[1])]); } V.polyline(ptsC, "blue", m === 1 ? 2 : 1, { opacity: m === 1 ? 1 : 0.5 }); });
      V.dot(P.X(S.ols2[0]), P.Y(S.ols2[1]), 4, "blue"); V.text(P.X(S.ols2[0]) + 8, P.Y(S.ols2[1]) - 8, "no penalty", "blue", { size: 10 });
      const l1 = Math.abs(w2[0]) + Math.abs(w2[1]), l2 = Math.hypot(w2[0], w2[1]);
      if (pen === 0 || pen === 2) { const rr = pen === 0 ? l2 : l2; V.el("circle", { cx: P.X(0), cy: P.Y(0), r: rr * (P.X(1) - P.X(0)), class: "s-orange", "stroke-width": 2, opacity: pen === 2 ? 0.5 : 1 }); }
      if (pen === 1 || pen === 2) V.poly([[P.X(l1), P.Y(0)], [P.X(0), P.Y(l1)], [P.X(-l1), P.Y(0)], [P.X(0), P.Y(-l1)]], "orange", { opacity: 0.18 });
      V.dot(P.X(w2[0]), P.Y(w2[1]), 6, "purple"); V.label(P.X(w2[0]) + 4, P.Y(w2[1]) + 18, "penalised solution", "purple", { size: 10, anchor: "start" });
      const Q = V.plot({ x: 370, y: 20, w: 240, h: 260, xr: [-2.5, 1], yr: [-2.5, 3.5] }).axes({ xl: "log₁₀ λ", yl: "weight", xt: [-2, -1, 0, 1], yt: [-2, 0, 2] });
      V.line(Q.x, Q.Y(0), Q.x + Q.w, Q.Y(0), "faint", 1);
      const palette = ["blue", "orange", "purple", "green", "red", "blue", "orange", "purple"];
      const zero = [3, 4, 6, 7];
      for (let j = 0; j < 8; j++) V.polyline(S.paths.map((w, i) => [Q.X(Math.log10(S.lams[i])), Q.cy(w[j])]), zero.includes(j) ? "faint" : palette[j], 1.8, { "stroke-dasharray": zero.includes(j) ? "4 3" : null });
      V.line(Q.X(Math.log10(S.lams[k])), Q.y, Q.X(Math.log10(S.lams[k])), Q.y + Q.h, "ink", 1.5);
      V.text(370, 316, "8 weights; dashed grey = the 4 noise features (true weight 0)", "faint", { size: 10 });
    },
  });

  // ======================================================== REGULARISATION 3. Early stopping
  R({
    id: "ml-early-stopping", svg: true, group: "Machine Learning", title: "Early stopping: stop training when validation error turns up",
    link: ML + "08_Regularisation_and_Optimisation/03_Early_Stopping/", steps: 60, rate: 5, seed: 13,
    params: [{ id: "pat", label: "patience (checks without improvement)", min: 1, max: 12, step: 1, value: 5 }],
    phases: [
      { name: "Learning the shape", text: "A flexible model (30 bumps) is trained by gradient descent. At first it learns the broad shape and both errors fall." },
      { name: "Starting to memorise", text: "Later, gradient descent starts fitting the <b>noise</b> in the 20 training points: training error keeps falling, validation error turns up." },
      { name: "Stop and roll back", text: "Early stopping watches the validation error. When it has not improved for <b>patience</b> checks in a row, training stops and the weights from the best check are restored (green line)." },
    ],
    init(S, r) {
      const f = (x) => Math.sin(2 * Math.PI * x);
      S.tr = Array.from({ length: 20 }, () => { const x = r(); return [x, f(x) + r.normal() * 0.3]; }); S.va = Array.from({ length: 100 }, () => { const x = r(); return [x, f(x) + r.normal() * 0.3]; });
      const C = Array.from({ length: 30 }, (_, i) => i / 29), phi = (x) => C.map((c) => Math.exp(-((x - c) ** 2) / (2 * 0.04 * 0.04)));
      S.phi = phi; const Ptr = S.tr.map((t) => phi(t[0])), Pva = S.va.map((t) => phi(t[0]));
      let w = new Array(30).fill(0); S.snap = []; const checks = Array.from({ length: 60 }, (_, i) => Math.round(10 ** lerp(0, 4.6, i / 59)));
      let ep = 0; const lr = 0.08;
      checks.forEach((c) => { while (ep < c) { const g = new Array(30).fill(0); Ptr.forEach((p, i) => { const e = ml.dot(w, p) - S.tr[i][1]; p.forEach((v, j) => (g[j] += (2 * e * v) / 20)); }); w = w.map((v, j) => v - lr * g[j]); ep++; } S.snap.push({ ep: c, w: w.slice(), tr: ml.mean(Ptr.map((p, i) => (ml.dot(w, p) - S.tr[i][1]) ** 2)), va: ml.mean(Pva.map((p, i) => (ml.dot(w, p) - S.va[i][1]) ** 2)) }); });
      let best = 0, since = 0; S.stopAt = 59;
      for (let i = 1; i < 60; i++) { if (S.snap[i].va < S.snap[best].va) { best = i; since = 0; } else if (++since >= S.params.pat) { S.stopAt = i; break; } }
      S.best = best; S.trueBest = S.snap.reduce((b, s, i) => (s.va < S.snap[b].va ? i : b), 0);
    },
    phase(S, k) { return k <= S.trueBest ? 0 : k <= S.stopAt ? 1 : 2; },
    readouts(S, k) { const s = S.snap[k]; return [["epoch", s.ep], ["training MSE", s.tr.toFixed(3)], ["validation MSE", s.va.toFixed(3)], ["early stopping stops at epoch", S.snap[S.stopAt].ep], ["weights restored from epoch", S.snap[S.best].ep]]; },
    draw(V, S, k) {
      const s = S.snap[k], P = V.plot({ x: 40, y: 20, w: 280, h: 280, xr: [0, 1], yr: [-2, 2] }).axes({ xl: "x", yl: "y", yt: [-2, 0, 2] });
      S.va.forEach((t) => V.dot(P.X(t[0]), P.Y(t[1]), 2.2, "faint"));
      S.tr.forEach((t) => V.dot(P.X(t[0]), P.Y(t[1]), 4.5, "blue"));
      P.curve((x) => ml.dot(s.w, S.phi(x)), "purple", 2.5, 200);
      if (k > S.stopAt) P.curve((x) => ml.dot(S.snap[S.best].w, S.phi(x)), "green", 2.5, 200);
      const ys = S.snap.flatMap((v) => [v.tr, v.va]), Q = V.plot({ x: 380, y: 20, w: 230, h: 240, xr: [0.5, 5], yr: [Math.log10(Math.min(...ys)) - 0.1, Math.log10(Math.max(...ys)) + 0.1] }).axes({ xl: "epoch (log₁₀)", yl: "log₁₀ MSE", xt: [1, 2, 3, 4, 5], grid: false });
      V.polyline(S.snap.slice(0, k + 1).map((v) => [Q.X(Math.log10(v.ep)), Q.Y(Math.log10(v.tr))]), "blue", 2); V.polyline(S.snap.slice(0, k + 1).map((v) => [Q.X(Math.log10(v.ep)), Q.Y(Math.log10(v.va))]), "orange", 2);
      if (k >= S.stopAt) { V.line(Q.X(Math.log10(S.snap[S.stopAt].ep)), Q.y, Q.X(Math.log10(S.snap[S.stopAt].ep)), Q.y + Q.h, "red", 1.5, { "stroke-dasharray": "4 3" }); V.label(Q.X(Math.log10(S.snap[S.stopAt].ep)), Q.y + 10, "stop", "red", { size: 10 }); V.dot(Q.X(Math.log10(S.snap[S.best].ep)), Q.Y(Math.log10(S.snap[S.best].va)), 5, "green"); }
      V.text(386, 300, "training", "blue", { size: 11, bold: true }); V.text(456, 300, "validation", "orange", { size: 11, bold: true }); V.text(536, 300, "restored", "green", { size: 11, bold: true });
    },
  });

  // ======================================================== INTERPRETABILITY shared data: house prices
  const HF = ["size", "rooms", "age", "distance", "noise"];
  const houses = (r, n) => Array.from({ length: n }, () => { const size = r(), rooms = clamp(size + r.normal() * 0.12, 0, 1), age = r(), dist = r(), noise = r(); return [[size, rooms, age, dist, noise], 50 + 120 * size - 40 * dist - 25 * age * (1 - 0.6 * size) + 18 * Math.sin(6 * dist) + r.normal() * 8]; });

  // ======================================================== INTERPRETABILITY 1. Permutation importance
  R({
    id: "ml-permutation-importance", svg: true, group: "Machine Learning", title: "Permutation importance: shuffle a column, see how much the score drops",
    link: ML + "09_Model_Interpretability/01_Permutation_Importance/", steps: 60, rate: 4, seed: 40,
    phases: [
      { name: "A trained model", text: "A boosted-tree model predicts house prices from 5 features. Its test R² is the reference score." },
      { name: "Shuffle one column", text: "Randomly <b>shuffle</b> one column of the test table. That breaks the link between this feature and the price but keeps its values realistic. Score the model again: a big drop means the model relied on the feature." },
      { name: "Importance = drop in score", text: "Repeat for every feature (averaged over 5 shuffles). <b>noise</b> scores about 0. Note <b>rooms</b>: it is strongly tied to size, so shuffling it hurts little, because the model can lean on size. Correlated features share importance." },
    ],
    phase: byK([0, 6, 50]),
    init(S, r) {
      const tr = houses(r, 250), te = houses(r, 150);
      S.model = gbFit(tr.map((t) => t[0]), tr.map((t) => t[1]), { trees: 35, lr: 0.25, depth: 3 });
      S.te = te; S.base = r2(te.map((t) => t[1]), te.map((t) => S.model(t[0])));
      S.perm = HF.map(() => []); S.imp = HF.map((_, j) => { let d = 0; for (let rep = 0; rep < 5; rep++) { const col = ml.shuffle(r, te.map((t) => t[0][j])); if (rep === 0) S.perm[j] = col; d += S.base - r2(te.map((t) => t[1]), te.map((t, i) => S.model(t[0].map((v, jj) => (jj === j ? col[i] : v))))); } return d / 5; });
    },
    cur(k) { return k < 6 ? -1 : Math.min(4, Math.floor((k - 6) / 9)); },
    readouts(S, k) { const c = this.cur(k); return [["test R², nothing shuffled", S.base.toFixed(3)], ["shuffling", c < 0 ? "-" : HF[c]], ["importance (R² drop)", c < 0 ? "-" : S.imp[c].toFixed(3)]]; },
    draw(V, S, k, f) {
      const c = this.cur(k), rows = S.te.slice(0, 9), t = k < 6 ? 0 : ease(clamp(((k - 6) % 9 + f) / 4, 0, 1));
      V.text(16, 16, "test table (first 9 rows)", "ink", { bold: true, size: 12 });
      HF.forEach((h, j) => V.text(30 + j * 54, 40, h, j === c ? "orange" : "faint", { size: 10, bold: j === c, anchor: "middle" }));
      V.text(300, 40, "price", "faint", { size: 10, anchor: "middle" });
      rows.forEach((row, i) => { const y = 62 + i * 24; row[0].forEach((v, j) => { const val = j === c ? lerp(v, S.perm[j][i], t) : v; V.rect(10 + j * 54, y - 9, 40, 18, j === c ? "orange" : "grid", { rx: 3, opacity: j === c ? 0.25 : 1 }); V.text(30 + j * 54, y, val.toFixed(2), "ink", { size: 10, mono: true, anchor: "middle" }); }); V.text(300, y, row[1].toFixed(0), "ink", { size: 10, mono: true, anchor: "middle" }); });
      if (c >= 0) V.text(160, 290, `"${HF[c]}" shuffled: its link to price is broken`, "orange", { size: 11, anchor: "middle" });
      V.text(370, 16, "importance = drop in test R²", "ink", { bold: true, size: 12 });
      const mx = Math.max(...S.imp);
      HF.forEach((h, j) => { const y = 52 + j * 46, on = k >= 50 || j < c || (j === c && t > 0.9); V.text(370, y, h, "ink", { size: 12, bold: j === c }); if (on) { V.rect(440, y - 9, 150 * Math.max(0, S.imp[j]) / mx, 18, j === c ? "orange" : "purple", { rx: 3 }); V.text(446 + 150 * Math.max(0, S.imp[j]) / mx, y, S.imp[j].toFixed(3), "faint", { size: 10, mono: true }); } });
    },
  });

  // ======================================================== INTERPRETABILITY 2. PDP and ICE
  R({
    id: "ml-pdp-ice", svg: true, group: "Machine Learning", title: "Partial dependence and ICE curves: what happens if one feature changes?",
    link: ML + "09_Model_Interpretability/02_PDP_and_ICE/", steps: 45, rate: 4, seed: 40,
    params: [{ id: "f", label: "feature", min: 0, max: 3, step: 1, value: 2, fmt: (v) => HF[v] }],
    phases: [
      { name: "One house, one feature (ICE)", text: "Take one house. Keep all its features fixed except one, slide that one from low to high, and record the model's prediction. That line is an <b>ICE</b> curve (individual conditional expectation)." },
      { name: "Many houses", text: "Draw one ICE line for each of 30 houses. Lines are coloured by house <b>size</b>. If they are parallel, the feature acts the same for everyone; if they fan out, it <b>interacts</b> with other features." },
      { name: "Average = PDP", text: "The thick line is the average of all ICE lines: the <b>partial dependence plot</b>. For <i>age</i>, the model has learned that small houses (blue) lose about twice as much value with age as big ones (orange: see the readout); the PDP averages that difference away, which is why ICE lines are worth a look." },
    ],
    phase: byK([0, 10, 30]),
    init(S, r) {
      const tr = houses(r, 250); S.model = gbFit(tr.map((t) => t[0]), tr.map((t) => t[1]), { trees: 35, lr: 0.25, depth: 3 });
      S.rows = tr.slice(0, 30).map((t) => t[0]); S.grid = Array.from({ length: 21 }, (_, i) => i / 20);
      S.ice = S.rows.map((x) => S.grid.map((g) => S.model(x.map((v, j) => (j === S.params.f ? g : v)))));
      S.pdp = S.grid.map((_, i) => ml.mean(S.ice.map((l) => l[i])));
    },
    readouts(S) { const p = S.pdp, spread = ml.mean(S.ice.map((l) => l[l.length - 1] - l[0])); const ch = (big) => ml.mean(S.ice.filter((_, i) => (S.rows[i][0] > 0.5) === big).map((l) => l[l.length - 1] - l[0]));
      return [["feature", HF[S.params.f]], ["PDP at low → high", `${p[0].toFixed(1)} → ${p[p.length - 1].toFixed(1)}`], ["average change (ICE)", spread.toFixed(1)], ["change: small / big houses", `${ch(false).toFixed(1)} / ${ch(true).toFixed(1)}`]]; },
    draw(V, S, k) {
      const all = S.ice.flat(), P = V.plot({ x: 60, y: 20, w: 400, h: 290, xr: [0, 1], yr: [Math.min(...all) - 5, Math.max(...all) + 5] }).axes({ xl: HF[S.params.f] + " (scaled 0 to 1)", yl: "predicted price", xt: [0, 0.5, 1] });
      const nShow = k < 10 ? 1 : Math.min(30, 1 + Math.floor((k - 10) * 1.6));
      S.ice.slice(0, nShow).forEach((l, i) => { const sz = S.rows[i][0]; V.polyline(l.map((v, j) => [P.X(S.grid[j]), P.Y(v)]), sz > 0.5 ? "orange" : "blue", i === 0 && k < 10 ? 2.5 : 1.2, { opacity: k < 10 ? 1 : 0.55 }); });
      if (k < 10) { const x = S.rows[0]; V.dot(P.X(x[S.params.f]), P.Y(S.model(x)), 6, "ink"); V.label(P.X(x[S.params.f]), P.Y(S.model(x)) - 14, "this house as it is", "ink", { size: 10 }); }
      if (k >= 30) V.polyline(S.pdp.map((v, j) => [P.X(S.grid[j]), P.Y(v)]), "purple", 4.5);
      V.text(490, 40, "lines", "ink", { bold: true, size: 12 });
      V.rect(490, 60, 14, 4, "blue"); V.text(510, 62, "small house", "ink", { size: 11 }); V.rect(490, 82, 14, 4, "orange"); V.text(510, 84, "big house", "ink", { size: 11 }); V.rect(490, 104, 14, 5, "purple"); V.text(510, 106, "PDP (average)", "ink", { size: 11 });
    },
  });

  // ======================================================== INTERPRETABILITY 3. Shapley values
  R({
    id: "ml-shapley", svg: true, group: "Machine Learning", title: "Shapley values (SHAP): fair credit for each feature",
    link: ML + "09_Model_Interpretability/03_SHAP_Values/", steps: 54, rate: 3, seed: 40,
    params: [{ id: "row", label: "house to explain", min: 0, max: 19, step: 1, value: 3 }],
    phases: [
      { name: "Coalitions", text: "Which features get credit for this prediction? Try every <b>coalition</b> (subset) of the 4 features. For each one, predict using the house's real values for the features in the coalition and typical values (averaged over 60 background houses) for the rest." },
      { name: "Marginal contributions", text: "A feature's contribution in one ordering is how much the prediction changes when it joins. Its <b>Shapley value</b> is the average contribution over all orderings: the only fair split that adds up exactly." },
      { name: "Waterfall", text: "Start at the <b>base value</b> (average prediction) and add each feature's Shapley value: you land exactly on this house's prediction. Red pushes the price up, blue pushes it down." },
    ],
    phase: byK([0, 22, 38]),
    init(S, r) {
      const tr = houses(r, 250).map((t) => [t[0].slice(0, 4), t[1]]);
      S.model = gbFit(tr.map((t) => t[0]), tr.map((t) => t[1]), { trees: 35, lr: 0.25, depth: 3 });
      S.bg = tr.slice(100, 160).map((t) => t[0]); S.x = tr[S.params.row][0];
      const d = 4, v = new Array(16);
      for (let m = 0; m < 16; m++) v[m] = ml.mean(S.bg.map((b) => S.model(b.map((bv, j) => (m >> j & 1 ? S.x[j] : bv)))));
      S.v = v; const fact = [1, 1, 2, 6, 24];
      S.phi = [0, 1, 2, 3].map((j) => { let s = 0; for (let m = 0; m < 16; m++) if (!(m >> j & 1)) { const sz = [0, 1, 2, 3].filter((i) => m >> i & 1).length; s += (fact[sz] * fact[d - sz - 1] / fact[d]) * (v[m | (1 << j)] - v[m]); } return s; });
      S.base = v[0]; S.pred = S.model(S.x);
    },
    readouts(S) { return [["base value (average prediction)", S.base.toFixed(1)], ["this house's prediction", S.pred.toFixed(1)], ["sum of Shapley values", sum(S.phi).toFixed(1)], ["base + sum", (S.base + sum(S.phi)).toFixed(1)]]; },
    draw(V, S, k) {
      const names = HF.slice(0, 4), set = (m) => names.filter((_, j) => m >> j & 1);
      if (k < 38) {
        const levels = [[0], [1, 2, 4, 8], [3, 5, 6, 9, 10, 12], [7, 11, 13, 14], [15]], shown = k < 22 ? Math.floor(k * 16 / 20) : 16; let cnt = 0;
        const pos = {};
        levels.forEach((L, li) => L.forEach((m, i) => { const x = 320 + (i - (L.length - 1) / 2) * 104, y = 26 + li * 64; pos[m] = [x, y]; }));
        if (k >= 22) { const j = Math.min(3, Math.floor((k - 22) / 4)); for (let m = 0; m < 16; m++) if (!(m >> j & 1)) V.line(pos[m][0], pos[m][1] + 14, pos[m | (1 << j)][0], pos[m | (1 << j)][1] - 14, "orange", 1.5, { opacity: 0.7 }); V.text(20, 330, `edges = adding "${names[j]}" to a coalition; its Shapley value is the weighted average of these jumps: ${S.phi[j] >= 0 ? "+" : ""}${S.phi[j].toFixed(1)}`, "orange", { size: 11 }); }
        levels.forEach((L) => L.forEach((m) => { if (cnt++ >= shown) return; const [x, y] = pos[m]; V.box(x - 50, y - 14, 100, 28, m === 0 || m === 15 ? "purple" : "faint", { rx: 6 }); V.text(x, y - 4, m ? set(m).map((s) => s.slice(0, 4)).join("+") : "{ } (nothing)", "ink", { size: 9, anchor: "middle" }); V.text(x, y + 7, S.v[m].toFixed(1), "purple", { size: 10, anchor: "middle", mono: true, bold: true }); }));
        return;
      }
      const vals = [S.base]; S.phi.forEach((p) => vals.push(vals[vals.length - 1] + p));
      const lo = Math.min(...vals) - 5, hi = Math.max(...vals) + 5;
      const P = V.plot({ x: 150, y: 30, w: 440, h: 260, xr: [lo, hi], yr: [0, 6] }).axes({ xl: "predicted price", grid: false, frame: false });
      V.text(630, 16, "waterfall: from the average to this house", "ink", { bold: true, size: 12, anchor: "end" });
      V.line(P.X(S.base), P.y, P.X(S.base), P.y + P.h, "faint", 1, { "stroke-dasharray": "4 3" }); V.text(P.X(S.base), P.y + P.h + 24, `base ${S.base.toFixed(1)}`, "faint", { size: 10, anchor: "middle" });
      S.phi.forEach((p, j) => { const y = P.Y(5 - j) - 12, a = vals[j], b = vals[j + 1]; V.text(140, y + 12, `${names[j]} = ${S.x[j].toFixed(2)}`, "ink", { size: 11, anchor: "end" }); V.rect(P.X(Math.min(a, b)), y, Math.abs(P.X(b) - P.X(a)), 24, p >= 0 ? "red" : "blue", { rx: 3 }); V.text(P.X(Math.max(a, b)) + 6, y + 12, `${p >= 0 ? "+" : ""}${p.toFixed(1)}`, p >= 0 ? "red" : "blue", { size: 11, bold: true }); });
      V.line(P.X(S.pred), P.y, P.X(S.pred), P.y + P.h, "purple", 2); V.label(P.X(S.pred), P.y - 6, `prediction ${S.pred.toFixed(1)}`, "purple", { size: 10, bold: true });
    },
  });
})();
