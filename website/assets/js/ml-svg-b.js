/* Machine Learning visuals, part B: ensemble learning and unsupervised learning.
 * SVG scenes drawn with viz-kit.js; every number on screen is computed here from seeded data. */
(function () {
  "use strict";
  const R = window.ASCII.register, { ml, clamp, lerp, ease, fmt } = window.VIZ;
  const ML = "02_Machine_Learning/";
  const CL = ["blue", "orange", "purple", "green", "red"];
  const byK = (cuts) => (S, k) => { let p = 0; cuts.forEach((c, i) => { if (k >= c) p = i; }); return p; };
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const circleData = (r, n, noise = 0) => Array.from({ length: n }, () => { const x = r(), y = r(); let c = (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.085 ? 1 : 0; if (r() < noise) c = 1 - c; return [x, y, c]; });
  const moons = (r, n, sd = 0.06) => Array.from({ length: n }, (_, i) => {
    const c = i % 2, a = Math.PI * r();
    const x = c ? 0.5 + 0.28 * (1 - Math.cos(a)) - 0.14 : 0.36 + 0.28 * Math.cos(a) - 0.0;
    const y = c ? 0.53 - 0.28 * Math.sin(a) : 0.4 + 0.28 * Math.sin(a);
    return [clamp(x - 0.08 + r.normal() * sd, 0.02, 0.98), clamp(y + r.normal() * sd, 0.02, 0.98), c];
  });
  const treePred = (t, p) => ml.leaf(t, p).pop().pred;
  const treeProb = (t, p) => { const nd = ml.leaf(t, p).pop(); return (nd.counts[1] + 0.5) / (nd.counts[0] + nd.counts[1] + 1); };

  // Draw a binary tree diagram (nodes with order < upto are internal) inside a box.
  function drawTree(V, root, upto, x, y, w, h, o = {}) {
    const leaves = [], walk = (nd, d) => { nd._d = d; if (nd.order < upto && nd.L) { walk(nd.L, d + 1); walk(nd.R, d + 1); } else leaves.push(nd); };
    walk(root, 0);
    const maxD = Math.max(1, ...leaves.map((l) => l._d)), dx = w / leaves.length, dy = Math.min(o.dy || 30, h / maxD);
    leaves.forEach((l, i) => { l._x = x + dx * (i + 0.5); });
    const place = (nd) => { if (nd.order < upto && nd.L) { place(nd.L); place(nd.R); nd._x = (nd.L._x + nd.R._x) / 2; } nd._y = y + nd._d * dy; };
    place(root);
    const edges = (nd) => { if (nd.order < upto && nd.L) { [nd.L, nd.R].forEach((c) => { V.line(nd._x, nd._y, c._x, c._y, o.hl && o.hl.includes(c) ? "ink" : "faint", o.hl && o.hl.includes(c) ? 2.4 : 1.2); edges(c); }); } };
    edges(root);
    const nodes = (nd) => {
      const inner = nd.order < upto && nd.L;
      if (inner) { V.circle(nd._x, nd._y, o.r || 5, "ink"); nodes(nd.L); nodes(nd.R); }
      else V.rect(nd._x - (o.r || 5), nd._y - (o.r || 5), 2 * (o.r || 5), 2 * (o.r || 5), CL[nd.pred], { rx: 2 });
    };
    nodes(root);
    return leaves.length;
  }

  // ======================================================== ENSEMBLES 1. Random forest
  R({
    id: "ml-random-forest", svg: true, group: "Machine Learning", title: "Random forest: many different trees, one vote",
    link: ML + "03_Ensemble_Learning/01_Bagging_and_Random_Forest/", steps: 60, rate: 6, seed: 11, hint: "hover the big map to see how each tree votes",
    params: [
      { id: "trees", label: "number of trees", min: 1, max: 9, step: 1, value: 9 },
      { id: "depth", label: "max depth of each tree", min: 1, max: 8, step: 1, value: 6 },
      { id: "extra", label: "random cut-offs (Extra Trees)", min: 0, max: 1, value: 0, fmt: (v) => (v ? "on" : "off") },
    ],
    phases: [
      { name: "Bootstrap samples", text: "Each tree gets its own <b>bootstrap sample</b>: draw rows from the training set <b>with replacement</b>. Some rows are picked twice, about a third are left out, so every tree sees a slightly different dataset." },
      { name: "Grow different trees", text: "Each tree is grown on its sample, and at every split it may only look at a <b>random subset of features</b>. With <i>Extra Trees</i> on, the cut-off is random too. The trees disagree, and their mistakes are in different places." },
      { name: "Vote", text: "For a new point every tree votes and the <b>majority wins</b> (for regression: the average). The jagged mistakes of single trees cancel out, so the combined map is smoother. Compare the test accuracies on the right." },
    ],
    phase: byK([0, 20, 40]),
    init(S, r) {
      S.train = circleData(r, 90, 0.1); S.test = circleData(r, 400, 0.1); S.q = null;
      const n = S.train.length;
      S.forest = Array.from({ length: 9 }, () => {
        const idx = Array.from({ length: n }, () => Math.floor(r() * n));
        const rows = idx.map((i) => S.train[i]);
        const tree = ml.tree(rows, { maxDepth: S.params.depth, featPick: () => [r() < 0.5 ? 0 : 1], randomThr: S.params.extra ? r : null });
        return { idx, uniq: new Set(idx).size, tree, acc: ml.mean(S.test.map((q) => +(treePred(tree, q) === q[2]))) };
      });
    },
    votes(S, p, T) { let v = 0; for (let i = 0; i < T; i++) v += treePred(S.forest[i].tree, p); return v; },
    pointer(S, x, y, t) { const P = this.P; if (P && P.has(x, y)) { S.q = [P.ux(x), P.uy(y)]; return true; } if (S.q) { S.q = null; return true; } return false; },
    readouts(S) {
      const T = S.params.trees, fAcc = ml.mean(S.test.map((q) => +((this.votes(S, q, T) * 2 > T ? 1 : 0) === q[2])));
      const out = [["one tree, test accuracy", pct(S.forest[0].acc)], ["average single tree", pct(ml.mean(S.forest.slice(0, T).map((t) => t.acc)))], [`forest of ${T}, test accuracy`, pct(fAcc)]];
      if (S.q) out.push(["votes for orange here", `${this.votes(S, S.q, T)} of ${T}`]);
      return out;
    },
    draw(V, S, k, f) {
      const T = S.params.trees, ph = k < 20 ? 0 : k < 40 ? 1 : 2;
      const P = this.P = V.plot({ x: 28, y: 14, w: 300, h: 300 }).axes({ xl: "feature 1", yl: "feature 2" });
      if (ph === 2) P.heat((x, y) => { const v = this.votes(S, [x, y], T) / T; return [v > 0.5 ? "orange" : "blue", 0.08 + 0.3 * Math.abs(v - 0.5) * 2]; }, 30, 30);
      S.train.forEach((q) => V.dot(P.X(q[0]), P.Y(q[1]), 4, CL[q[2]]));
      if (S.q) V.circle(P.X(S.q[0]), P.Y(S.q[1]), 8, "ink", { ring: true, w: 2.5 });
      for (let i = 0; i < T; i++) {
        const t = S.forest[i], cx = 352 + (i % 3) * 96, cy = 14 + Math.floor(i / 3) * 104, w = 88, h = 76;
        const shown = ph === 0 ? k + f >= (i * 20) / T : true;
        if (!shown) { V.rect(cx, cy, w, h, "soft", { rx: 6, opacity: 0.4 }); continue; }
        const vote = S.q ? treePred(t.tree, S.q) : null;
        V.rect(cx - 2, cy - 2, w + 4, h + 4, vote == null ? "soft" : CL[vote], { rx: 7, opacity: vote == null ? 1 : 0.9 });
        V.rect(cx, cy, w, h, "paper", { rx: 6 });
        const p = V.plot({ x: cx, y: cy, w, h });
        if (ph >= 1) { const grow = ph === 1 ? clamp((k + f - 20 - (i * 20) / T / 2) / 8, 0, 1) : 1; p.heat((x, y) => [CL[treePred(t.tree, [x, y])], 0.12 + 0.2 * grow], 16, 12); }
        const seen = new Map(); t.idx.forEach((j) => seen.set(j, (seen.get(j) || 0) + 1));
        seen.forEach((c, j) => { const q = S.train[j]; V.dot(p.X(q[0]), p.Y(q[1]), c > 1 ? 2.8 : 1.9, CL[q[2]]); });
        V.text(cx + w / 2, cy + h + 11, ph === 0 ? `tree ${i + 1}: ${t.uniq} unique rows` : `tree ${i + 1}: ${pct(t.acc)}`, vote == null ? "faint" : CL[vote], { size: 10, anchor: "middle", bold: vote != null });
      }
    },
  });

  // ======================================================== ENSEMBLES 2. AdaBoost
  R({
    id: "ml-adaboost", svg: true, group: "Machine Learning", title: "AdaBoost: each new stump focuses on the previous mistakes",
    link: ML + "03_Ensemble_Learning/02_AdaBoost/", steps: 75, rate: 4, seed: 8,
    params: [{ id: "rounds", label: "rounds to show", min: 1, max: 15, step: 1, value: 15 }],
    phases: [
      { name: "First stump", text: "A <b>stump</b> is a tree with one question (one line). The first stump treats every point equally and still makes many mistakes (ringed in red)." },
      { name: "Re-weight and repeat", text: "Mistakes get <b>heavier</b> (bigger dots), correct points get lighter. The next stump is trained on these weights, so it focuses on what the last ones got wrong. Each stump gets a vote size <b>α</b> from its weighted error: accurate stumps speak louder." },
      { name: "Weighted vote", text: "The final model adds up the stumps' votes, each scaled by its α. Many weak straight cuts combine into a curved boundary. Watch the training error fall round by round." },
    ],
    phase: byK([0, 5, 60]),
    init(S, r) {
      S.train = Array.from({ length: 60 }, () => { const x = r(), y = r(); return [x, y, (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.07 ? 1 : -1]; });
      S.test = Array.from({ length: 400 }, () => { const x = r(), y = r(); return [x, y, (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.07 ? 1 : -1]; });
      const n = S.train.length; let w = new Array(n).fill(1 / n); S.rounds = [];
      for (let m = 0; m < 15; m++) {
        let best = null;
        [0, 1].forEach((f) => {
          const vals = [...new Set(S.train.map((q) => q[f]))].sort((a, b) => a - b);
          for (let i = 1; i < vals.length; i++) {
            const t = (vals[i] + vals[i - 1]) / 2;
            [1, -1].forEach((s) => { let e = 0; S.train.forEach((q, j) => { if ((q[f] >= t ? s : -s) !== q[2]) e += w[j]; }); if (!best || e < best.e) best = { f, t, s, e }; });
          }
        });
        const e = clamp(best.e, 1e-6, 1 - 1e-6), alpha = 0.5 * Math.log((1 - e) / e);
        S.rounds.push({ ...best, alpha, w: w.slice() });
        w = w.map((v, j) => v * Math.exp(-alpha * S.train[j][2] * (S.train[j][best.f] >= best.t ? best.s : -best.s)));
        const z = w.reduce((a, b) => a + b, 0); w = w.map((v) => v / z);
      }
      const F = (p, m) => { let s = 0; for (let j = 0; j <= m; j++) { const st = S.rounds[j]; s += st.alpha * (p[st.f] >= st.t ? st.s : -st.s); } return s; };
      S.F = F;
      S.err = S.rounds.map((_, m) => [ml.mean(S.train.map((q) => +(Math.sign(F(q, m)) !== q[2]))), ml.mean(S.test.map((q) => +(Math.sign(F(q, m)) !== q[2])))]);
    },
    round(S, k) { return Math.min(S.params.rounds - 1, Math.floor(k / 5)); },
    readouts(S, k) { const m = this.round(S, k), st = S.rounds[m]; return [["round", `${m + 1} of ${S.params.rounds}`], ["this stump's weighted error", st.e.toFixed(3)], ["its vote size α", st.alpha.toFixed(2)], ["training error so far", pct(S.err[m][0])], ["test error so far", pct(S.err[m][1])]]; },
    draw(V, S, k, f) {
      const m = this.round(S, k), st = S.rounds[m], n = S.train.length;
      const P = V.plot({ x: 28, y: 14, w: 300, h: 300 }).axes({ xl: "feature 1", yl: "feature 2" });
      if (m > 0 || k >= 3) P.heat((x, y) => (S.F([x, y], m) > 0 ? "orange" : "blue"), 30, 30, 0.15);
      S.train.forEach((q, j) => {
        const wrong = (q[st.f] >= st.t ? st.s : -st.s) !== q[2];
        const rad = 2 + Math.sqrt(st.w[j] * n) * 3;
        V.dot(P.X(q[0]), P.Y(q[1]), rad, q[2] > 0 ? "orange" : "blue");
        if (wrong) V.circle(P.X(q[0]), P.Y(q[1]), rad + 3, "red", { ring: true, w: 1.5 });
      });
      const a = st.f === 0 ? [P.X(st.t), P.y, P.X(st.t), P.y + P.h] : [P.x, P.Y(st.t), P.x + P.w, P.Y(st.t)];
      V.line(...a, "ink", 3, { "stroke-dasharray": "7 5" });
      V.text(360, 18, "stumps and their vote sizes α", "ink", { bold: true, size: 12 });
      const amax = Math.max(...S.rounds.map((s) => s.alpha));
      S.rounds.slice(0, S.params.rounds).forEach((s, j) => {
        const y = 36 + j * 14, on = j <= m;
        V.text(360, y, `${j + 1}`.padStart(2) + `  ${"xy"[s.f]} ${s.s > 0 ? "≥" : "<"} ${s.t.toFixed(2)}`, on ? "ink" : "faint", { size: 10, mono: true, bold: j === m, opacity: on ? 1 : 0.4 });
        V.rect(478, y - 5, 110 * s.alpha / amax, 10, j === m ? "purple" : "grid", { rx: 2, opacity: on ? 1 : 0.35 });
        if (on) V.text(594, y, s.alpha.toFixed(2), "faint", { size: 9, mono: true });
      });
      const E = V.plot({ x: 380, y: 262, w: 230, h: 60, xr: [0, 14], yr: [0, Math.max(0.5, ...S.err.map((e) => e[1]))] }).axes({ xl: "round", grid: false });
      V.polyline(S.err.slice(0, m + 1).map((e, j) => [E.X(j), E.Y(e[0])]), "blue", 2); V.polyline(S.err.slice(0, m + 1).map((e, j) => [E.X(j), E.Y(e[1])]), "orange", 2);
      V.text(612, 256, "train", "blue", { size: 10, anchor: "end" }); V.text(570, 256, "test", "orange", { size: 10, anchor: "end" });
    },
  });

  // ======================================================== ENSEMBLES 3. Gradient boosting
  R({
    id: "ml-gradient-boosting", svg: true, group: "Machine Learning", title: "Gradient boosting: each small tree fixes the leftover error",
    link: ML + "03_Ensemble_Learning/03_Gradient_Boosting/", steps: 120, rate: 6, seed: 12,
    params: [{ id: "lr", label: "learning rate (shrinkage)", min: 0.05, max: 1, step: 0.05, value: 0.3, fmt: (v) => v.toFixed(2) }, { id: "depth", label: "depth of each tree", min: 1, max: 3, step: 1, value: 2 }],
    phases: [
      { name: "Start with the average", text: "The first guess is the same for everyone: the <b>average</b> of y. The leftover errors (<b>residuals</b>) are shown in the lower panel." },
      { name: "Fit a tree to the errors", text: "A small tree (orange steps) is trained to predict the <b>residuals</b>, not y. It learns where the current model is too low or too high." },
      { name: "Add it, a little at a time", text: "The tree's output, multiplied by the <b>learning rate</b>, is added to the model. The residuals shrink, the next tree fits what is left, and so on. A small learning rate needs more trees but usually generalises better." },
    ],
    phase: byK([0, 3, 15]),
    init(S, r) {
      const fx = (x) => Math.sin(6 * x) + 0.6 * x;
      S.fx = fx;
      S.train = Array.from({ length: 40 }, () => { const x = r(); return [x, fx(x) + r.normal() * 0.25]; });
      S.test = Array.from({ length: 200 }, () => { const x = r(); return [x, fx(x) + r.normal() * 0.25]; });
      const f0 = ml.mean(S.train.map((q) => q[1]));
      let F = S.train.map(() => f0), Ft = S.test.map(() => f0); S.f0 = f0; S.trees = [];
      S.mse = [[ml.mean(S.train.map((q, i) => (q[1] - F[i]) ** 2)), ml.mean(S.test.map((q, i) => (q[1] - Ft[i]) ** 2))]];
      for (let m = 0; m < 40; m++) {
        const res = S.train.map((q, i) => q[1] - F[i]);
        const t = ml.rtree(S.train.map((q, i) => [q[0], res[i]]), { maxDepth: S.params.depth });
        S.trees.push({ t, res });
        F = F.map((v, i) => v + S.params.lr * ml.rpredict(t, [S.train[i][0]]));
        Ft = Ft.map((v, i) => v + S.params.lr * ml.rpredict(t, [S.test[i][0]]));
        S.mse.push([ml.mean(S.train.map((q, i) => (q[1] - F[i]) ** 2)), ml.mean(S.test.map((q, i) => (q[1] - Ft[i]) ** 2))]);
      }
      S.model = (x, m) => { let v = S.f0; for (let j = 0; j < m; j++) v += S.params.lr * ml.rpredict(S.trees[j].t, [x]); return v; };
    },
    stage(k) { return { m: Math.floor(k / 3), sub: k % 3 }; },
    readouts(S, k) { const { m } = this.stage(k); return [["trees in the model", m], ["training MSE", S.mse[m][0].toFixed(3)], ["test MSE", S.mse[m][1].toFixed(3)], ["learning rate", S.params.lr.toFixed(2)]]; },
    draw(V, S, k, f) {
      const { m, sub } = this.stage(k), tr = S.trees[Math.min(m, 39)];
      const P = V.plot({ x: 40, y: 14, w: 380, h: 160, xr: [0, 1], yr: [-1.6, 2] }).axes({ yl: "y", xt: [], yt: [-1, 0, 1, 2] });
      S.train.forEach((q) => V.dot(P.X(q[0]), P.Y(q[1]), 4, "blue"));
      P.curve((x) => S.model(x, m), "purple", 3, 160);
      if (sub === 2 && m < 40) P.curve((x) => lerp(S.model(x, m), S.model(x, m + 1), ease(f)), "orange", 2, 160, { "stroke-dasharray": "5 4" });
      V.label(P.x + 8, P.y + 14, `model after ${m} tree${m === 1 ? "" : "s"}`, "purple", { anchor: "start", size: 10 });
      const Q = V.plot({ x: 40, y: 200, w: 380, h: 128, xr: [0, 1], yr: [-1.6, 1.6] }).axes({ xl: "x", yl: "residual", yt: [-1, 0, 1] });
      V.line(Q.x, Q.Y(0), Q.x + Q.w, Q.Y(0), "faint", 1);
      S.train.forEach((q, i) => { const rres = q[1] - S.model(q[0], m); V.line(Q.X(q[0]), Q.Y(0), Q.X(q[0]), Q.cy(rres), "red", 1.5); V.dot(Q.X(q[0]), Q.cy(rres), 3, "red"); });
      if (m < 40 && sub >= 1) Q.curve((x) => ml.rpredict(tr.t, [x]), "orange", 3, 200);
      if (m < 40 && sub >= 1) V.label(Q.x + Q.w - 8, Q.y + 12, "next tree fits these errors", "orange", { anchor: "end", size: 10 });
      const E = V.plot({ x: 466, y: 24, w: 150, h: 120, xr: [0, 40], yr: [0, Math.max(...S.mse.map((e) => e[0]))] }).axes({ xl: "number of trees", xt: [0, 20, 40], grid: false });
      V.text(466, 12, "error (MSE)", "ink", { bold: true, size: 11 });
      V.polyline(S.mse.slice(0, m + 1).map((e, j) => [E.X(j), E.Y(e[0])]), "blue", 2); V.polyline(S.mse.slice(0, m + 1).map((e, j) => [E.X(j), E.Y(e[1])]), "orange", 2);
      V.text(614, 34, "train", "blue", { size: 10, anchor: "end" }); V.text(614, 48, "test", "orange", { size: 10, anchor: "end" });
      V.text(452, 206, "model =", "ink", { size: 12, bold: true });
      V.text(452, 226, `average + ${S.params.lr.toFixed(2)} × tree 1`, "ink", { size: 11, mono: true });
      V.text(452, 244, `        + ${S.params.lr.toFixed(2)} × tree 2`, "ink", { size: 11, mono: true });
      V.text(452, 262, `        + …  (${m} trees)`, "ink", { size: 11, mono: true });
      V.text(452, 296, "each tree predicts the", "faint", { size: 11 }); V.text(452, 312, "errors of the ones before", "faint", { size: 11 });
    },
  });

  // ======================================================== ENSEMBLES 4. Level-wise vs leaf-wise growth
  function growTree(rows, budget, mode) {
    const mk = (rows, depth, box) => { const c = ml.counts(rows); return { rows, depth, box, counts: c, pred: ml.argmax(c), order: Infinity }; };
    const root = mk(rows, 0, [0, 1, 0, 1]); const leaves = [root], err = [];
    const miss = () => leaves.reduce((s, l) => s + Math.min(...l.counts), 0) / rows.length;
    err.push(miss());
    for (let s = 0; s < budget; s++) {
      leaves.forEach((l) => { if (l.sp === undefined) l.sp = l.rows.length >= 4 && ml.gini(l.rows) > 0 ? ml.bestSplit(l.rows, [0, 1]) : null; });
      const ok = leaves.filter((l) => l.sp && l.sp.gain > 1e-9);
      if (!ok.length) break;
      ok.sort(mode === "leaf" ? (a, b) => b.sp.gain * b.rows.length - a.sp.gain * a.rows.length : (a, b) => a.depth - b.depth || b.sp.gain * b.rows.length - a.sp.gain * a.rows.length);
      const nd = ok[0], { f, t } = nd.sp, [x0, x1, y0, y1] = nd.box;
      nd.f = f; nd.t = t; nd.order = s;
      nd.L = mk(nd.rows.filter((q) => q[f] < t), nd.depth + 1, f === 0 ? [x0, t, y0, y1] : [x0, x1, y0, t]);
      nd.R = mk(nd.rows.filter((q) => q[f] >= t), nd.depth + 1, f === 0 ? [t, x1, y0, y1] : [x0, x1, t, y1]);
      leaves.splice(leaves.indexOf(nd), 1, nd.L, nd.R); err.push(miss());
    }
    return { root, err };
  }
  R({
    id: "ml-tree-growth", svg: true, group: "Machine Learning", title: "XGBoost vs LightGBM: level-wise and leaf-wise tree growth",
    link: ML + "03_Ensemble_Learning/04_XGBoost_LightGBM_CatBoost/", steps: 64, rate: 4, seed: 30,
    params: [{ id: "budget", label: "number of splits allowed", min: 3, max: 15, step: 1, value: 12 }],
    phases: [
      { name: "Same data, same budget", text: "Both trees start from the same root and may make the same number of splits. They differ only in <b>which leaf they split next</b>." },
      { name: "Level-wise vs leaf-wise", text: "<b>Level-wise</b> (XGBoost's default) splits every leaf on one level before going deeper, giving balanced trees. <b>Leaf-wise</b> (LightGBM) always splits the leaf with the <b>biggest gain</b>, wherever it is, so it grows deep, lopsided trees." },
      { name: "Compare", text: "Compare the training errors under each tree. Leaf-wise usually drops the error faster for the same number of leaves, but on small data it can overfit; that is why LightGBM has <code>num_leaves</code> and <code>min_data_in_leaf</code>." },
    ],
    phase: byK([0, 4, 52]),
    init(S, r) {
      S.rows = Array.from({ length: 150 }, () => { const x = r(), y = r(); let c = y > 0.55 + 0.25 * Math.sin(7 * x) ? 1 : 0; if (x > 0.75 && y < 0.3) c = 1; if (r() < 0.04) c = 1 - c; return [x, y, c]; });
      S.level = growTree(S.rows, S.params.budget, "level"); S.leaf = growTree(S.rows, S.params.budget, "leaf");
    },
    shown(S, k) { return Math.min(S.params.budget, Math.floor(k / 4)); },
    readouts(S, k) { const s = this.shown(S, k); const e = (g) => g.err[Math.min(s, g.err.length - 1)]; return [["splits made", s], ["level-wise training error", pct(e(S.level))], ["leaf-wise training error", pct(e(S.leaf))]]; },
    draw(V, S, k) {
      const s = this.shown(S, k);
      [["level", "Level-wise (XGBoost)", 12], ["leaf", "Leaf-wise (LightGBM)", 332]].forEach(([key, name, x0]) => {
        const g = S[key];
        V.text(x0 + 148, 12, name, "ink", { bold: true, size: 12, anchor: "middle" });
        drawTree(V, g.root, s, x0 + 8, 32, 280, 112, { dy: 22, r: 4.5 });
        const P = V.plot({ x: x0 + 20, y: 170, w: 160, h: 160 });
        P.heat((x, y) => CL[ml.leaf(g, [x, y], s).pop().pred], 32, 32, 0.22);
        S.rows.forEach((q) => V.dot(P.X(q[0]), P.Y(q[1]), 2.4, CL[q[2]]));
        V.rect(P.x, P.y, P.w, P.h, "soft", { outline: true, rx: 4 });
        const e = g.err[Math.min(s, g.err.length - 1)];
        V.text(x0 + 196, 200, "training error", "faint", { size: 11 });
        V.text(x0 + 196, 222, pct(e), "ink", { size: 18, bold: true, mono: true });
        V.text(x0 + 196, 252, "leaves", "faint", { size: 11 }); V.text(x0 + 196, 272, String(Math.min(s, g.err.length - 1) + 1), "ink", { size: 16, bold: true, mono: true });
      });
      V.line(320, 20, 320, 340, "grid", 1.5);
    },
  });

  // ======================================================== ENSEMBLES 5. Voting and stacking
  R({
    id: "ml-stacking", svg: true, group: "Machine Learning", title: "Voting and stacking: combining different models",
    link: ML + "03_Ensemble_Learning/05_Voting_and_Stacking/", steps: 60, rate: 5, seed: 41, hint: "hover any map to compare the models at that point",
    phases: [
      { name: "Three different models", text: "Train three <b>different kinds</b> of model on the same data: a straight-line model (logistic regression), k-nearest neighbours and a small decision tree. Each makes different mistakes." },
      { name: "Out-of-fold predictions", text: "For stacking, each model predicts every training point <b>while that point is held out</b> (5-fold). These honest predictions become the inputs of a second-level model." },
      { name: "Meta-model", text: "A small logistic regression, the <b>meta-model</b>, learns how much to trust each base model. Its weights are shown as bars." },
      { name: "Compare", text: "<b>Hard voting</b> takes the majority of the three; <b>stacking</b> uses the learned weights. Compare the test accuracies: combining usually beats the average base model, though not always the best one." },
    ],
    phase: byK([0, 15, 30, 45]),
    init(S, r) {
      S.train = moons(r, 120, 0.07); S.test = moons(r, 300, 0.07); S.q = null;
      const fit = (rows) => {
        const X = rows.map((q) => [1, q[0] * 4 - 2, q[1] * 4 - 2]);
        const w = ml.logreg(X, rows.map((q) => q[2]), { lr: 1, steps: 300 }).pop();
        const tree = ml.tree(rows, { maxDepth: 3 });
        const knn = (p) => { const nn = rows.map((q) => [ml.d2([p[0], p[1]], q), q[2]]).sort((a, b) => a[0] - b[0]).slice(0, 9); return (nn.filter((v) => v[1]).length + 0.5) / 10; };
        return [(p) => ml.sigmoid(ml.dot(w, [1, p[0] * 4 - 2, p[1] * 4 - 2])), knn, (p) => treeProb(tree, p)];
      };
      const folds = 5, n = S.train.length, oof = S.train.map(() => [0, 0, 0]);
      for (let fo = 0; fo < folds; fo++) {
        const ms = fit(S.train.filter((_, i) => i % folds !== fo));
        S.train.forEach((q, i) => { if (i % folds === fo) oof[i] = ms.map((m) => m(q)); });
      }
      const lg = (p) => Math.log(clamp(p, 1e-3, 1 - 1e-3) / (1 - clamp(p, 1e-3, 1 - 1e-3)));
      S.meta = ml.logreg(oof.map((v) => [1, ...v.map(lg)]), S.train.map((q) => q[2]), { lr: 0.5, steps: 600 }).pop();
      S.base = fit(S.train);
      S.stack = (p) => ml.sigmoid(ml.dot(S.meta, [1, ...S.base.map((m) => lg(m(p)))]));
      S.vote = (p) => (S.base.filter((m) => m(p) >= 0.5).length >= 2 ? 1 : 0);
      const acc = (fn) => ml.mean(S.test.map((q) => +(fn(q) === q[2])));
      S.acc = [...S.base.map((m) => acc((p) => +(m(p) >= 0.5))), acc(S.vote), acc((p) => +(S.stack(p) >= 0.5))];
      const G = 22; S.grid = [...S.base, S.stack].map((m) => Array.from({ length: G * G }, (_, i) => m([((i % G) + 0.5) / G, 1 - (Math.floor(i / G) + 0.5) / G])));
      S.G = G;
    },
    pointer(S, x, y) { const hit = (this.Ps || []).find((P) => P.has(x, y)); const q = hit ? [hit.ux(x), hit.uy(y)] : null; if (String(q) !== String(S.q)) { S.q = q; return true; } return false; },
    readouts(S) {
      const names = ["logistic regression", "k-NN (k = 9)", "tree (depth 3)", "hard voting", "stacking"];
      const out = names.map((n, i) => [n + " test acc.", pct(S.acc[i])]);
      if (S.q) out.push(["P(orange) here: LR / kNN / tree / stack", [...S.base.map((m) => m(S.q)), S.stack(S.q)].map((v) => v.toFixed(2)).join(" / ")]);
      return out;
    },
    draw(V, S, k) {
      const names = ["logistic regression", "k-NN", "decision tree"], G = S.G; this.Ps = [];
      const map = (gi, x, y, w, h, title) => {
        const P = V.plot({ x, y, w, h }); this.Ps.push(P);
        const cw = w / G, ch = h / G;
        S.grid[gi].forEach((v, i) => V.rect(x + (i % G) * cw, y + Math.floor(i / G) * ch, cw + 0.5, ch + 0.5, v >= 0.5 ? "orange" : "blue", { rx: 0, opacity: 0.08 + 0.3 * Math.abs(v - 0.5) * 2 }));
        S.train.forEach((q) => V.dot(P.X(q[0]), P.Y(q[1]), 2.2, CL[q[2]]));
        V.rect(x, y, w, h, "soft", { outline: true, rx: 4 });
        if (S.q) V.circle(P.X(S.q[0]), P.Y(S.q[1]), 6, "ink", { ring: true, w: 2 });
        V.text(x + w / 2, y - 7, title, "ink", { size: 11, anchor: "middle", bold: true });
      };
      [0, 1, 2].forEach((i) => map(i, 18 + i * 150, 20, 130, 110, names[i]));
      if (k >= 15) {
        [0, 1, 2].forEach((i) => V.arrow(83 + i * 150, 140, 240, 178, "faint", 1.5));
        V.box(160, 180, 160, 44, k >= 30 ? "purple" : "faint", { w: 2 });
        V.text(240, 194, k >= 30 ? "meta-model" : "out-of-fold predictions", k >= 30 ? "purple" : "faint", { size: 11, anchor: "middle", bold: true });
        if (k >= 30) {
          const wmax = Math.max(...S.meta.slice(1).map(Math.abs));
          ["LR", "kNN", "tree"].forEach((nm, i) => { V.text(172 + i * 50, 212, nm, "faint", { size: 9 }); V.rect(172 + i * 50 + 22, 207, 22 * Math.abs(S.meta[i + 1]) / wmax, 8, S.meta[i + 1] >= 0 ? "purple" : "red", { rx: 2 }); });
        }
      }
      if (k >= 30) { V.arrow(240, 226, 240, 238, "purple", 1.5); map(3, 175, 240, 130, 100, ""); V.text(240, 352, "stacked model", "purple", { size: 11, anchor: "middle", bold: true }); }
      if (k >= 45) {
        const lab = ["LR", "kNN", "tree", "voting", "stacking"], x0 = 380, lo = Math.min(...S.acc) - 0.05;
        V.text(x0, 168, "test accuracy", "ink", { bold: true, size: 12 });
        S.acc.forEach((a, i) => { const y = 186 + i * 30; V.text(x0, y + 8, lab[i], i > 2 ? "purple" : "ink", { size: 11, bold: i > 2 }); V.rect(x0 + 62, y, 150 * (a - lo) / (1 - lo), 16, i > 2 ? "purple" : "blue", { rx: 3 }); V.text(x0 + 62 + 150 * (a - lo) / (1 - lo) + 6, y + 8, pct(a), "ink", { size: 11, mono: true }); });
        V.text(x0, 340, `bars start at ${pct(lo)}`, "faint", { size: 9 });
      }
    },
  });

  // ======================================================== UNSUPERVISED 1. k-means
  R({
    id: "ml-kmeans", svg: true, group: "Machine Learning", title: "k-means: assign to the nearest centre, move the centre, repeat",
    link: ML + "04_Unsupervised_Learning/01_K_Means/", steps: 60, rate: 5, seed: 6, featured: true,
    params: [{ id: "k", label: "k (number of clusters)", min: 2, max: 5, step: 1, value: 4 }, { id: "start", label: "random start", min: 1, max: 6, step: 1, value: 1 }],
    phases: [
      { name: "Place k centres", text: "Pick <b>k</b> starting centres (here: k random data points). Nobody tells k-means what the groups are; there are no labels." },
      { name: "Assign, then move", text: "<b>Assign</b> every point to its nearest centre (colours). Then <b>move</b> each centre to the average of its points. Each round lowers the <b>inertia</b>: the total squared distance from points to their centre." },
      { name: "Converged", text: "The assignments stopped changing, so the centres stop moving. Try other <i>random starts</i>: some end in a worse solution with higher inertia. The elbow chart shows how inertia drops as k grows." },
    ],
    init(S, r) {
      S.pts = ml.blobs(r, 120, [[0.25, 0.3], [0.7, 0.25], [0.3, 0.75], [0.75, 0.72]], 0.08).map((q) => [q[0], q[1]]);
      const rr = (seed) => { let a = seed * 9301 + 49297; return () => ((a = (a * 233280 + 49297) % 1000003) / 1000003); };
      const pick = (kk, s) => { const g = rr(s), idx = []; while (idx.length < kk) { const i = Math.floor(g() * S.pts.length); if (!idx.includes(i)) idx.push(i); } return idx.map((i) => S.pts[i].slice()); };
      S.hist = ml.kmeans(S.pts, pick(S.params.k, S.params.start), 10);
      const inert = (h) => S.pts.reduce((s, p, i) => s + ml.d2(p, h.C[h.lab[i]]), 0);
      S.inertia = S.hist.map(inert);
      let conv = S.hist.findIndex((h, i) => i > 0 && h.lab.every((v, j) => v === S.hist[i - 1].lab[j]));
      S.conv = conv < 1 ? 9 : Math.max(2, conv);
      S.elbow = [1, 2, 3, 4, 5, 6, 7].map((kk) => Math.min(...[1, 2, 3, 4, 5].map((s) => { const h = ml.kmeans(S.pts, pick(kk, s * 7), 15); return inert(h[h.length - 1]); })));
    },
    phase(S, k) { return k < 6 ? 0 : k < S.conv * 6 ? 1 : 2; },
    readouts(S, k) { const it = Math.min(9, Math.floor(k / 6)); return [["k", S.params.k], ["round", it], ["inertia (sum of squared distances)", S.inertia[it].toFixed(3)], ["points per cluster", S.hist[it].lab.reduce((c, l) => (c[l]++, c), new Array(S.params.k).fill(0)).join(" / ")]]; },
    draw(V, S, k, f) {
      const it = Math.min(9, Math.floor(k / 6)), sub = k % 6, h = S.hist[it], nx = S.hist[Math.min(9, it + 1)];
      const P = V.plot({ x: 28, y: 14, w: 320, h: 320 }).axes({ xl: "feature 1", yl: "feature 2" });
      const coloured = k >= 3;
      const C = h.C.map((c, i) => (sub >= 3 && it < 9 ? [lerp(c[0], nx.C[i][0], ease(clamp((sub - 3 + f) / 3, 0, 1))), lerp(c[1], nx.C[i][1], ease(clamp((sub - 3 + f) / 3, 0, 1)))] : c));
      if (coloured && sub < 3) S.pts.forEach((p, i) => V.line(P.X(p[0]), P.Y(p[1]), P.X(h.C[h.lab[i]][0]), P.Y(h.C[h.lab[i]][1]), CL[h.lab[i]], 0.7, { opacity: 0.35 }));
      S.pts.forEach((p, i) => V.dot(P.X(p[0]), P.Y(p[1]), 4, coloured ? CL[h.lab[i]] : "soft"));
      C.forEach((c, i) => { V.circle(P.X(c[0]), P.Y(c[1]), 11, "paper"); V.circle(P.X(c[0]), P.Y(c[1]), 11, CL[i], { ring: true, w: 3 }); V.text(P.X(c[0]), P.Y(c[1]) + 0.5, "×", CL[i], { anchor: "middle", bold: true, size: 14 }); });
      const I = V.plot({ x: 400, y: 24, w: 210, h: 120, xr: [0, 9], yr: [0, S.inertia[0] * 1.05] }).axes({ xl: "round", xt: [0, 3, 6, 9], grid: false });
      V.text(400, 12, "inertia by round", "ink", { bold: true, size: 11 });
      V.polyline(S.inertia.slice(0, it + 1).map((v, j) => [I.X(j), I.Y(v)]), "purple", 2.5); V.dot(I.X(it), I.Y(S.inertia[it]), 4, "purple");
      const E = V.plot({ x: 400, y: 202, w: 210, h: 110, xr: [1, 7], yr: [0, S.elbow[0] * 1.05] }).axes({ xl: "k", xt: [1, 2, 3, 4, 5, 6, 7], grid: false });
      V.text(400, 190, "elbow chart: best inertia for each k", "ink", { bold: true, size: 11 });
      V.polyline(S.elbow.map((v, j) => [E.X(j + 1), E.Y(v)]), "faint", 2); S.elbow.forEach((v, j) => V.dot(E.X(j + 1), E.Y(v), j + 1 === S.params.k ? 6 : 3.5, j + 1 === S.params.k ? "purple" : "faint"));
    },
  });

  // ======================================================== UNSUPERVISED 2. Hierarchical clustering
  R({
    id: "ml-hierarchical", svg: true, group: "Machine Learning", title: "Hierarchical clustering: merge the closest groups, build a dendrogram",
    link: ML + "04_Unsupervised_Learning/02_Hierarchical_Clustering/", steps: 60, rate: 4, seed: 15,
    params: [{ id: "link", label: "linkage", min: 0, max: 2, step: 1, value: 2, fmt: (v) => ["single", "complete", "average"][v] }, { id: "cut", label: "clusters after the cut", min: 1, max: 5, step: 1, value: 3 }],
    phases: [
      { name: "Every point is a cluster", text: "Start with each point as its own cluster. Measure the distance between every pair of clusters." },
      { name: "Merge the closest pair", text: "Repeatedly <b>merge the two closest clusters</b>. The <b>linkage</b> decides what \"distance between clusters\" means: single = closest members, complete = farthest members, average = average of all pairs. Each merge becomes a joint in the <b>dendrogram</b>, at the height of that distance." },
      { name: "Cut the tree", text: "Cut the dendrogram with a horizontal line: every branch below the cut is one cluster. Choose the number of clusters <b>after</b> seeing the tree; big vertical gaps suggest natural groups." },
    ],
    phase: byK([0, 3, 45]),
    init(S, r) {
      S.pts = ml.blobs(r, 15, [[0.25, 0.3], [0.72, 0.3], [0.5, 0.75]], 0.09).map((q) => [q[0], q[1]]);
      const n = S.pts.length, dist = (a, b) => Math.sqrt(ml.d2(S.pts[a], S.pts[b]));
      const cd = (A, B) => { const ds = []; A.forEach((a) => B.forEach((b) => ds.push(dist(a, b)))); return S.params.link === 0 ? Math.min(...ds) : S.params.link === 1 ? Math.max(...ds) : ml.mean(ds); };
      let cl = S.pts.map((_, i) => ({ id: i, m: [i] })); S.merges = []; let nid = n;
      while (cl.length > 1) {
        let best = null;
        for (let i = 0; i < cl.length; i++) for (let j = i + 1; j < cl.length; j++) { const d = cd(cl[i].m, cl[j].m); if (!best || d < best.d) best = { i, j, d }; }
        const a = cl[best.i], b = cl[best.j], c = { id: nid++, m: a.m.concat(b.m), a, b, h: best.d };
        S.merges.push(c); cl = cl.filter((_, t) => t !== best.i && t !== best.j); cl.push(c);
      }
      const order = [], walk = (c) => { if (c.a) { walk(c.a); walk(c.b); } else order.push(c.id); };
      walk(cl[0]); S.order = order; S.root = cl[0];
    },
    shown(k) { return Math.min(14, Math.floor(k / 3)); },
    clusters(S, m) { // clusters after m merges
      let cl = S.pts.map((_, i) => [i]);
      S.merges.slice(0, m).forEach((c) => { cl = cl.filter((g) => !c.a.m.includes(g[0]) && !c.b.m.includes(g[0])); cl.push(c.m); });
      return cl;
    },
    readouts(S, k) { const m = this.shown(k), last = S.merges[m - 1]; return [["merges done", `${m} of 14`], ["clusters now", 15 - m], ["last merge height", last ? last.h.toFixed(3) : "-"], ["cut gives", `${S.params.cut} cluster${S.params.cut > 1 ? "s" : ""}`]]; },
    draw(V, S, k) {
      const m = this.shown(k), cut = k >= 45;
      const P = V.plot({ x: 22, y: 14, w: 300, h: 300 }).axes({ xl: "feature 1", yl: "feature 2" });
      const groups = this.clusters(S, cut ? 15 - S.params.cut : m);
      const col = new Array(S.pts.length).fill(-1);
      groups.filter((g) => g.length > 1 || cut).sort((a, b) => Math.min(...a) - Math.min(...b)).forEach((g, gi) => g.forEach((i) => (col[i] = gi)));
      S.merges.slice(0, m).forEach((c) => { const ca = ml.mean(c.a.m.map((i) => S.pts[i][0])), cb = ml.mean(c.b.m.map((i) => S.pts[i][0])), ya = ml.mean(c.a.m.map((i) => S.pts[i][1])), yb = ml.mean(c.b.m.map((i) => S.pts[i][1])); V.line(P.X(ca), P.Y(ya), P.X(cb), P.Y(yb), c === S.merges[m - 1] && !cut ? "ink" : "faint", c === S.merges[m - 1] && !cut ? 2.5 : 1.2); });
      S.pts.forEach((p, i) => { V.dot(P.X(p[0]), P.Y(p[1]), 6, col[i] < 0 ? "soft" : CL[col[i] % 5]); V.text(P.X(p[0]) + 8, P.Y(p[1]) - 7, String(i), "faint", { size: 9 }); });
      // dendrogram
      const D = { x: 360, y: 24, w: 260, h: 270 }, maxH = S.merges[13].h * 1.05;
      const lx = (id) => D.x + (S.order.indexOf(id) + 0.5) * D.w / S.order.length, hy = (h) => D.y + D.h - (h / maxH) * D.h;
      V.text(D.x, 12, "dendrogram (height = merge distance)", "ink", { bold: true, size: 11 });
      V.line(D.x, D.y + D.h, D.x + D.w, D.y + D.h, "faint", 1);
      const pos = {};
      S.order.forEach((id) => { pos[id] = [lx(id), D.y + D.h]; V.text(lx(id), D.y + D.h + 11, String(id), "faint", { size: 9, anchor: "middle" }); });
      S.merges.slice(0, m).forEach((c) => {
        const A = pos[c.a.id], B = pos[c.b.id], y = hy(c.h);
        V.polyline([[A[0], A[1]], [A[0], y], [B[0], y], [B[0], B[1]]], c === S.merges[m - 1] && !cut ? "ink" : "purple", c === S.merges[m - 1] && !cut ? 2.5 : 1.6);
        pos[c.id] = [(A[0] + B[0]) / 2, y];
      });
      if (cut) {
        const hi = S.params.cut === 1 ? maxH : S.merges[15 - S.params.cut].h, lo = S.merges[14 - S.params.cut] ? S.merges[14 - S.params.cut].h : 0, y = hy((hi + lo) / 2);
        V.line(D.x - 6, y, D.x + D.w + 6, y, "red", 2, { "stroke-dasharray": "6 4" }); V.label(D.x + D.w - 30, y - 10, "cut", "red", { size: 10 });
      }
    },
  });

  // ======================================================== UNSUPERVISED 3. DBSCAN
  R({
    id: "ml-dbscan", svg: true, group: "Machine Learning", title: "DBSCAN: clusters grow through dense neighbourhoods",
    link: ML + "04_Unsupervised_Learning/03_DBSCAN/", steps: 70, rate: 6, seed: 9,
    params: [{ id: "eps", label: "eps (neighbourhood radius)", min: 0.03, max: 0.15, step: 0.005, value: 0.065, fmt: (v) => v.toFixed(3) }, { id: "minPts", label: "minPts (neighbours to be core)", min: 2, max: 10, step: 1, value: 4 }],
    phases: [
      { name: "Find core points", text: "Draw a circle of radius <b>eps</b> around every point. A point with at least <b>minPts</b> points inside its circle (itself included) is a <b>core point</b> (ringed)." },
      { name: "Grow clusters", text: "Start at a core point and spread: every point within eps of a core point joins its cluster, and if that point is also core, the cluster keeps spreading from it. Clusters can take <b>any shape</b>, like these two moons, and you never choose the number of clusters." },
      { name: "Noise is left over", text: "Points that no cluster reached are <b>noise</b> (red crosses). Non-core points inside a cluster are <b>border</b> points. Too small an eps gives many tiny clusters and lots of noise; too large an eps merges everything." },
    ],
    phase: byK([0, 10, 60]),
    init(S, r) {
      S.pts = moons(r, 160, 0.03).map((q) => [q[0], q[1]]).concat(Array.from({ length: 12 }, () => [0.05 + 0.9 * r(), 0.05 + 0.9 * r()]));
      const { eps, minPts } = S.params, n = S.pts.length;
      S.nb = S.pts.map((p) => S.pts.map((q, j) => [ml.d2(p, q), j]).filter(([d]) => d <= eps * eps).map(([, j]) => j));
      S.core = S.nb.map((l) => l.length >= minPts);
      S.lab = new Array(n).fill(-1); S.order = []; let c = 0;
      for (let i = 0; i < n; i++) {
        if (S.lab[i] >= 0 || !S.core[i]) continue;
        const queue = [i]; S.lab[i] = c;
        while (queue.length) { const p = queue.shift(); S.order.push(p); if (!S.core[p]) continue; S.nb[p].forEach((q) => { if (S.lab[q] < 0) { S.lab[q] = c; queue.push(q); } }); }
        c++;
      }
      S.nc = c;
    },
    readouts(S) { const noise = S.lab.filter((l) => l < 0).length, core = S.core.filter(Boolean).length; return [["clusters found", S.nc], ["core points", core], ["border points", S.pts.length - noise - core], ["noise points", noise]]; },
    draw(V, S, k, f) {
      const P = V.plot({ x: 28, y: 14, w: 340, h: 320 }).axes({ xl: "feature 1", yl: "feature 2" });
      const done = k >= 60 ? S.order.length : k < 10 ? 0 : Math.floor(S.order.length * (k - 10 + f) / 50);
      const vis = new Set(S.order.slice(0, done)), cur = S.order[done - 1], ex = (u) => u * P.w;
      if (k < 10) S.pts.forEach((p, i) => { if (S.core[i] && i % 6 === 0) V.circle(P.X(p[0]), P.Y(p[1]), ex(S.params.eps), "purple", { ring: true, w: 1, opacity: 0.5 }); });
      if (cur != null && k < 60) V.circle(P.X(S.pts[cur][0]), P.Y(S.pts[cur][1]), ex(S.params.eps), CL[S.lab[cur] % 4], { ring: true, w: 2 });
      S.pts.forEach((p, i) => {
        const x = P.X(p[0]), y = P.Y(p[1]);
        if (k >= 60 && S.lab[i] < 0) { V.line(x - 4, y - 4, x + 4, y + 4, "red", 2); V.line(x - 4, y + 4, x + 4, y - 4, "red", 2); return; }
        const c = vis.has(i) ? CL[S.lab[i] % 4] : "soft";
        V.dot(x, y, S.core[i] ? 4.5 : 3.2, c);
        if (S.core[i] && (k < 10 || vis.has(i))) V.circle(x, y, 7, k < 10 ? "purple" : c, { ring: true, w: 1.2, opacity: 0.7 });
      });
      const X0 = 400;
      V.text(X0, 24, "legend", "ink", { bold: true, size: 12 });
      V.dot(X0 + 8, 48, 4.5, "blue"); V.circle(X0 + 8, 48, 7, "blue", { ring: true, w: 1.2 }); V.text(X0 + 22, 48, "core point (≥ minPts within eps)", "ink", { size: 11 });
      V.dot(X0 + 8, 72, 3.2, "blue"); V.text(X0 + 22, 72, "border point (near a core point)", "ink", { size: 11 });
      V.line(X0 + 4, 92, X0 + 12, 100, "red", 2); V.line(X0 + 4, 100, X0 + 12, 92, "red", 2); V.text(X0 + 22, 96, "noise (reached by no cluster)", "ink", { size: 11 });
      V.text(X0, 140, "eps", "faint", { size: 11 }); V.line(X0 + 30, 140, X0 + 30 + ex(S.params.eps), 140, "purple", 3); V.text(X0 + 36 + ex(S.params.eps), 140, `${S.params.eps.toFixed(3)} (to scale)`, "faint", { size: 10 });
      V.text(X0, 180, "visited so far", "faint", { size: 11 }); V.meter(X0, 192, 160, done / Math.max(1, S.order.length), "purple", `${done} / ${S.order.length}`);
      V.text(X0, 240, `${S.nc} cluster${S.nc === 1 ? "" : "s"} found`, "ink", { size: 16, bold: true });
      V.text(X0, 262, `${S.lab.filter((l) => l < 0).length} noise points`, "red", { size: 13, bold: true });
    },
  });

  // ======================================================== UNSUPERVISED 4. Gaussian mixture models (EM)
  const eig2 = ([[a, b], [, c]]) => { const t = (a + c) / 2, d = Math.sqrt(((a - c) / 2) ** 2 + b * b); return [t + d, Math.max(1e-9, t - d), 0.5 * Math.atan2(2 * b, a - c)]; };
  R({
    id: "ml-gmm", svg: true, group: "Machine Learning", title: "Gaussian mixture model: soft clusters fitted with EM",
    link: ML + "04_Unsupervised_Learning/04_Gaussian_Mixture_Models/", steps: 60, rate: 5, seed: 27, hint: "hover a point to see its soft membership",
    params: [{ id: "K", label: "number of components", min: 2, max: 4, step: 1, value: 3 }],
    phases: [
      { name: "Random start", text: "Each cluster is a <b>Gaussian</b> (a bell-shaped blob) with a centre, a shape (covariance, drawn as an ellipse) and a weight. They start in random places." },
      { name: "E-step and M-step", text: "<b>E-step:</b> for every point compute how much each blob <b>explains</b> it (soft membership, between 0 and 1). <b>M-step:</b> move, stretch and re-weight each blob using those memberships. Repeat. The log-likelihood never goes down." },
      { name: "Soft clusters", text: "Unlike k-means, clusters can be <b>elongated</b> and points get <b>probabilities</b>: a point between two blobs might be 60% one and 40% the other (faint dots)." },
    ],
    phase: byK([0, 2, 46]),
    init(S, r) {
      const gen = (n, m, a, b, rot) => Array.from({ length: n }, () => { const u = r.normal() * a, v = r.normal() * b; return [m[0] + u * Math.cos(rot) - v * Math.sin(rot), m[1] + u * Math.sin(rot) + v * Math.cos(rot)]; });
      S.pts = [...gen(40, [0.3, 0.35], 0.13, 0.035, 0.7), ...gen(35, [0.68, 0.3], 0.05, 0.05, 0), ...gen(35, [0.62, 0.72], 0.12, 0.04, -0.3)].map((p) => [clamp(p[0], 0.02, 0.98), clamp(p[1], 0.02, 0.98)]);
      const K = S.params.K, n = S.pts.length;
      let mu = Array.from({ length: K }, (_, j) => S.pts[Math.floor(r() * n)].slice()), cov = mu.map(() => [[0.02, 0], [0, 0.02]]), pi = mu.map(() => 1 / K);
      const pdf = (p, m, C) => { const det = C[0][0] * C[1][1] - C[0][1] ** 2, dx = p[0] - m[0], dy = p[1] - m[1]; const q = (C[1][1] * dx * dx - 2 * C[0][1] * dx * dy + C[0][0] * dy * dy) / det; return Math.exp(-q / 2) / (2 * Math.PI * Math.sqrt(det)); };
      S.hist = [];
      for (let it = 0; it < 30; it++) {
        const dens = S.pts.map((p) => mu.map((m, j) => pi[j] * pdf(p, m, cov[j])));
        const resp = dens.map((d) => { const s = d.reduce((a, b) => a + b, 0) || 1e-300; return d.map((v) => v / s); });
        const ll = dens.reduce((s, d) => s + Math.log(d.reduce((a, b) => a + b, 0) || 1e-300), 0);
        S.hist.push({ mu: mu.map((m) => m.slice()), cov: cov.map((c) => c.map((row) => row.slice())), pi: pi.slice(), resp, ll });
        const Nk = mu.map((_, j) => resp.reduce((s, rr) => s + rr[j], 0));
        mu = mu.map((_, j) => [0, 1].map((d) => resp.reduce((s, rr, i) => s + rr[j] * S.pts[i][d], 0) / Nk[j]));
        cov = mu.map((m, j) => { let a = 1e-4, b = 0, c = 1e-4; S.pts.forEach((p, i) => { const w = resp[i][j] / Nk[j], dx = p[0] - m[0], dy = p[1] - m[1]; a += w * dx * dx; b += w * dx * dy; c += w * dy * dy; }); return [[a, b], [b, c]]; });
        pi = Nk.map((v) => v / n);
      }
      S.q = null;
    },
    pointer(S, x, y) { const P = this.P; if (!P || !P.has(x, y)) { if (S.q != null) { S.q = null; return true; } return false; } let b = 0, bd = 1e9; S.pts.forEach((p, i) => { const d = (P.X(p[0]) - x) ** 2 + (P.Y(p[1]) - y) ** 2; if (d < bd) { bd = d; b = i; } }); if (S.q !== b) { S.q = b; return true; } return false; },
    readouts(S, k) { const h = S.hist[Math.min(29, Math.floor(k / 2))]; const out = [["EM iteration", Math.min(29, Math.floor(k / 2))], ["log-likelihood", h.ll.toFixed(1)], ["weights π", h.pi.map((v) => v.toFixed(2)).join(" / ")]]; if (S.q != null) out.push(["hovered point membership", h.resp[S.q].map((v) => v.toFixed(2)).join(" / ")]); return out; },
    draw(V, S, k) {
      const it = Math.min(29, Math.floor(k / 2)), h = S.hist[it];
      const P = this.P = V.plot({ x: 28, y: 14, w: 320, h: 320 }).axes({ xl: "feature 1", yl: "feature 2" });
      S.pts.forEach((p, i) => { const j = ml.argmax(h.resp[i]); V.dot(P.X(p[0]), P.Y(p[1]), i === S.q ? 6.5 : 4, CL[j], { opacity: 0.25 + 0.75 * (h.resp[i][j] - 1 / S.params.K) / (1 - 1 / S.params.K) }); });
      h.mu.forEach((m, j) => {
        const [l1, l2, ang] = eig2(h.cov[j]);
        [1, 2].forEach((s) => V.el("ellipse", { cx: P.X(m[0]), cy: P.Y(m[1]), rx: s * Math.sqrt(l1) * P.w, ry: s * Math.sqrt(l2) * P.h, transform: `rotate(${(-ang * 180) / Math.PI} ${P.X(m[0])} ${P.Y(m[1])})`, class: "s-" + CL[j], "stroke-width": s === 1 ? 2.5 : 1.2, "stroke-dasharray": s === 2 ? "5 4" : null }));
        V.circle(P.X(m[0]), P.Y(m[1]), 4, CL[j]);
      });
      if (S.q != null) { const p = S.pts[S.q]; V.circle(P.X(p[0]), P.Y(p[1]), 9, "ink", { ring: true, w: 2 }); }
      const L = V.plot({ x: 410, y: 30, w: 200, h: 120, xr: [0, 29], yr: [Math.min(...S.hist.map((v) => v.ll)), Math.max(...S.hist.map((v) => v.ll)) + 1] }).axes({ xl: "EM iteration", grid: false });
      V.text(410, 16, "log-likelihood (higher = better fit)", "ink", { bold: true, size: 11 });
      V.polyline(S.hist.slice(0, it + 1).map((v, j) => [L.X(j), L.Y(v.ll)]), "purple", 2.5);
      const memb = S.q != null ? h.resp[S.q] : null;
      V.text(410, 200, memb ? "soft membership of the hovered point" : "component weights π", "ink", { bold: true, size: 11 });
      (memb || h.pi).forEach((v, j) => { V.text(410, 222 + j * 24, `#${j + 1}`, CL[j], { size: 11, bold: true }); V.meter(436, 218 + j * 24, 130, v, CL[j], v.toFixed(2)); });
    },
  });

  // ======================================================== UNSUPERVISED 5. PCA
  R({
    id: "ml-pca", svg: true, group: "Machine Learning", title: "PCA: find the direction with the most spread",
    link: ML + "04_Unsupervised_Learning/05_PCA/", steps: 90, rate: 6, seed: 4,
    params: [{ id: "rho", label: "correlation between the features", min: 0, max: 0.95, step: 0.05, value: 0.8, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "Try every direction", text: "Spin a line through the centre of the data. Project every point onto it (dashed) and measure the <b>variance</b> of the projected positions. Some directions keep the points spread out, others squash them together." },
      { name: "Principal components", text: "The direction with the <b>largest variance</b> is the first principal component, <b>PC1</b>. PC2 is at a right angle to it and holds the rest. Mathematically, these are the eigenvectors of the covariance matrix." },
      { name: "Keep PC1 only", text: "Replace each point (two numbers) by its position along PC1 (one number). The percentage tells how much of the total spread we kept. With highly correlated features, one number keeps almost everything." },
    ],
    phase: byK([0, 45, 60]),
    init(S, r) {
      const rho = S.params.rho;
      S.pts = Array.from({ length: 70 }, () => { const a = r.normal(), b = r.normal(); return [1.2 * a, 1.2 * (rho * a + Math.sqrt(1 - rho * rho) * b)]; });
      const mx = ml.mean(S.pts.map((p) => p[0])), my = ml.mean(S.pts.map((p) => p[1]));
      S.pts = S.pts.map((p) => [p[0] - mx, p[1] - my]);
      const c = [[ml.mean(S.pts.map((p) => p[0] * p[0])), ml.mean(S.pts.map((p) => p[0] * p[1]))], [0, ml.mean(S.pts.map((p) => p[1] * p[1]))]];
      c[1][0] = c[0][1]; S.C = c;
      const [l1, l2, ang] = eig2(c); S.l = [l1, l2]; S.ang = ((ang * 180) / Math.PI + 180) % 180;
      S.var = (deg) => { const t = (deg * Math.PI) / 180, u = [Math.cos(t), Math.sin(t)]; return u[0] * u[0] * c[0][0] + 2 * u[0] * u[1] * c[0][1] + u[1] * u[1] * c[1][1]; };
    },
    angle(S, k, f) { return k < 45 ? (180 * (k + f)) / 45 : k < 60 ? lerp(180, 180 + S.ang, ease(clamp((k - 45 + f) / 10, 0, 1))) % 180 : S.ang; },
    readouts(S, k) { const a = this.angle(S, k, 0); return [["line angle", a.toFixed(0) + "°"], ["variance along the line", S.var(a).toFixed(3)], ["PC1 explains", pct(S.l[0] / (S.l[0] + S.l[1]))], ["PC2 explains", pct(S.l[1] / (S.l[0] + S.l[1]))]]; },
    draw(V, S, k, f) {
      const a = this.angle(S, k, f), t = (a * Math.PI) / 180, u = [Math.cos(t), Math.sin(t)];
      const P = V.plot({ x: 28, y: 14, w: 320, h: 320, xr: [-4, 4], yr: [-4, 4] }).axes({ xl: "feature 1 (centred)", yl: "feature 2 (centred)" });
      const slide = k >= 60 ? ease(clamp((k - 60 + f) / 15, 0, 1)) : 0;
      V.line(P.X(-5 * u[0]), P.cy(-5 * u[1]), P.X(5 * u[0]), P.cy(5 * u[1]), k >= 45 ? "purple" : "ink", 2.5);
      if (k >= 45) { const v = [-u[1], u[0]]; V.line(P.X(-3 * v[0]), P.Y(-3 * v[1]), P.X(3 * v[0]), P.Y(3 * v[1]), "green", 1.5, { "stroke-dasharray": "6 4" }); V.label(P.X(3.3 * u[0]), P.Y(3.3 * u[1]) - 12, "PC1", "purple", { size: 10, bold: true }); V.label(P.X(2.6 * v[0]), P.Y(2.6 * v[1]) - 12, "PC2", "green", { size: 10, bold: true }); }
      S.pts.forEach((p) => {
        const s = p[0] * u[0] + p[1] * u[1], q = [s * u[0], s * u[1]];
        if (slide < 1) V.line(P.X(p[0]), P.Y(p[1]), P.X(q[0]), P.Y(q[1]), "faint", 0.8, { "stroke-dasharray": "2 3", opacity: 1 - slide });
        V.dot(P.X(lerp(p[0], q[0], slide)), P.Y(lerp(p[1], q[1], slide)), 3.6, "blue");
        V.circle(P.X(q[0]), P.Y(q[1]), 2, "purple");
      });
      const G = V.plot({ x: 410, y: 30, w: 200, h: 120, xr: [0, 180], yr: [0, S.l[0] * 1.1] }).axes({ xl: "line angle (degrees)", xt: [0, 90, 180], grid: false });
      V.text(410, 16, "variance of the projections", "ink", { bold: true, size: 11 });
      G.curve((d) => S.var(d), "faint", 1.5);
      V.line(G.X(S.ang), G.y, G.X(S.ang), G.y + G.h, "purple", 1, { "stroke-dasharray": "3 3" });
      V.dot(G.X(a), G.Y(S.var(a)), 5, k >= 45 ? "purple" : "ink");
      V.text(410, 200, "share of total spread kept", "ink", { bold: true, size: 11 });
      V.meter(410, 214, 140, S.var(a) / (S.l[0] + S.l[1]), "purple", pct(S.var(a) / (S.l[0] + S.l[1])));
      V.text(410, 254, "covariance matrix", "faint", { size: 11 });
      V.text(410, 274, `[ ${S.C[0][0].toFixed(2)}  ${S.C[0][1].toFixed(2)} ]`, "ink", { mono: true, size: 12 });
      V.text(410, 292, `[ ${S.C[1][0].toFixed(2)}  ${S.C[1][1].toFixed(2)} ]`, "ink", { mono: true, size: 12 });
      V.text(410, 316, `eigenvalues ${S.l[0].toFixed(2)}, ${S.l[1].toFixed(2)}`, "faint", { size: 11, mono: true });
    },
  });

  // ======================================================== UNSUPERVISED 6. t-SNE
  function tsne(X, perp, iters, r, snapEvery) {
    const n = X.length, D = X.map((a) => X.map((b) => ml.d2(a, b))), P = X.map(() => new Array(n).fill(0)), H = Math.log(perp);
    for (let i = 0; i < n; i++) {
      let beta = 1, lo = -Infinity, hi = Infinity;
      for (let t = 0; t < 60; t++) {
        let s = 0, sd = 0; const row = D[i].map((d, j) => (j === i ? 0 : Math.exp(-d * beta)));
        row.forEach((v, j) => { s += v; sd += v * D[i][j]; });
        const h = Math.log(s || 1e-300) + (beta * sd) / (s || 1e-300);
        row.forEach((v, j) => (P[i][j] = v / (s || 1e-300)));
        if (Math.abs(h - H) < 1e-5) break;
        if (h > H) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; } else { hi = beta; beta = lo === -Infinity ? beta / 2 : (beta + lo) / 2; }
      }
    }
    const Ps = P.map((row, i) => row.map((v, j) => Math.max((v + P[j][i]) / (2 * n), 1e-12)));
    let Y = X.map(() => [r.normal() * 1e-2, r.normal() * 1e-2]); const vel = Y.map(() => [0, 0]), gains = Y.map(() => [1, 1]); const snaps = [];
    for (let it = 0; it < iters; it++) {
      const ex = it < 100 ? 4 : 1, mom = it < 120 ? 0.5 : 0.8;
      const num = Y.map((a) => Y.map((b) => 1 / (1 + ml.d2(a, b)))); let Z = 0; num.forEach((row, i) => row.forEach((v, j) => { if (i !== j) Z += v; }));
      for (let i = 0; i < n; i++) {
        const g = [0, 0];
        for (let j = 0; j < n; j++) { if (i === j) continue; const m = (ex * Ps[i][j] - num[i][j] / Z) * num[i][j]; g[0] += 4 * m * (Y[i][0] - Y[j][0]); g[1] += 4 * m * (Y[i][1] - Y[j][1]); }
        for (let d = 0; d < 2; d++) { gains[i][d] = Math.sign(g[d]) === Math.sign(vel[i][d]) ? gains[i][d] * 0.8 : gains[i][d] + 0.2; gains[i][d] = Math.max(gains[i][d], 0.01); vel[i][d] = mom * vel[i][d] - 100 * gains[i][d] * g[d]; }
      }
      Y = Y.map((y, i) => [y[0] + vel[i][0], y[1] + vel[i][1]]);
      const mx = ml.mean(Y.map((y) => y[0])), my = ml.mean(Y.map((y) => y[1])); Y = Y.map((y) => [y[0] - mx, y[1] - my]);
      if (it % snapEvery === 0 || it === iters - 1) {
        let kl = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) kl += Ps[i][j] * Math.log(Ps[i][j] / Math.max(num[i][j] / Z, 1e-12));
        snaps.push({ it, Y: Y.map((y) => y.slice()), kl });
      }
    }
    return snaps;
  }
  R({
    id: "ml-tsne", svg: true, group: "Machine Learning", title: "t-SNE: keep neighbours together when squashing many dimensions into two",
    link: ML + "04_Unsupervised_Learning/06_tSNE_and_UMAP/", steps: 50, rate: 5, seed: 33,
    params: [{ id: "perp", label: "perplexity (neighbours each point cares about)", min: 3, max: 30, step: 1, value: 12 }],
    phases: [
      { name: "Random start", text: "60 points live in <b>10 dimensions</b> (4 hidden groups; colours are only for you, t-SNE never sees them). Left: a plain linear projection (PCA). Right: t-SNE starts with every point at a random spot near the centre." },
      { name: "Pull neighbours, push strangers", text: "t-SNE computes, in 10-D, who is whose neighbour (probabilities P). In 2-D it computes the same thing (Q) and moves points to make Q match P: <b>neighbours attract, everything else repels</b>. Early on the attraction is exaggerated so groups form fast." },
      { name: "Final map", text: "Groups that were close in 10-D form tight islands. Read it carefully: <b>distances between islands and island sizes mean little</b>; only \"who is next to whom\" is kept. Change the perplexity to see a different map of the same data." },
    ],
    phase: byK([0, 2, 30]),
    init(S, r) {
      const d = 10, centers = Array.from({ length: 4 }, () => Array.from({ length: d }, () => r.normal() * 2.2));
      S.X = []; S.lab = [];
      for (let i = 0; i < 60; i++) { const c = i % 4; S.lab.push(c); S.X.push(centers[c].map((v) => v + r.normal())); }
      const m = Array.from({ length: d }, (_, j) => ml.mean(S.X.map((x) => x[j]))), Xc = S.X.map((x) => x.map((v, j) => v - m[j]));
      const pc = (excl) => { let v = Array.from({ length: d }, () => r.normal()); for (let t = 0; t < 100; t++) { let w = new Array(d).fill(0); Xc.forEach((x) => { const s = ml.dot(x, v); x.forEach((xv, j) => (w[j] += s * xv)); }); if (excl) { const s = ml.dot(w, excl); w = w.map((a, j) => a - s * excl[j]); } const nn = Math.hypot(...w); v = w.map((a) => a / nn); } return v; };
      const v1 = pc(), v2 = pc(v1); S.pca = Xc.map((x) => [ml.dot(x, v1), ml.dot(x, v2)]);
      S.snaps = tsne(S.X, S.params.perp, 400, r, 8);
    },
    readouts(S, k) { const s = S.snaps[Math.min(S.snaps.length - 1, k)]; return [["t-SNE iteration", s.it], ["KL divergence (mismatch of P and Q)", s.kl.toFixed(3)], ["perplexity", S.params.perp], ["original dimensions", 10]]; },
    draw(V, S, k, f) {
      const i0 = Math.min(S.snaps.length - 1, k), i1 = Math.min(S.snaps.length - 1, k + 1), A = S.snaps[i0].Y, B = S.snaps[i1].Y;
      const Y = A.map((a, i) => [lerp(a[0], B[i][0], f), lerp(a[1], B[i][1], f)]);
      const box = (pts, x, y, w, h, title, note) => {
        const s = Math.max(1e-9, ...pts.map((p) => Math.max(Math.abs(p[0]), Math.abs(p[1])))) * 1.1;
        const P = V.plot({ x, y, w, h, xr: [-s, s], yr: [-s, s] }).axes({ grid: false });
        pts.forEach((p, i) => V.dot(P.X(p[0]), P.Y(p[1]), 4.2, CL[S.lab[i]]));
        V.text(x + w / 2, y - 8, title, "ink", { size: 12, bold: true, anchor: "middle" });
        V.text(x + w / 2, y + h + 14, note, "faint", { size: 10, anchor: "middle" });
      };
      box(S.pca, 24, 30, 260, 280, "PCA (straight projection)", "a flat view lets some groups overlap");
      box(Y, 350, 30, 260, 280, "t-SNE", `iteration ${S.snaps[i0].it}${S.snaps[i0].it < 100 ? " (exaggerated attraction)" : ""}`);
      V.arrow(292, 170, 342, 170, "faint", 1.5);
    },
  });

  // ======================================================== UNSUPERVISED 7. Isolation forest
  R({
    id: "ml-isolation-forest", svg: true, group: "Machine Learning", title: "Isolation forest: outliers are easy to cut off",
    link: ML + "04_Unsupervised_Learning/07_Anomaly_Detection/", steps: 60, rate: 5, seed: 19, hint: "hover the score map to read a score",
    params: [{ id: "thr", label: "anomaly score threshold", min: 0.45, max: 0.75, step: 0.01, value: 0.6, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "Random cuts", text: "Pick a random feature and a random cut-off, and repeat inside the piece that holds the point. An <b>outlier</b> (left) sits alone, so it is isolated after very few cuts. A <b>normal point</b> (middle) is surrounded by others and needs many cuts." },
      { name: "Score every point", text: "Do this with many random trees and average the number of cuts (the <b>path length</b>). Short paths mean anomalous: the score is close to 1. Points flagged above the <b>threshold</b> are circled in red." },
    ],
    phase: byK([0, 40]),
    init(S, r) {
      S.pts = ml.blobs(r, 90, [[0.45, 0.5], [0.62, 0.58]], 0.07).map((q) => [q[0], q[1]]).concat([[0.1, 0.12], [0.9, 0.85], [0.12, 0.88], [0.88, 0.2], [0.55, 0.05]]);
      const n = S.pts.length;
      S.out = n - 3; S.norm = S.pts.reduce((b, p, i) => (i < n - 5 && ml.d2(p, [0.5, 0.54]) < ml.d2(S.pts[b], [0.5, 0.54]) ? i : b), 0);
      const isolate = (i) => { const cuts = []; let box = [0, 1, 0, 1], inside = S.pts.map((_, j) => j); while (inside.length > 1 && cuts.length < 40) { const f = r() < 0.5 ? 0 : 1, lo = Math.min(...inside.map((j) => S.pts[j][f])), hi = Math.max(...inside.map((j) => S.pts[j][f])); if (hi <= lo) break; const t = lo + r() * (hi - lo); cuts.push({ f, t, box: box.slice() }); const left = S.pts[i][f] < t; inside = inside.filter((j) => (S.pts[j][f] < t) === left); box = f === 0 ? (left ? [box[0], t, box[2], box[3]] : [t, box[1], box[2], box[3]]) : left ? [box[0], box[1], box[2], t] : [box[0], box[1], t, box[3]]; } return { cuts, box }; };
      S.isoOut = isolate(S.out); S.isoNorm = isolate(S.norm);
      const cn = (m) => (m <= 1 ? 0 : 2 * (Math.log(m - 1) + 0.5772156649) - (2 * (m - 1)) / m);
      const psi = 64, hmax = Math.ceil(Math.log2(psi));
      const build = (idx, d) => { if (d >= hmax || idx.length <= 1) return { size: idx.length }; const f = r() < 0.5 ? 0 : 1, lo = Math.min(...idx.map((j) => S.pts[j][f])), hi = Math.max(...idx.map((j) => S.pts[j][f])); if (hi <= lo) return { size: idx.length }; const t = lo + r() * (hi - lo); return { f, t, L: build(idx.filter((j) => S.pts[j][f] < t), d + 1), R: build(idx.filter((j) => S.pts[j][f] >= t), d + 1) }; };
      S.trees = Array.from({ length: 60 }, () => build(ml.shuffle(r, S.pts.map((_, j) => j)).slice(0, psi), 0));
      const path = (t, p, d) => (t.L ? path(p[t.f] < t.t ? t.L : t.R, p, d + 1) : d + cn(t.size));
      S.score = (p) => 2 ** (-ml.mean(S.trees.map((t) => path(t, p, 0))) / cn(psi));
      S.scores = S.pts.map(S.score); S.q = null;
      const G = 26; S.G = G; S.heat = Array.from({ length: G * G }, (_, i) => S.score([((i % G) + 0.5) / G, 1 - (Math.floor(i / G) + 0.5) / G]));
    },
    pointer(S, x, y) { const P = this.P; const q = P && P.has(x, y) ? [P.ux(x), P.uy(y)] : null; if (String(q) !== String(S.q)) { S.q = q; return true; } return false; },
    readouts(S) { const flagged = S.scores.filter((s) => s >= S.params.thr).length; const out = [["cuts to isolate the outlier", S.isoOut.cuts.length], ["cuts to isolate the normal point", S.isoNorm.cuts.length], ["points flagged", `${flagged} of ${S.pts.length}`]]; if (S.q) out.push(["anomaly score here", S.score(S.q).toFixed(3)]); return out; },
    draw(V, S, k, f) {
      const panel = (iso, who, x, title, c) => {
        const P = V.plot({ x, y: 30, w: 190, h: 190 }); V.rect(x, 30, 190, 190, "soft", { rx: 4 });
        const nShow = k >= 40 ? iso.cuts.length : Math.min(iso.cuts.length, Math.floor(((k + f) / 38) * Math.max(S.isoOut.cuts.length, S.isoNorm.cuts.length)));
        iso.cuts.slice(0, nShow).forEach((ct) => { const [x0, x1, y0, y1] = ct.box; if (ct.f === 0) V.line(P.X(ct.t), P.Y(y0), P.X(ct.t), P.Y(y1), "faint", 1.2); else V.line(P.X(x0), P.Y(ct.t), P.X(x1), P.Y(ct.t), "faint", 1.2); });
        S.pts.forEach((p, i) => V.dot(P.X(p[0]), P.Y(p[1]), i === who ? 5.5 : 2.6, i === who ? c : "soft"));
        if (nShow === iso.cuts.length) { const [x0, x1, y0, y1] = iso.box; V.rect(P.X(x0), P.Y(y1), P.X(x1) - P.X(x0), P.Y(y0) - P.Y(y1), c, { outline: true, "stroke-width": 2.5, rx: 1 }); }
        V.text(x + 95, 18, title, c, { size: 12, bold: true, anchor: "middle" });
        V.text(x + 95, 236, `${nShow} cut${nShow === 1 ? "" : "s"}`, c, { size: 16, bold: true, anchor: "middle", mono: true });
      };
      panel(S.isoOut, S.out, 16, "isolating an outlier", "red");
      panel(S.isoNorm, S.norm, 218, "isolating a normal point", "blue");
      const P = this.P = V.plot({ x: 424, y: 30, w: 200, h: 200 }), G = S.G, cw = 200 / G;
      V.text(524, 18, "anomaly score map", "ink", { size: 12, bold: true, anchor: "middle" });
      if (k >= 40) S.heat.forEach((s, i) => V.rect(424 + (i % G) * cw, 30 + Math.floor(i / G) * cw, cw + 0.5, cw + 0.5, s >= S.params.thr ? "red" : "blue", { rx: 0, opacity: clamp((s - 0.35) * 1.6, 0.04, 0.55) }));
      V.rect(424, 30, 200, 200, "soft", { outline: true, rx: 4 });
      S.pts.forEach((p, i) => { V.dot(P.X(p[0]), P.Y(p[1]), 2.6, "ink"); if (k >= 40 && S.scores[i] >= S.params.thr) V.circle(P.X(p[0]), P.Y(p[1]), 6, "red", { ring: true, w: 2 }); });
      if (S.q && k >= 40) V.circle(P.X(S.q[0]), P.Y(S.q[1]), 7, "ink", { ring: true, w: 2 });
      V.text(20, 280, "score = 2^( −average cuts ÷ c(n) )", "ink", { size: 12, mono: true });
      V.text(20, 302, "few cuts → score near 1 (anomaly)     many cuts → score near 0.5 or below (normal)", "faint", { size: 11 });
      V.text(20, 330, `${S.trees.length} random trees, each built on ${64} sampled points`, "faint", { size: 11 });
    },
  });

  // ======================================================== UNSUPERVISED 8. Apriori association rules
  const ITEMS = ["bread", "milk", "eggs", "butter", "jam", "tea"];
  const BASKETS = [[0, 1, 3], [0, 3, 4], [1, 2], [0, 1, 3, 4], [0, 3], [1, 5], [0, 1, 2, 3], [2, 5], [0, 4], [0, 1, 3], [1, 2, 5], [0, 3, 4]];
  R({
    id: "ml-apriori", svg: true, group: "Machine Learning", title: "Apriori: frequent itemsets and association rules",
    link: ML + "04_Unsupervised_Learning/08_Association_Rules/", steps: 60, rate: 4, seed: 1,
    params: [{ id: "sup", label: "minimum support (baskets)", min: 2, max: 6, step: 1, value: 3 }, { id: "conf", label: "minimum confidence", min: 0.4, max: 1, step: 0.05, value: 0.7, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "Count single items", text: "<b>Support</b> = how many baskets contain the item. Items below the minimum support are dropped (faded)." },
      { name: "Pairs", text: "Only pairs made of <b>frequent items</b> are counted. This is the Apriori trick: if an item is rare, every set containing it is rare too, so it is never checked." },
      { name: "Triples", text: "Triples are built only from frequent pairs, and counted the same way." },
      { name: "Rules", text: "From each frequent set, make rules <b>A → B</b>. <b>Confidence</b> = support(A and B) ÷ support(A): how often B is bought when A is. <b>Lift</b> = confidence ÷ how common B is; lift above 1 means A really raises the chance of B." },
    ],
    phase: byK([0, 14, 28, 42]),
    init(S) {
      const N = BASKETS.length, sup = (set) => BASKETS.filter((b) => set.every((i) => b.includes(i))).length;
      const L1 = ITEMS.map((_, i) => [i]), C2 = [], C3 = [];
      const f1 = L1.filter((s) => sup(s) >= S.params.sup).map((s) => s[0]);
      for (let a = 0; a < f1.length; a++) for (let b = a + 1; b < f1.length; b++) C2.push([f1[a], f1[b]]);
      const F2 = C2.filter((s) => sup(s) >= S.params.sup), key = (s) => s.join(",");
      const F2k = new Set(F2.map(key));
      F2.forEach((a) => F2.forEach((b) => { if (a[0] === b[0] && a[1] < b[1]) { const c = [a[0], a[1], b[1]]; if (F2k.has(key([c[1], c[2]])) && !C3.some((x) => key(x) === key(c))) C3.push(c); } }));
      const F3 = C3.filter((s) => sup(s) >= S.params.sup);
      S.levels = [L1, C2, C3]; S.sup = sup; S.N = N;
      S.rules = [];
      [...F2, ...F3].forEach((s) => s.forEach((b) => { const A = s.filter((x) => x !== b), conf = sup(s) / sup(A), lift = conf / (sup([b]) / N); if (conf >= S.params.conf - 1e-9) S.rules.push({ A, b, conf, lift, s: sup(s) }); }));
      S.rules.sort((a, b) => b.lift - a.lift || b.conf - a.conf);
    },
    readouts(S) { const fr = (L) => L.filter((s) => S.sup(s) >= S.params.sup).length; return [["frequent single items", fr(S.levels[0])], ["pairs counted / frequent", `${S.levels[1].length} / ${fr(S.levels[1])}`], ["triples counted / frequent", `${S.levels[2].length} / ${fr(S.levels[2])}`], ["rules kept", S.rules.length]]; },
    draw(V, S, k) {
      const lvl = k < 14 ? 0 : k < 28 ? 1 : k < 42 ? 2 : 3, nm = (s) => s.map((i) => ITEMS[i]).join(" + ");
      const cands = lvl < 3 ? S.levels[lvl] : [], cur = cands.length ? cands[Math.floor(((k % 14) / 14) * cands.length)] : null;
      const tx = 74, ty = 46, cw = 32, rh = 23;
      V.text(14, 18, "12 shopping baskets", "ink", { bold: true, size: 12 });
      ITEMS.forEach((it, j) => V.text(tx + j * cw + cw / 2, ty - 12, it, cur && cur.includes(j) ? "purple" : "faint", { size: 9, anchor: "middle", bold: cur && cur.includes(j) }));
      BASKETS.forEach((b, i) => {
        const y = ty + i * rh, hit = cur && cur.every((j) => b.includes(j));
        if (hit) V.rect(14, y - 2, tx + 6 * cw - 10, rh - 3, "purple", { rx: 4, opacity: 0.14 });
        V.text(20, y + rh / 2 - 2, `#${i + 1}`, "faint", { size: 10, mono: true });
        ITEMS.forEach((_, j) => { if (b.includes(j)) V.dot(tx + j * cw + cw / 2, y + rh / 2 - 2, 6, cur && cur.includes(j) ? "purple" : "blue"); else V.circle(tx + j * cw + cw / 2, y + rh / 2 - 2, 2, "grid"); });
      });
      const X0 = 300;
      if (lvl < 3) {
        V.text(X0, 18, ["single items", "candidate pairs", "candidate triples"][lvl] + `  (support ≥ ${S.params.sup})`, "ink", { bold: true, size: 12 });
        if (!cands.length) V.text(X0, 50, "none: nothing frequent to build from", "faint", { size: 12 });
        const rowH = Math.min(22, 290 / Math.max(1, cands.length));
        cands.forEach((s, i) => {
          const y = 40 + i * rowH, sv = S.sup(s), ok = sv >= S.params.sup, on = cur === s;
          V.text(X0, y + rowH / 2, nm(s), on ? "purple" : ok ? "ink" : "faint", { size: Math.min(11, rowH - 2), bold: on, opacity: ok ? 1 : 0.6 });
          V.rect(X0 + 170, y + rowH / 2 - 5, 12 * sv, 10, ok ? "blue" : "grid", { rx: 2 });
          V.text(X0 + 176 + 12 * sv, y + rowH / 2, String(sv), "faint", { size: 10, mono: true });
        });
        V.line(X0 + 170 + 12 * S.params.sup, 34, X0 + 170 + 12 * S.params.sup, 330, "red", 1.5, { "stroke-dasharray": "4 3" });
      } else {
        V.text(X0, 18, `rules with confidence ≥ ${S.params.conf.toFixed(2)}`, "ink", { bold: true, size: 12 });
        V.text(X0, 40, "rule", "faint", { size: 10 }); V.text(X0 + 200, 40, "conf.", "faint", { size: 10 }); V.text(X0 + 250, 40, "lift", "faint", { size: 10 });
        if (!S.rules.length) V.text(X0, 64, "no rule passes: lower the thresholds", "faint", { size: 12 });
        S.rules.slice(0, 11).forEach((ru, i) => { const y = 62 + i * 25; V.text(X0, y, `${nm(ru.A)} → ${ITEMS[ru.b]}`, ru.lift > 1 ? "ink" : "faint", { size: 11 }); V.text(X0 + 200, y, ru.conf.toFixed(2), "ink", { size: 11, mono: true }); V.text(X0 + 250, y, ru.lift.toFixed(2), ru.lift > 1 ? "green" : "red", { size: 11, mono: true, bold: true }); });
      }
    },
  });
})();
