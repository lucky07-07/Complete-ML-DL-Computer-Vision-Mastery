/* Algorithm Atlas visuals: hands-on. Each scene runs the REAL algorithm and
 * re-runs it when a slider moves or a point is clicked (see params / compute /
 * pointer in ascii-engine.js). Ink: 1 ink, 2 faint, 3 blue, 4 purple, 5 orange.
 */
(function () {
  "use strict";
  const A = window.ASCII, R = A.register;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const byRanges = (ranges) => (S, k) => { for (let i = ranges.length - 1; i >= 0; i--) if (k >= ranges[i]) return i; return 0; };
  // shared plot box for data in [0,1] x [0,1]
  const PX = (x) => 3 + x * 58, PY = (y) => 1 + (1 - y) * 19;
  const UX = (gx) => clamp((gx - 3) / 58, 0, 1), UY = (gy) => clamp(1 - (gy - 1) / 19, 0, 1);
  const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  const pct = (v) => Math.round(v * 100) + "%";
  const SYM = ["o", "x"];

  // two-class data shared by the tree scenes: class 1 inside a tilted band, 12% label noise
  function bandData(r, n) {
    const out = [];
    for (let i = 0; i < n; i++) {
      const x = r(), y = r();
      let c = Math.abs(y - (0.25 + 0.5 * x)) < 0.17 ? 1 : 0;
      if (r() < 0.12) c = 1 - c;
      out.push([x, y, c]);
    }
    return out;
  }

  // ---------- CART (Gini), grown best-first so each step adds one split ----
  function gini(rows) { if (!rows.length) return 0; const p = rows.filter((q) => q[2]).length / rows.length; return 2 * p * (1 - p); }
  function bestSplit(rows, feats) {
    let best = null; const n = rows.length, g0 = gini(rows);
    feats.forEach((f) => {
      const s = rows.slice().sort((a, b) => a[f] - b[f]);
      for (let i = 1; i < n; i++) {
        if (s[i][f] === s[i - 1][f]) continue;
        const L = s.slice(0, i), Rr = s.slice(i);
        const gain = g0 - (L.length * gini(L) + Rr.length * gini(Rr)) / n;
        if (!best || gain > best.gain + 1e-12) best = { f, t: (s[i][f] + s[i - 1][f]) / 2, gain };
      }
    });
    return best;
  }
  function growTree(rows, maxDepth, r, featPick) {
    const mk = (rows, depth, box) => ({ rows, depth, box, maj: rows.filter((q) => q[2]).length * 2 >= rows.length ? 1 : 0, order: Infinity });
    const root = mk(rows, 0, [0, 1, 0, 1]); const nodes = [root]; let order = 0;
    const cand = (nd) => { if (nd.depth >= maxDepth || nd.rows.length < 2 || gini(nd.rows) === 0) return null; const sp = bestSplit(nd.rows, featPick ? featPick(r) : [0, 1]); return sp && sp.gain > 1e-9 ? sp : null; };
    const open = [[root, cand(root)]];
    while (true) {
      let bi = -1; open.forEach(([nd, sp], i) => { if (sp && (bi < 0 || sp.gain * nd.rows.length > open[bi][1].gain * open[bi][0].rows.length)) bi = i; });
      if (bi < 0) break;
      const [nd, sp] = open.splice(bi, 1)[0];
      nd.f = sp.f; nd.t = sp.t; nd.order = order++;
      const [x0, x1, y0, y1] = nd.box;
      const lb = sp.f === 0 ? [x0, sp.t, y0, y1] : [x0, x1, y0, sp.t], rb = sp.f === 0 ? [sp.t, x1, y0, y1] : [x0, x1, sp.t, y1];
      nd.L = mk(nd.rows.filter((q) => q[sp.f] < sp.t), nd.depth + 1, lb);
      nd.R = mk(nd.rows.filter((q) => q[sp.f] >= sp.t), nd.depth + 1, rb);
      nodes.push(nd.L, nd.R); open.push([nd.L, cand(nd.L)], [nd.R, cand(nd.R)]);
    }
    return { root, splits: order, nodes };
  }
  // prediction using only the first `upto` splits
  function treeLeaf(tree, p, upto = Infinity) { let nd = tree.root; while (nd.order < upto && nd.L) nd = p[nd.f] < nd.t ? nd.L : nd.R; return nd; }
  const acc = (pred, rows) => rows.filter((q) => pred(q) === q[2]).length / rows.length;

  // ===================================================================== k-NN
  R({
    id: "knn", group: "Machine Learning", title: "k-Nearest Neighbours: ask the closest examples",
    link: "11_Algorithm_Atlas/01_Machine_Learning/knn/", steps: 70, rate: 8, seed: 5,
    hint: "click or drag on the grid to move the question point @",
    params: [{ id: "k", label: "k", min: 1, max: 15, step: 2, value: 3 }],
    phases: [
      { name: "Ask the neighbours", text: "Find the <b>k</b> training points closest to <code>@</code> and let them vote. The majority class is the prediction." },
      { name: "Paint the map", text: "Do the same vote for every spot on the grid. Small k follows single points (jagged); large k smooths the map." },
    ],
    phase: byRanges([0, 10]),
    init(S, r) {
      S.pts = [];
      for (let i = 0; i < 44; i++) { const c = i % 2; S.pts.push([clamp((c ? 0.63 : 0.37) + r.normal() * 0.15, 0.02, 0.98), clamp((c ? 0.62 : 0.38) + r.normal() * 0.15, 0.02, 0.98), c]); }
      S.q = [0.5, 0.5];
    },
    vote(S, p) {
      const k = S.params.k, near = S.pts.map((q, i) => [d2(p, q), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, k);
      const ones = near.filter(([, i]) => S.pts[i][2]).length;
      return { near, ones, pred: ones * 2 > k ? 1 : 0 };
    },
    compute(S) {
      S.map = [];
      for (let gy = 1; gy <= 20; gy++) { const row = []; for (let gx = 3; gx <= 61; gx++) row.push(this.vote(S, [UX(gx), UY(gy)]).pred); S.map.push(row); }
    },
    pointer(S, gx, gy, t) { if (t === "down" || t === "drag") { S.q = [UX(gx), UY(gy)]; return true; } return false; },
    readouts(S) { const v = this.vote(S, S.q); return [["k", S.params.k], ["votes o : x", `${S.params.k - v.ones} : ${v.ones}`], ["prediction", SYM[v.pred]], ["k-th distance", Math.sqrt(v.near[v.near.length - 1][0]).toFixed(3)]]; },
    render(g, S, k) {
      const upto = k < 10 ? -1 : Math.min(58, Math.round((k - 10) / 59 * 58));
      for (let gy = 1; gy <= 20; gy++) for (let c = 0; c <= upto; c++) g.set(3 + c, gy, ".", S.map[gy - 1][c] ? 4 : 3);
      g.line(2, 0, 2, 21, "|", 2); g.line(2, 21, 62, 21, "-", 2);
      const v = this.vote(S, S.q);
      v.near.forEach(([, i]) => g.line(PX(S.q[0]), PY(S.q[1]), PX(S.pts[i][0]), PY(S.pts[i][1]), ":", 5));
      S.pts.forEach((p) => g.set(PX(p[0]), PY(p[1]), SYM[p[2]], 1));
      v.near.forEach(([, i]) => g.set(PX(S.pts[i][0]), PY(S.pts[i][1]), SYM[S.pts[i][2]], 5));
      g.set(PX(S.q[0]), PY(S.q[1]), "@", 5);
    },
  });

  // ============================================================= Naive Bayes
  R({
    id: "naive-bayes", group: "Machine Learning", title: "Naive Bayes: prior x likelihood decides",
    link: "11_Algorithm_Atlas/01_Machine_Learning/naive_bayes/", steps: 60, rate: 6, seed: 3,
    params: [{ id: "prior", label: "P(spam) before looking", min: 0.05, max: 0.95, step: 0.05, value: 0.5, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Ham wins", text: "For this value, <b>prior &times; likelihood</b> is larger for ham, so P(spam | x) &lt; 0.5. Each curve is a bell fitted to that class's training values (Gaussian NB)." },
      { name: "Spam wins", text: "Now spam's prior &times; likelihood is larger. Move the prior slider: a rarer class needs stronger evidence, so the switch point moves. With many features, NB multiplies one such curve per feature (the \"naive\" independence assumption)." },
    ],
    init(S, r) {
      S.ham = Array.from({ length: 25 }, () => clamp(0.32 + r.normal() * 0.09, 0, 1));
      S.spam = Array.from({ length: 25 }, () => clamp(0.6 + r.normal() * 0.14, 0, 1));
      const fit = (a) => { const m = a.reduce((s, v) => s + v, 0) / a.length; return [m, Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length)]; };
      S.fh = fit(S.ham); S.fs = fit(S.spam);
      S.pdf = ([m, s], x) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));
      S.post = (x) => { const a = S.params.prior * S.pdf(S.fs, x), b = (1 - S.params.prior) * S.pdf(S.fh, x); return a / (a + b); };
      S.xs = (k) => k / 59;
    },
    phase: (S, k) => (S.post(S.xs(k)) > 0.5 ? 1 : 0),
    readouts(S, k) {
      const x = S.xs(k);
      return [["feature x (e.g. share of links)", x.toFixed(2)], ["P(x | ham)", S.pdf(S.fh, x).toFixed(2)], ["P(x | spam)", S.pdf(S.fs, x).toFixed(2)], ["P(spam | x)", S.post(x).toFixed(3)]];
    },
    render(g, S, k) {
      const X = (x) => 3 + x * 58, top = 1, bot = 15;
      let mx = 0; for (let i = 0; i <= 58; i++) { const x = i / 58; mx = Math.max(mx, S.params.prior * S.pdf(S.fs, x), (1 - S.params.prior) * S.pdf(S.fh, x)); }
      const Y = (v) => bot - v / mx * (bot - top);
      g.line(2, bot, 62, bot, "-", 2);
      for (let i = 0; i <= 58; i++) {
        const x = i / 58;
        g.set(3 + i, Y((1 - S.params.prior) * S.pdf(S.fh, x)), "*", 3);
        g.set(3 + i, Y(S.params.prior * S.pdf(S.fs, x)), "+", 4);
        g.set(3 + i, 21 - Math.round(S.post(x) * 3), "-", 2);
      }
      S.ham.forEach((v) => g.set(X(v), bot + 1, "|", 3)); S.spam.forEach((v) => g.set(X(v), bot + 2, "|", 4));
      const x = S.xs(k); g.line(X(x), top, X(x), bot, ":", 5); g.set(X(x), 21 - Math.round(S.post(x) * 3), "@", 5);
      g.text(4, 0, "* ham: (1-prior) x likelihood", 3); g.text(36, 0, "+ spam: prior x likelihood", 4);
    },
  });

  // =========================================================== Decision tree
  R({
    id: "decision-tree", group: "Machine Learning", title: "Decision tree: one yes/no question at a time",
    link: "11_Algorithm_Atlas/01_Machine_Learning/decision_tree/", steps: 2, rate: 1.5, seed: 21,
    params: [{ id: "depth", label: "max depth", min: 1, max: 8, value: 3 }],
    phases: [
      { name: "One guess", text: "No questions yet: predict the majority class everywhere." },
      { name: "Split", text: "Each step adds the yes/no question (<code>x &lt; t</code> or <code>y &lt; t</code>) that makes the groups purest (lowest <b>Gini</b>). Every box predicts its majority." },
      { name: "Done", text: "The depth limit is reached. Raise it: training accuracy climbs towards 100%, test accuracy much less. That gap is the tree memorising noisy points (<b>overfitting</b>)." },
    ],
    init(S, r) { S.train = bandData(r, 70); S.test = bandData(r, 400); },
    compute(S) {
      S.tree = growTree(S.train, S.params.depth);
      this.steps = S.tree.splits + 3;
    },
    phase: (S, k) => (k === 0 ? 0 : k <= S.tree.splits ? 1 : 2),
    readouts(S, k) {
      const u = Math.min(k, S.tree.splits), pr = (q) => treeLeaf(S.tree, q, u).maj;
      const last = S.tree.nodes.find((n) => n.order === u - 1);
      return [["splits", u], ["latest question", last ? `${"xy"[last.f]} < ${last.t.toFixed(2)}` : "-"], ["train accuracy", pct(acc(pr, S.train))], ["test accuracy", pct(acc(pr, S.test))]];
    },
    render(g, S, k) {
      const u = Math.min(k, S.tree.splits);
      for (let gy = 1; gy <= 20; gy++) for (let gx = 3; gx <= 61; gx++) if ((gx + gy) % 2) g.set(gx, gy, ".", treeLeaf(S.tree, [UX(gx), UY(gy)], u).maj ? 4 : 3);
      S.tree.nodes.forEach((n) => {
        if (n.order >= u) return;
        const [x0, x1, y0, y1] = n.box, ink = n.order === u - 1 ? 5 : 2;
        if (n.f === 0) g.line(PX(n.t), PY(y1), PX(n.t), PY(y0), "|", ink); else g.line(PX(x0), PY(n.t), PX(x1), PY(n.t), "-", ink);
      });
      S.train.forEach((p) => g.set(PX(p[0]), PY(p[1]), SYM[p[2]], 1));
    },
  });

  // =========================================================== Random forest
  R({
    id: "random-forest", group: "Machine Learning", title: "Random forest: many shaky trees, one steady vote",
    link: "11_Algorithm_Atlas/01_Machine_Learning/random_forest/", steps: 25, rate: 3, seed: 21,
    params: [{ id: "depth", label: "max depth of each tree", min: 1, max: 10, value: 8 }],
    phases: [
      { name: "One tree", text: "A single deep tree trained on a <b>bootstrap</b> sample (rows drawn with replacement): sharp, jumpy boxes." },
      { name: "Add trees", text: "Each new tree gets a different sample and a random feature at every split. The map shows the <b>share of votes</b>: darker = more trees agree. Compare the forest with the <b>average single tree</b> in the readouts: the vote cancels many individual mistakes." },
    ],
    phase: (S, k) => (k === 0 ? 0 : 1),
    init(S, r) { S.train = bandData(r, 70); S.test = bandData(r, 400); S.r = r; },
    compute(S) {
      const r = A.rng(99);
      S.trees = [];
      for (let t = 0; t < 25; t++) {
        const boot = S.train.map(() => S.train[r.int(S.train.length)]);
        S.trees.push(growTree(boot, S.params.depth, r, (rr) => [rr.int(2)]));
      }
    },
    share(S, p, n) { let v = 0; for (let t = 0; t < n; t++) v += treeLeaf(S.trees[t], p).maj; return v / n; },
    readouts(S, k) {
      const n = k + 1, f = (q) => (this.share(S, q, n) > 0.5 ? 1 : 0);
      let avg = 0; for (let t = 0; t < n; t++) avg += acc((q) => treeLeaf(S.trees[t], q).maj, S.test);
      return [["trees", n], ["forest test accuracy", pct(acc(f, S.test))], ["average single tree, test", pct(avg / n)], ["forest train accuracy", pct(acc(f, S.train))]];
    },
    render(g, S, k) {
      const n = k + 1;
      for (let gy = 1; gy <= 20; gy++) for (let gx = 3; gx <= 61; gx++) {
        const s = this.share(S, [UX(gx), UY(gy)], n), a = Math.abs(s - 0.5) * 2;   // 0 = split vote, 1 = all agree
        if (a >= 0.6) g.set(gx, gy, ":", s > 0.5 ? 4 : 3); else if (a >= 0.2 && (gx + gy) % 2) g.set(gx, gy, ".", s > 0.5 ? 4 : 3);
      }
      S.train.forEach((p) => g.set(PX(p[0]), PY(p[1]), SYM[p[2]], 1));
    },
  });

  // ======================================================= Gradient boosting
  R({
    id: "gradient-boosting", group: "Machine Learning", title: "Gradient boosting: each tree fixes the leftovers",
    link: "11_Algorithm_Atlas/01_Machine_Learning/gradient_boosting/", steps: 61, rate: 4, seed: 8,
    params: [{ id: "lr", label: "learning rate", min: 0.05, max: 1, step: 0.05, value: 0.3, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Start", text: "Start by predicting the <b>average</b> of all targets: a flat line. The dotted bars are the leftovers (<b>residuals</b>)." },
      { name: "Fix leftovers", text: "Each round fits a tiny tree (one split, a <b>stump</b>) to the residuals and adds it, scaled by the learning rate. The step-shaped prediction bends towards the data." },
      { name: "Small gains", text: "Each new stump now improves the error by under 1% of where we started. More rounds would mostly fit noise: real libraries stop early using a validation set." },
    ],
    init(S, r) {
      S.x = Array.from({ length: 40 }, (_, i) => (i + 0.5) / 40);
      S.y = S.x.map((x) => 0.5 + 0.33 * Math.sin(2 * Math.PI * x) + r.normal() * 0.05);
    },
    compute(S) {
      const n = S.x.length, lr = S.params.lr;
      let F = S.x.map(() => S.y.reduce((s, v) => s + v, 0) / n);
      const mse = () => F.reduce((s, f, i) => s + (S.y[i] - f) ** 2, 0) / n;
      S.F = [F.slice()]; S.mse = [mse()]; S.cut = [null];
      for (let m = 0; m < 60; m++) {
        const res = S.y.map((y, i) => y - F[i]);
        let best = null;
        for (let j = 1; j < n; j++) {
          const L = res.slice(0, j), Rr = res.slice(j), mL = L.reduce((s, v) => s + v, 0) / j, mR = Rr.reduce((s, v) => s + v, 0) / (n - j);
          const sse = L.reduce((s, v) => s + (v - mL) ** 2, 0) + Rr.reduce((s, v) => s + (v - mR) ** 2, 0);
          if (!best || sse < best.sse) best = { j, mL, mR, sse };
        }
        F = F.map((f, i) => f + lr * (i < best.j ? best.mL : best.mR));
        S.F.push(F.slice()); S.mse.push(mse()); S.cut.push((S.x[best.j - 1] + S.x[best.j]) / 2);
      }
    },
    phase: (S, k) => (k === 0 ? 0 : S.mse[k - 1] - S.mse[k] < 0.01 * S.mse[0] ? 2 : 1),
    readouts(S, k) { return [["stumps", k], ["learning rate", S.params.lr.toFixed(2)], ["train MSE", S.mse[k].toFixed(4)], ["latest split", S.cut[k] == null ? "-" : "x < " + S.cut[k].toFixed(3)]]; },
    render(g, S, k) {
      const Y = (v) => 1 + (1 - clamp(v, 0, 1)) * 19, F = S.F[k];
      g.line(2, 0, 2, 21, "|", 2); g.line(2, 21, 62, 21, "-", 2);
      S.x.forEach((x, i) => { g.line(PX(x), Y(S.y[i]), PX(x), Y(F[i]), ":", 2); });
      for (let gx = 3; gx <= 61; gx++) { const i = clamp(Math.floor((gx - 3) / 58 * 40), 0, 39); g.set(gx, Y(F[i]), "-", 3); }
      if (S.cut[k] != null) g.line(PX(S.cut[k]), 1, PX(S.cut[k]), 20, ".", 5);
      S.x.forEach((x, i) => g.set(PX(x), Y(S.y[i]), "o", 1));
    },
  });

  // ===================================================================== SVM
  const CS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10];
  R({
    id: "svm", group: "Machine Learning", title: "Support vector machine: the widest street",
    link: "11_Algorithm_Atlas/01_Machine_Learning/svm/", steps: 60, rate: 6, seed: 4,
    hint: "click to add a point (left half o, right half x)",
    params: [{ id: "c", label: "C (penalty for mistakes)", min: 0, max: 6, value: 4, fmt: (v) => CS[v] }],
    phases: [
      { name: "Training", text: "The SVM looks for the line (<code>#</code>) with the widest empty <b>street</b> (<code>.</code> edges) between the classes. Points on or inside the street are the <b>support vectors</b> (orange): only they decide the line." },
      { name: "Trained", text: "Small <b>C</b>: mistakes are cheap, so the street is wide and many points sit inside it. Large C: mistakes are expensive, so the street narrows and fewer points are allowed inside it (fewer support vectors)." },
    ],
    phase: byRanges([0, 50]),
    init(S, r) {
      S.pts = [];
      for (let i = 0; i < 40; i++) { const c = i % 2; S.pts.push([clamp((c ? 0.68 : 0.32) + r.normal() * 0.12, 0.02, 0.98), clamp((c ? 0.55 : 0.45) + r.normal() * 0.14, 0.02, 0.98), c]); }
    },
    compute(S) {
      // L2-SVM primal (squared hinge, as in scikit-learn's LinearSVC), plain gradient descent
      const C = CS[S.params.c], P = S.pts.map(([x, y, c]) => [(x - 0.5) * 2, (y - 0.5) * 2, c ? 1 : -1]);
      let w0 = 0, w1 = 0, b = 0;
      const L = 1 + 2 * C * P.reduce((s, [x, y]) => s + x * x + y * y + 1, 0), lr = 1 / L;
      const total = 4000, snaps = new Set(Array.from({ length: 50 }, (_, i) => Math.round((total - 1) * (i / 49) ** 2)));
      S.hist = [];
      for (let t = 0; t < total; t++) {
        if (snaps.has(t)) S.hist.push([w0, w1, b]);
        let g0 = w0, g1 = w1, gb = 0;
        P.forEach(([x, y, s]) => { const m = 1 - s * (w0 * x + w1 * y + b); if (m > 0) { g0 -= 2 * C * m * s * x; g1 -= 2 * C * m * s * y; gb -= 2 * C * m * s; } });
        w0 -= lr * g0; w1 -= lr * g1; b -= lr * gb;
      }
      while (S.hist.length < 60) S.hist.push([w0, w1, b]);
      S.P = P;
    },
    pointer(S, gx, gy, t) { if (t !== "down") return false; const x = UX(gx), y = UY(gy); S.pts.push([x, y, x > 0.5 ? 1 : 0]); return "compute"; },
    stats(S, k) {
      const [w0, w1, b] = S.hist[k], nw = Math.hypot(w0, w1);
      let err = 0, sv = 0; S.P.forEach(([x, y, s]) => { const m = s * (w0 * x + w1 * y + b); if (m <= 0) err++; if (m <= 1 + 1e-6) sv++; });
      return { w0, w1, b, width: nw > 1e-9 ? 2 / nw / 2 : Infinity, err, sv };
    },
    readouts(S, k) { const s = this.stats(S, k); return [["C", CS[S.params.c]], ["street width (plot units)", isFinite(s.width) ? s.width.toFixed(3) : "-"], ["support vectors", s.sv], ["training mistakes", s.err]]; },
    render(g, S, k) {
      const s = this.stats(S, k);
      g.line(2, 0, 2, 21, "|", 2); g.line(2, 21, 62, 21, "-", 2);
      // thin contour lines: mark a cell where the decision value crosses a level towards its right or lower neighbour
      const V = (gx, gy) => s.w0 * (UX(gx) - 0.5) * 2 + s.w1 * (UY(gy) - 0.5) * 2 + s.b;
      [[1, ".", 2], [-1, ".", 2], [0, "#", 1]].forEach(([L, ch, ink]) => {
        for (let gy = 1; gy <= 20; gy++) for (let gx = 3; gx <= 61; gx++) {
          const a = V(gx, gy) - L;
          if (a * (V(gx + 1, gy) - L) <= 0 || a * (V(gx, gy + 1) - L) <= 0) g.set(gx, gy, ch, ink);
        }
      });
      S.P.forEach(([x, y, sg], i) => { const m = sg * (s.w0 * x + s.w1 * y + s.b); g.set(PX(S.pts[i][0]), PY(S.pts[i][1]), SYM[S.pts[i][2]], m <= 1 + 1e-6 ? 5 : S.pts[i][2] ? 4 : 3); });
    },
  });

  // ===================================================================== PCA
  R({
    id: "pca", group: "Machine Learning", title: "PCA: find the direction with the most spread",
    link: "11_Algorithm_Atlas/01_Machine_Learning/pca/", steps: 72, rate: 8, seed: 6,
    params: [{ id: "stretch", label: "how stretched the cloud is", min: 1, max: 5, step: 0.5, value: 3 }],
    phases: [
      { name: "Try directions", text: "Spin a line through the centre and drop every point onto it (<code>+</code>). The readout shows how spread out the dropped points are (their <b>variance</b>)." },
      { name: "Best direction", text: "The line with the largest variance is <b>principal component 1</b>. Keeping only each point's position along it compresses 2 numbers to 1 while losing the least spread." },
    ],
    phase: byRanges([0, 60]),
    init(S, r) { S.raw = Array.from({ length: 36 }, () => [r.normal(), r.normal()]); },
    compute(S) {
      const st = S.params.stretch, a = 0.6;
      S.pts = S.raw.map(([u, v]) => { const x = u * 0.17 * Math.sqrt(st), y = v * 0.17 / Math.sqrt(st); return [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)]; });
      const n = S.pts.length, mx = S.pts.reduce((s, p) => s + p[0], 0) / n, my = S.pts.reduce((s, p) => s + p[1], 0) / n;
      S.pts = S.pts.map(([x, y]) => [x - mx, y - my]);
      const sxx = S.pts.reduce((s, p) => s + p[0] * p[0], 0) / n, syy = S.pts.reduce((s, p) => s + p[1] * p[1], 0) / n, sxy = S.pts.reduce((s, p) => s + p[0] * p[1], 0) / n;
      S.total = sxx + syy; S.best = 0.5 * Math.atan2(2 * sxy, sxx - syy);
      S.varAt = (t) => sxx * Math.cos(t) ** 2 + 2 * sxy * Math.sin(t) * Math.cos(t) + syy * Math.sin(t) ** 2;
      S.ang = (k) => (k < 60 ? (k / 60) * Math.PI : ((S.best % Math.PI) + Math.PI) % Math.PI);
    },
    readouts(S, k) { const t = S.ang(k), v = S.varAt(t); return [["angle", Math.round(t * 180 / Math.PI) + "°"], ["variance along line", v.toFixed(4)], ["share of total spread", pct(v / S.total)], ["PC1 angle", Math.round(((S.best % Math.PI) + Math.PI) % Math.PI * 180 / Math.PI) + "°"]]; },
    render(g, S, k) {
      const X = (x) => 32 + x * 30, Y = (y) => 10.5 - y * 15, t = S.ang(k), c = Math.cos(t), s = Math.sin(t);
      g.line(X(-c), Y(-s), X(c), Y(s), "*", k < 60 ? 3 : 5);
      S.pts.forEach(([x, y]) => { const d = x * c + y * s; g.line(X(x), Y(y), X(d * c), Y(d * s), ".", 2); });
      S.pts.forEach(([x, y]) => { const d = x * c + y * s; g.set(X(d * c), Y(d * s), "+", 4); g.set(X(x), Y(y), "o", 1); });
    },
  });
})();
