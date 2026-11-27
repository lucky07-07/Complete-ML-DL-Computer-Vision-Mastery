/* SVG drawing kit for interactive visuals (scenes with svg: true).
 *
 * The player clears the SVG and calls scene.draw(V, S, k, f) for every frame,
 * so drawings are plain functions of the state: no DOM bookkeeping in scenes.
 * Colours are CSS classes (light and dark theme): ink, soft, faint, grid,
 * blue, purple, orange, green, red, paper.
 *
 *   V.line / arrow / circle / rect / box / text / label / path / poly
 *   V.plot({x, y, w, h, xr, yr}) -> P with P.X(v), P.Y(v), P.ux(px), P.uy(py),
 *       P.axes({xl, yl, xt, yt}), P.curve(fn, c, w), P.heat(fn, nx, ny), P.has(px, py)
 *   VIZ.ml: small, exact ML helpers shared by many scenes (seeded data, CART,
 *       least squares, logistic regression, k-means, ...)
 */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
  const fmt = (v, d = 2) => (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(1) : (+v).toFixed(d));

  class Ctx {
    constructor(svg, W, H) { this.svg = svg; this.W = W; this.H = H; this.layer = svg; }
    clear() { this.svg.replaceChildren(); this.layer = this.svg; }
    el(tag, a = {}) {
      const e = document.createElementNS(NS, tag);
      for (const k in a) { const v = a[k]; if (v == null || v === false) continue; if (k === "text") e.textContent = v; else e.setAttribute(k, v); }
      this.layer.appendChild(e); return e;
    }
    group(a, fn) { const g = this.el("g", a), prev = this.layer; this.layer = g; fn(); this.layer = prev; return g; }
    line(x1, y1, x2, y2, c = "ink", w = 1.5, a = {}) { return this.el("line", { x1, y1, x2, y2, class: "s-" + c, "stroke-width": w, "stroke-linecap": "round", ...a }); }
    arrow(x1, y1, x2, y2, c = "ink", w = 1.5, a = {}) {
      const L = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / L, uy = (y2 - y1) / L, s = 5 + w * 1.5;
      const bx = x2 - ux * s, by = y2 - uy * s;
      this.line(x1, y1, bx, by, c, w, a);
      return this.poly([[x2, y2], [bx - uy * s * 0.55, by + ux * s * 0.55], [bx + uy * s * 0.55, by - ux * s * 0.55]], c, { opacity: a.opacity });
    }
    circle(cx, cy, r, c = "ink", a = {}) { return this.el("circle", { cx, cy, r, class: (a.ring ? "s-" : "f-") + c, "stroke-width": a.ring ? (a.w || 1.5) : null, ...a, ring: null, w: null }); }
    dot(cx, cy, r, c = "ink", a = {}) { return this.el("circle", { cx, cy, r, class: "f-" + c + " halo", ...a }); }
    rect(x, y, w, h, c = "ink", a = {}) { return this.el("rect", { x, y, width: Math.max(0, w), height: Math.max(0, h), rx: a.rx ?? 3, class: (a.outline ? "s-" : "f-") + c, ...a, outline: null }); }
    box(x, y, w, h, c = "ink", a = {}) { return this.el("rect", { x, y, width: w, height: h, rx: a.rx ?? 8, class: "box s-" + c, "stroke-width": a.w || 1.5, ...a, w: null }); }
    text(x, y, s, c = "ink", a = {}) {
      return this.el("text", { x, y, class: "t-" + c + (a.mono ? " mono" : "") + (a.bold ? " bold" : ""), "font-size": a.size || 12, "text-anchor": a.anchor || "start",
        "dominant-baseline": a.base || "middle", text: s, opacity: a.opacity, transform: a.rotate ? `rotate(${a.rotate} ${x} ${y})` : null });
    }
    label(x, y, s, c = "ink", a = {}) { // text on a soft pill
      const size = a.size || 11, w = String(s).length * size * 0.58 + 10, anchor = a.anchor || "middle";
      const x0 = anchor === "middle" ? x - w / 2 : anchor === "end" ? x - w : x;
      this.el("rect", { x: x0, y: y - size * 0.8, width: w, height: size * 1.6, rx: size * 0.8, class: "pill s-" + c });
      return this.text(x0 + w / 2, y + 0.5, s, c, { size, anchor: "middle", bold: a.bold, mono: a.mono });
    }
    path(d, c = "ink", w = 1.5, a = {}) { return this.el("path", { d, class: (a.fill ? "f-" : "s-") + c, "stroke-width": a.fill ? null : w, "stroke-linejoin": "round", "stroke-linecap": "round", ...a, fill: null }); }
    poly(pts, c = "ink", a = {}) { return this.el("polygon", { points: pts.map((p) => p.join(",")).join(" "), class: "f-" + c, ...a }); }
    polyline(pts, c = "ink", w = 2, a = {}) { return this.el("polyline", { points: pts.filter((p) => isFinite(p[0]) && isFinite(p[1])).map((p) => p.join(",")).join(" "), class: "s-" + c, "stroke-width": w, "stroke-linejoin": "round", "stroke-linecap": "round", ...a }); }
    bar(x, y0, w, v, maxV, h, c = "blue", a = {}) { const hh = h * clamp(v / (maxV || 1), 0, 1); return this.rect(x, y0 - hh, w, hh, c, { rx: 2, ...a }); }
    meter(x, y, w, v, c = "blue", label) { // 0..1 horizontal meter
      this.rect(x, y, w, 8, "grid", { rx: 4 }); this.rect(x, y, w * clamp(v, 0, 1), 8, c, { rx: 4 });
      if (label != null) this.text(x + w + 6, y + 4, label, "ink", { size: 11, mono: true });
    }
    plot(o) { return new Plot(this, o); }
  }

  class Plot {
    constructor(V, { x, y, w, h, xr = [0, 1], yr = [0, 1] }) { Object.assign(this, { V, x, y, w, h, xr, yr }); }
    X(v) { return this.x + (v - this.xr[0]) / (this.xr[1] - this.xr[0]) * this.w; }
    Y(v) { return this.y + this.h - (v - this.yr[0]) / (this.yr[1] - this.yr[0]) * this.h; }
    ux(px) { return this.xr[0] + (px - this.x) / this.w * (this.xr[1] - this.xr[0]); }
    uy(py) { return this.yr[0] + (this.y + this.h - py) / this.h * (this.yr[1] - this.yr[0]); }
    has(px, py) { return px >= this.x && px <= this.x + this.w && py >= this.y && py <= this.y + this.h; }
    cy(v) { return clamp(this.Y(v), this.y, this.y + this.h); }
    axes({ xl, yl, xt, yt, frame = true, grid = true } = {}) {
      const V = this.V;
      if (frame) V.rect(this.x, this.y, this.w, this.h, "soft", { rx: 6 });
      if (grid) { for (let i = 1; i < 5; i++) { V.line(this.x + this.w * i / 5, this.y, this.x + this.w * i / 5, this.y + this.h, "grid", 1); V.line(this.x, this.y + this.h * i / 5, this.x + this.w, this.y + this.h * i / 5, "grid", 1); } }
      (xt || []).forEach((t) => V.text(this.X(t), this.y + this.h + 11, String(t), "faint", { size: 10, anchor: "middle", mono: true }));
      (yt || []).forEach((t) => V.text(this.x - 5, this.Y(t), String(t), "faint", { size: 10, anchor: "end", mono: true }));
      if (xl) V.text(this.x + this.w / 2, this.y + this.h + (xt ? 25 : 12), xl, "faint", { size: 11, anchor: "middle" });
      if (yl) V.text(this.x - (yt ? 26 : 10), this.y + this.h / 2, yl, "faint", { size: 11, anchor: "middle", rotate: -90 });
      return this;
    }
    curve(fn, c = "blue", w = 2.5, n = 120, a = {}) {
      const pts = []; for (let i = 0; i <= n; i++) { const v = lerp(this.xr[0], this.xr[1], i / n), y = fn(v); if (isFinite(y)) pts.push([this.X(v), this.cy(y)]); }
      return this.V.polyline(pts, c, w, a);
    }
    heat(fn, nx = 40, ny = 24, op = 0.22) { // fn(x, y) -> colour name or [colour, opacity]
      const cw = this.w / nx, ch = this.h / ny;
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
        let r = fn(this.ux(this.x + (i + 0.5) * cw), this.uy(this.y + (j + 0.5) * ch)); if (!r) continue;
        if (typeof r === "string") r = [r, op];
        this.V.el("rect", { x: this.x + i * cw, y: this.y + j * ch, width: cw + 0.6, height: ch + 0.6, class: "f-" + r[0], opacity: r[1] });
      }
    }
    clip(px, py) { return [clamp(px, this.x, this.x + this.w), clamp(py, this.y, this.y + this.h)]; }
  }

  // ---------------------------------------------------------------- ML helpers
  const ml = {
    clamp, lerp, ease, fmt,
    sigmoid: (z) => 1 / (1 + Math.exp(-z)),
    mean: (a) => a.reduce((s, v) => s + v, 0) / (a.length || 1),
    std(a) { const m = ml.mean(a); return Math.sqrt(ml.mean(a.map((v) => (v - m) ** 2))); },
    d2: (a, b) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0),
    argmax: (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0),
    shuffle(r, a) { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; },
    // Gaussian blobs in [0,1]^2: centers [[x,y],...], returns [[x,y,label],...]
    blobs(r, n, centers, sd = 0.08) {
      const out = []; for (let i = 0; i < n; i++) { const c = i % centers.length; out.push([clamp(centers[c][0] + r.normal() * sd, 0.02, 0.98), clamp(centers[c][1] + r.normal() * sd, 0.02, 0.98), c]); } return out;
    },
    // solve A x = b (small, Gaussian elimination with partial pivoting)
    solve(A, b) {
      const n = b.length, M = A.map((row, i) => row.concat([b[i]]));
      for (let c = 0; c < n; c++) {
        let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
        [M[c], M[p]] = [M[p], M[c]]; if (Math.abs(M[c][c]) < 1e-12) M[c][c] = 1e-12;
        for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
      }
      return M.map((row, i) => row[n] / row[i]);
    },
    // least squares with optional ridge penalty lam (bias in column 0 not penalised)
    lstsq(X, y, lam = 0) {
      const d = X[0].length, A = Array.from({ length: d }, () => new Array(d).fill(0)), b = new Array(d).fill(0);
      X.forEach((row, n) => { for (let i = 0; i < d; i++) { b[i] += row[i] * y[n]; for (let j = 0; j < d; j++) A[i][j] += row[i] * row[j]; } });
      for (let i = 1; i < d; i++) A[i][i] += lam;
      return ml.solve(A, b);
    },
    dot: (w, x) => w.reduce((s, v, i) => s + v * x[i], 0),
    // logistic regression by gradient descent; X rows already include a leading 1. Returns weight history.
    logreg(X, y, { lr = 0.5, steps = 200, l2 = 0, w0, weights } = {}) {
      let w = w0 ? w0.slice() : new Array(X[0].length).fill(0); const hist = [w.slice()], n = X.length;
      for (let t = 0; t < steps; t++) {
        const g = new Array(w.length).fill(0);
        X.forEach((x, i) => { const e = (ml.sigmoid(ml.dot(w, x)) - y[i]) * (weights ? weights[i] : 1); for (let j = 0; j < w.length; j++) g[j] += e * x[j] / n; });
        w = w.map((v, j) => v - lr * (g[j] + (j ? l2 * v : 0))); hist.push(w.slice());
      }
      return hist;
    },
    // CART classification tree on rows [x0, x1, ..., label], best-first so splits come in order of size*gain.
    gini(rows, K = 2) { if (!rows.length) return 0; const c = new Array(K).fill(0); rows.forEach((q) => c[q[q.length - 1]]++); return 1 - c.reduce((s, v) => s + (v / rows.length) ** 2, 0); },
    counts(rows, K = 2) { const c = new Array(K).fill(0); rows.forEach((q) => c[q[q.length - 1]]++); return c; },
    bestSplit(rows, feats, K = 2, randomThr) {
      let best = null; const n = rows.length, g0 = ml.gini(rows, K);
      feats.forEach((f) => {
        const s = rows.slice().sort((a, b) => a[f] - b[f]);
        const cands = [];
        if (randomThr) { const lo = s[0][f], hi = s[n - 1][f]; if (hi > lo) cands.push(lo + randomThr() * (hi - lo)); }
        else for (let i = 1; i < n; i++) if (s[i][f] !== s[i - 1][f]) cands.push((s[i][f] + s[i - 1][f]) / 2);
        cands.forEach((t) => {
          const L = rows.filter((q) => q[f] < t), Rr = rows.filter((q) => q[f] >= t); if (!L.length || !Rr.length) return;
          const gain = g0 - (L.length * ml.gini(L, K) + Rr.length * ml.gini(Rr, K)) / n;
          if (!best || gain > best.gain + 1e-12) best = { f, t, gain };
        });
      });
      return best;
    },
    tree(rows, { maxDepth = 4, K = 2, minLeaf = 1, featPick, randomThr, box = [0, 1, 0, 1] } = {}) {
      const mk = (rows, depth, box) => { const c = ml.counts(rows, K); return { rows, depth, box, counts: c, pred: ml.argmax(c), gini: ml.gini(rows, K), order: Infinity }; };
      const root = mk(rows, 0, box); let order = 0; const nodes = [root];
      const cand = (nd) => { if (nd.depth >= maxDepth || nd.rows.length < 2 * minLeaf || nd.gini === 0) return null; const sp = ml.bestSplit(nd.rows, featPick ? featPick() : [0, 1], K, randomThr); return sp && sp.gain > 1e-9 ? sp : null; };
      const open = [[root, cand(root)]];
      for (;;) {
        let bi = -1; open.forEach(([nd, sp], i) => { if (sp && (bi < 0 || sp.gain * nd.rows.length > open[bi][1].gain * open[bi][0].rows.length)) bi = i; });
        if (bi < 0) break;
        const [nd, sp] = open.splice(bi, 1)[0]; nd.f = sp.f; nd.t = sp.t; nd.order = order++;
        const [x0, x1, y0, y1] = nd.box;
        nd.L = mk(nd.rows.filter((q) => q[sp.f] < sp.t), nd.depth + 1, sp.f === 0 ? [x0, sp.t, y0, y1] : [x0, x1, y0, sp.t]);
        nd.R = mk(nd.rows.filter((q) => q[sp.f] >= sp.t), nd.depth + 1, sp.f === 0 ? [sp.t, x1, y0, y1] : [x0, x1, sp.t, y1]);
        nodes.push(nd.L, nd.R); open.push([nd.L, cand(nd.L)], [nd.R, cand(nd.R)]);
      }
      return { root, nodes, splits: order };
    },
    leaf(tree, p, upto = Infinity) { let nd = tree.root; const path = [nd]; while (nd.order < upto && nd.L) { nd = p[nd.f] < nd.t ? nd.L : nd.R; path.push(nd); } return path; },
    // regression tree (variance reduction) on rows [x..., y]; used by boosting and PDP scenes
    rtree(rows, { maxDepth = 2, feats } = {}) {
      const d = rows[0].length - 1, F = feats || [...Array(d).keys()];
      const sse = (rs) => { const m = ml.mean(rs.map((q) => q[d])); return rs.reduce((s, q) => s + (q[d] - m) ** 2, 0); };
      const grow = (rs, depth) => {
        const v = ml.mean(rs.map((q) => q[d]));
        if (depth >= maxDepth || rs.length < 4) return { v };
        let best = null; const s0 = sse(rs);
        F.forEach((f) => {
          const s = rs.slice().sort((a, b) => a[f] - b[f]);
          for (let i = 2; i < s.length - 1; i++) { if (s[i][f] === s[i - 1][f]) continue; const g = s0 - sse(s.slice(0, i)) - sse(s.slice(i)); if (!best || g > best.g) best = { f, t: (s[i][f] + s[i - 1][f]) / 2, g }; }
        });
        if (!best || best.g < 1e-12) return { v };
        return { f: best.f, t: best.t, L: grow(rs.filter((q) => q[best.f] < best.t), depth + 1), R: grow(rs.filter((q) => q[best.f] >= best.t), depth + 1) };
      };
      return grow(rows, 0);
    },
    rpredict(t, x) { while (t.L) t = x[t.f] < t.t ? t.L : t.R; return t.v; },
    kmeans(pts, cents, iters = 20) {
      const hist = []; let C = cents.map((c) => c.slice());
      for (let it = 0; it < iters; it++) {
        const lab = pts.map((p) => { let b = 0; C.forEach((c, i) => { if (ml.d2(p, c) < ml.d2(p, C[b])) b = i; }); return b; });
        hist.push({ C: C.map((c) => c.slice()), lab });
        C = C.map((c, i) => { const m = pts.filter((_, j) => lab[j] === i); return m.length ? [ml.mean(m.map((p) => p[0])), ml.mean(m.map((p) => p[1]))] : c; });
      }
      return hist;
    },
    // ROC / threshold metrics from scores (higher = positive) and labels 0/1
    confusion(scores, y, thr) { let tp = 0, fp = 0, tn = 0, fn = 0; scores.forEach((s, i) => { if (s >= thr) { if (y[i]) tp++; else fp++; } else if (y[i]) fn++; else tn++; }); return { tp, fp, tn, fn }; },
    prf({ tp, fp, fn }) { const p = tp + fp ? tp / (tp + fp) : 0, r = tp + fn ? tp / (tp + fn) : 0; return { p, r, f1: p + r ? 2 * p * r / (p + r) : 0 }; },
    auc(pts) { let a = 0; for (let i = 1; i < pts.length; i++) a += (pts[i][0] - pts[i - 1][0]) * (pts[i][1] + pts[i - 1][1]) / 2; return Math.abs(a); },
  };

  window.VIZ = { Ctx, Plot, ml, clamp, lerp, ease, fmt };
})();
