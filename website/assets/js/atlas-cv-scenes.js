/* Algorithm Atlas, computer vision visuals: hands-on. Each scene runs the REAL
 * computation and re-runs it when a slider moves. Ink: 1 ink, 2 faint, 3 blue,
 * 4 purple, 5 orange.
 */
(function () {
  "use strict";
  const A = window.ASCII, R = A.register;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const CV = "11_Algorithm_Atlas/03_Computer_Vision/";
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
  function sobel(I, x, y) {
    const p = (dy, dx) => I[y + dy][x + dx];
    return [-p(-1, -1) - 2 * p(0, -1) - p(1, -1) + p(-1, 1) + 2 * p(0, 1) + p(1, 1),
      -p(-1, -1) - 2 * p(-1, 0) - p(-1, 1) + p(1, -1) + 2 * p(1, 0) + p(1, 1)];
  }

  // ============================================================ Otsu threshold
  const NB = 60;
  R({
    id: "otsu", group: "Computer Vision", title: "Thresholding: Otsu picks the cut-off",
    link: CV + "thresholding/", steps: NB - 1, rate: 6, seed: 3,
    params: [{ id: "noise", label: "image noise", min: 0.02, max: 0.16, step: 0.02, value: 0.06, fmt: (v) => (+v).toFixed(2), reinit: true }],
    phases: [
      { name: "Below Otsu's pick", text: "Every pixel brighter than the threshold <code>:</code> becomes white (object), the rest black. The purple curve is lower here than at Otsu's peak: the split is less clean, and far enough left, background pixels slip into the object." },
      { name: "Otsu's pick", text: "Otsu tries every threshold and keeps the one where the two groups are most different: the highest <b>between-class variance</b> (purple curve, peak <code>^</code>). No hand-tuning needed. With more noise the two hills overlap and every cut makes mistakes; Otsu's pick is the best split by variance, not always the fewest wrong pixels (compare a few steps to the right at noise 0.16)." },
      { name: "Above Otsu's pick", text: "Right of Otsu's peak: far enough right, dim parts of the object are lost to the background. With very little noise the curve has a flat top, so cuts near the peak work just as well." },
    ],
    init(S, r) {
      S.W = 26; S.H = 10; S.img = [];
      for (let y = 0; y < S.H; y++) { const row = []; for (let x = 0; x < S.W; x++) { const obj = ((x - 13) / 7) ** 2 + ((y - 4.5) / 3.6) ** 2 < 1; row.push(clamp((obj ? 0.66 : 0.32) + r.normal() * S.params.noise, 0, 0.999)); } S.img.push(row); }
      const px = S.img.flat(); S.hist = new Array(NB).fill(0); px.forEach((v) => S.hist[Math.floor(v * NB)]++);
      const N = px.length; S.var = [0];
      for (let t = 1; t < NB; t++) {
        let w0 = 0, s0 = 0, s1 = 0; for (let b = 0; b < NB; b++) { if (b < t) { w0 += S.hist[b]; s0 += S.hist[b] * (b + 0.5); } else s1 += S.hist[b] * (b + 0.5); }
        const w1 = N - w0; S.var.push(w0 && w1 ? (w0 / N) * (w1 / N) * (s0 / w0 - s1 / w1) ** 2 : 0);
      }
      S.best = S.var.indexOf(Math.max(...S.var));
      S.truth = S.img.map((row, y) => row.map((_, x) => ((x - 13) / 7) ** 2 + ((y - 4.5) / 3.6) ** 2 < 1));
    },
    tOf: (k) => k + 1,
    phase(S, k) { const t = this.tOf(k); return Math.abs(t - S.best) <= 1 ? 1 : t < S.best ? 0 : 2; },
    readouts(S, k) {
      const t = this.tOf(k); let wrong = 0;
      S.img.forEach((row, y) => row.forEach((v, x) => { if ((v * NB >= t) !== S.truth[y][x]) wrong++; }));
      return [["threshold", (t / NB).toFixed(2)], ["Otsu's pick", (S.best / NB).toFixed(2)], ["between-class variance", S.var[t].toFixed(1)], ["wrong pixels", `${wrong} / ${S.W * S.H}`]];
    },
    render(g, S, k) {
      const t = this.tOf(k), X1 = 2, X2 = 36;
      g.text(X1, 0, "image", 2); g.text(X2, 0, "pixel > threshold", 2);
      S.img.forEach((row, y) => row.forEach((v, x) => { g.shade(X1 + x, 1 + y, v, 1); g.set(X2 + x, 1 + y, v * NB >= t ? "#" : ".", v * NB >= t ? 3 : 2); }));
      const mh = Math.max(...S.hist), mv = Math.max(...S.var), base = 19;
      for (let b = 0; b < NB; b++) {
        const h = Math.round(S.hist[b] / mh * 6);
        for (let i = 0; i < h; i++) g.set(2 + b, base - i, "|", b >= t ? 3 : 1);
        if (b > 0) g.set(2 + b, base - Math.round(S.var[b] / mv * 7), ".", 4);
      }
      g.line(2, base + 1, 2 + NB - 1, base + 1, "-", 2);
      g.line(2 + t, 12, 2 + t, base, ":", 5);
      g.set(2 + S.best, base + 2, "^", 4); g.text(2, 21, "dark", 2); g.text(NB - 4, 21, "bright", 2);
      g.text(2 + clamp(S.best - 5, 6, 44), 21, "Otsu", 4);
    },
  });

  // ================================================== Histogram equalization
  const NL = 30;
  R({
    id: "hist-eq", group: "Computer Vision", title: "Histogram equalization: spread the greys",
    link: CV + "histogram_equalization/", steps: 60, rate: 6, seed: 8,
    params: [{ id: "spread", label: "input contrast", min: 0.1, max: 0.6, step: 0.05, value: 0.2, fmt: (v) => (+v).toFixed(2), reinit: true }],
    phases: [
      { name: "Squeezed greys", text: "The photo only uses a narrow band of brightness, so its histogram (bottom left) is squeezed and the picture looks flat and grey." },
      { name: "Map with the CDF", text: "Each grey level is sent to its <b>cumulative share</b> (purple curve): the darkest pixel goes to 0, the brightest to 1, and crowded levels get pulled apart. The order of brightness never changes." },
      { name: "Equalized", text: "The new histogram (bottom right) covers the full range, so details pop out. It is a fixed formula, not learned. On real photos it can also boost noise; CLAHE does the same per small tile with a limit." },
    ],
    phase: (S, k) => (k < 15 ? 0 : k < 35 ? 1 : 2),
    init(S, r) {
      S.W = 26; S.H = 10; const lo = 0.5 - S.params.spread / 2; S.img = [];
      for (let y = 0; y < S.H; y++) { const row = []; for (let x = 0; x < S.W; x++) { const base = 0.25 + 0.35 * (x / S.W) + (((x - 17) / 5) ** 2 + ((y - 4) / 3) ** 2 < 1 ? 0.3 : 0) + r.normal() * 0.04; row.push(clamp(lo + clamp(base, 0, 0.999) * S.params.spread, 0, 0.999)); } S.img.push(row); }
      const lv = (v) => Math.floor(v * NL), px = S.img.flat();
      S.h0 = new Array(NL).fill(0); px.forEach((v) => S.h0[lv(v)]++);
      S.cdf = []; let c = 0; S.h0.forEach((n) => { c += n; S.cdf.push(c); });
      const cmin = S.cdf.find((v) => v > 0), N = px.length;
      S.map = S.cdf.map((v) => Math.max(0, (v - cmin) / (N - cmin)));
      S.out = S.img.map((row) => row.map((v) => S.map[lv(v)] * 0.999));
      S.h1 = new Array(NL).fill(0); S.out.flat().forEach((v) => S.h1[lv(v)]++);
      S.px = px;
    },
    readouts(S, k) {
      const o = S.out.flat(), rng = (a) => `${Math.min(...a).toFixed(2)} to ${Math.max(...a).toFixed(2)}`;
      return [["input range", rng(S.px)], ["output range", k < 35 ? "-" : rng(o)], ["contrast (std) before", std(S.px).toFixed(3)], ["contrast (std) after", k < 35 ? "-" : std(o).toFixed(3)]];
    },
    render(g, S, k) {
      const X1 = 2, X2 = 36, base = 19;
      g.text(X1, 0, "input", 2); g.text(X2, 0, "equalized", 2);
      S.img.forEach((row, y) => row.forEach((v, x) => { g.shade(X1 + x, 1 + y, v, 1); if (k >= 35) g.shade(X2 + x, 1 + y, S.out[y][x], 3); }));
      const bars = (h, x0, ink) => { const m = Math.max(...h); h.forEach((n, b) => { for (let i = 0; i < Math.round(n / m * 6); i++) g.set(x0 + b, base - i, "|", ink); }); g.line(x0, base + 1, x0 + NL - 1, base + 1, "-", 2); };
      bars(S.h0, X1, 1);
      if (k >= 15) { const upto = k >= 35 ? NL : Math.round((k - 14) / 20 * NL); for (let b = 0; b < upto; b++) g.set(X1 + b, base - Math.round(S.map[b] * 7), "*", 4); }
      if (k >= 35) bars(S.h1, X2, 3);
      g.text(X1, 21, "0      brightness      1", 2); if (k >= 35) g.text(X2, 21, "0      brightness      1", 2);
    },
  });

  // ============================================================ Harris corners
  R({
    id: "harris", group: "Computer Vision", title: "Harris corners: where the brightness changes both ways",
    link: CV + "harris_corners/", steps: 98, rate: 8,
    params: [{ id: "thr", label: "corner threshold (share of max R)", min: 0.01, max: 0.5, step: 0.01, value: 0.1, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Flat", text: "Inside the small window <code>@</code> the brightness barely changes in any direction: both eigenvalues of the gradient matrix are small. Nothing to track here." },
      { name: "Edge", text: "The brightness changes strongly in <b>one</b> direction only (one big eigenvalue). Slide along the edge and the window looks the same, so an edge point is hard to pin down." },
      { name: "Corner", text: "The brightness changes in <b>two</b> directions (both eigenvalues big), so <code>R = det &minus; 0.05&middot;trace&sup2;</code> is large. Corners can be found again in another photo, which is why they are used for matching and tracking. A pixelated circle is made of tiny steps, so it gives weaker corner responses too; raise the threshold to 0.5 and mostly the square's 4 corners remain." },
    ],
    init(S) {
      S.W = 28; S.H = 14;
      S.img = Array.from({ length: S.H }, (_, y) => Array.from({ length: S.W }, (_, x) => ((x >= 3 && x <= 12 && y >= 3 && y <= 10) || ((x - 20.5) / 1.6) ** 2 + (y - 6.5) ** 2 < 12 ? 1 : 0)));
      const gx = [], gy = [];
      for (let y = 0; y < S.H; y++) { gx.push([]); gy.push([]); for (let x = 0; x < S.W; x++) { const [a, b] = x && y && x < S.W - 1 && y < S.H - 1 ? sobel(S.img, x, y) : [0, 0]; gx[y].push(a); gy[y].push(b); } }
      S.at = []; let Lmax = 0, Rmax = 0;
      for (let y = 0; y < S.H; y++) { const row = []; for (let x = 0; x < S.W; x++) {
        let a = 0, b = 0, c = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const yy = y + dy, xx = x + dx; if (yy < 0 || xx < 0 || yy >= S.H || xx >= S.W) continue; a += gx[yy][xx] ** 2; b += gx[yy][xx] * gy[yy][xx]; c += gy[yy][xx] ** 2; }
        const tr = a + c, det = a * c - b * b, d = Math.sqrt(Math.max(0, tr * tr / 4 - det)), l1 = tr / 2 + d, l2 = tr / 2 - d, Rv = det - 0.05 * tr * tr;
        Lmax = Math.max(Lmax, l1); Rmax = Math.max(Rmax, Rv); row.push({ l1, l2, R: Rv });
      } S.at.push(row); }
      S.Lmax = Lmax; S.Rmax = Rmax;
    },
    probe: (k) => [1 + (k % 14) * 2, 1 + Math.floor(k / 14) * 2],
    kind(S, x, y) { const p = S.at[y][x]; return p.R > S.params.thr * S.Rmax ? 2 : p.l1 >= 0.1 * S.Lmax ? 1 : 0; },
    phase(S, k) { const [x, y] = this.probe(k); return this.kind(S, x, y); },
    readouts(S, k) {
      const [x, y] = this.probe(k), p = S.at[y][x]; let n = 0;
      for (let yy = 0; yy < S.H; yy++) for (let xx = 0; xx < S.W; xx++) if (this.kind(S, xx, yy) === 2) n++;
      return [["window at x, y", `${x}, ${y}`], ["eigenvalues", `${p.l1.toFixed(0)}, ${p.l2.toFixed(0)}`], ["R", p.R.toFixed(0)], ["corner pixels found", n]];
    },
    render(g, S, k) {
      const X1 = 2, X2 = 34, Y0 = 2, [px, py] = this.probe(k);
      g.text(X1, 0, "image", 2); g.text(X2, 0, "# corner   : edge", 2);
      for (let y = 0; y < S.H; y++) for (let x = 0; x < S.W; x++) {
        g.shade(X1 + x, Y0 + y, S.img[y][x] ? 0.55 : 0.08, 2);
        const t = this.kind(S, x, y); if (t === 2) g.set(X2 + x, Y0 + y, "#", 3); else if (t === 1) g.set(X2 + x, Y0 + y, ":", 4); else g.set(X2 + x, Y0 + y, ".", 2);
      }
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) g.set(X1 + px + dx, Y0 + py + dy, dx || dy ? "+" : "@", 5);
      g.set(X2 + px, Y0 + py, "@", 5);
      g.text(X1, 18, "@ = sliding window     right: decision at every pixel", 2);
    },
  });

  // ========================================================= Hough transform
  R({
    id: "hough", group: "Computer Vision", title: "Hough transform: points vote for lines",
    link: CV + "hough_transform/", steps: 38, rate: 4, seed: 11,
    params: [{ id: "minv", label: "votes needed", min: 3, max: 12, value: 6 }],
    phases: [
      { name: "Each point votes", text: "A line can be written as <code>&rho; = x&middot;cos&theta; + y&middot;sin&theta;</code>. Each edge point (left) adds one vote to every (&theta;, &rho;) cell of a line that passes through it: a wave in the vote grid (right)." },
      { name: "Peaks become lines", text: "Points on the same line all vote for the same cell, so it becomes a peak. Every local peak with at least the needed votes is drawn as a line (blue). Set the votes needed too low (3 or 4) and noise points add fake lines; too high (10 or more) and real lines are missed. The grid on the right is a pooled view of a finer vote grid." },
    ],
    init(S, r) {
      S.W = 28; S.H = 18; S.pts = [];
      for (let x = 1; x < 27; x += 2) S.pts.push([x, Math.round(2 + 0.45 * x)]);
      for (let y = 1; y < 18; y += 2) S.pts.push([Math.round(22 - 0.35 * y), y]);
      for (let i = 0; i < 6; i++) S.pts.push([r.int(28), r.int(18)]);
      for (let i = S.pts.length - 1; i > 0; i--) { const j = r.int(i + 1); [S.pts[i], S.pts[j]] = [S.pts[j], S.pts[i]]; }
      // fine vote grid (2 degrees x ~0.9 px) for the maths; shown pooled to 30 x 18 cells
      S.NT = 90; S.NR = 72; S.DT = 3; S.DR = 4; S.rmax = Math.hypot(S.W, S.H);
      S.votes = (n) => {
        const acc = Array.from({ length: S.NR }, () => new Array(S.NT).fill(0));
        S.pts.slice(0, n).forEach(([x, y]) => { for (let t = 0; t < S.NT; t++) { const th = t / S.NT * Math.PI, rho = x * Math.cos(th) + y * Math.sin(th), b = Math.floor((rho + S.rmax) / (2 * S.rmax) * S.NR); acc[b][t]++; } });
        return acc;
      };
      S.pool = (acc) => Array.from({ length: S.NR / S.DR }, (_, b) => Array.from({ length: S.NT / S.DT }, (_, t) => { let m = 0; for (let i = 0; i < S.DR; i++) for (let j = 0; j < S.DT; j++) m = Math.max(m, acc[b * S.DR + i][t * S.DT + j]); return m; }));
      S.full = S.votes(S.pts.length);
    },
    peaks(S) {
      const acc = S.full, out = [];
      for (let b = 0; b < S.NR; b++) for (let t = 0; t < S.NT; t++) {
        const v = acc[b][t]; if (v < S.params.minv) continue;
        let top = true;
        for (let db = -3; db <= 3 && top; db++) for (let dt = -6; dt <= 6; dt++) {
          if (!db && !dt) continue; const bb = b + db; let tt = t + dt, b2 = bb;
          if (tt < 0 || tt >= S.NT) { tt = (tt + S.NT) % S.NT; b2 = S.NR - 1 - bb; } // theta wraps with rho flipped
          if (b2 < 0 || b2 >= S.NR) continue;
          const w = acc[b2][tt]; if (w > v || (w === v && (db * S.NT + dt) < 0)) { top = false; break; }
        }
        if (top) out.push([b, t, v]);
      }
      return out;
    },
    phase(S, k) { return k < S.pts.length ? 0 : 1; },
    readouts(S, k) {
      const n = Math.min(k + 1, S.pts.length), acc = S.votes(n);
      return [["points voted", `${n} / ${S.pts.length}`], ["most votes in a cell", Math.max(...acc.flat())], ["votes needed", S.params.minv], ["lines found", k < S.pts.length ? "-" : this.peaks(S).length]];
    },
    render(g, S, k) {
      const X1 = 1, X2 = 33, Y0 = 2, n = Math.min(k + 1, S.pts.length), P = S.pool(S.votes(n)), mx = Math.max(...S.full.flat());
      g.text(X1, 0, "edge points", 2); g.text(X2, 0, "votes: theta ->, rho down", 2);
      const found = k >= S.pts.length ? this.peaks(S) : [];
      found.forEach(([b, t]) => {
        const th = (t + 0.5) / S.NT * Math.PI, rho = (b + 0.5) / S.NR * 2 * S.rmax - S.rmax, c = Math.cos(th), s = Math.sin(th);
        if (Math.abs(s) > 0.5) for (let x = 0; x < S.W; x++) { const y = Math.round((rho - x * c) / s); if (y >= 0 && y < S.H) g.set(X1 + x, Y0 + y, "-", 3); }
        else for (let y = 0; y < S.H; y++) { const x = Math.round((rho - y * s) / c); if (x >= 0 && x < S.W) g.set(X1 + x, Y0 + y, "|", 3); }
      });
      g.box(X1 - 1, Y0 - 1, S.W + 2, S.H + 2, 2);
      S.pts.slice(0, n).forEach(([x, y], i) => { const cur = i === n - 1 && k < S.pts.length; g.set(X1 + x, Y0 + y, cur ? "@" : "o", cur ? 5 : 1); });
      P.forEach((row, b) => row.forEach((v, t) => g.shade(X2 + t, Y0 + b, v / mx, v >= S.params.minv ? 4 : 1)));
      found.forEach(([b, t]) => g.set(X2 + Math.floor(t / S.DT), Y0 + Math.floor(b / S.DR), "O", 3));
    },
  });

  // ================================================ Non-maximum suppression
  const IOU = (a, b) => { const ix = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1])); const I = ix * iy; return I / (a[2] * a[3] + b[2] * b[3] - I); };
  const CANDS = [ // x, y, w, h, score: 3 objects, two of them standing close together
    [3, 4, 16, 9, 0.95], [4, 5, 15, 9, 0.81], [2, 3, 17, 11, 0.62], [5, 4, 13, 8, 0.55],
    [27, 6, 13, 11, 0.91], [28, 7, 12, 10, 0.74], [26, 5, 14, 12, 0.58],
    [35, 8, 13, 10, 0.88], [36, 7, 12, 11, 0.69], [34, 9, 15, 9, 0.47],
  ];
  R({
    id: "nms", group: "Computer Vision", title: "Non-maximum suppression: one box per object",
    link: CV + "nms/", steps: 14, rate: 1.5,
    params: [{ id: "thr", label: "IoU threshold", min: 0.1, max: 0.9, step: 0.05, value: 0.5, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Keep", text: "Boxes are visited from highest score to lowest. This one overlaps every box kept so far by less than the IoU threshold, so it is <b>kept</b> (blue)." },
      { name: "Suppress", text: "This box overlaps a box that was already kept (with a higher score) by at least the threshold, so it is treated as a duplicate and <b>removed</b> (it disappears)." },
      { name: "Done", text: "One box per object is left. Two people stand close together on the right: a low threshold removes one of them by mistake; a high one keeps duplicate boxes. Try 0.1 and 0.8." },
    ],
    init() { },
    compute(S) {
      S.order = CANDS.map((c, i) => i).sort((a, b) => CANDS[b][4] - CANDS[a][4]); S.keep = []; S.dec = []; S.over = [];
      S.order.forEach((i) => { const m = Math.max(0, ...S.keep.map((j) => IOU(CANDS[i], CANDS[j]))); S.over.push(m); const keep = m < S.params.thr; S.dec.push(keep); if (keep) S.keep.push(i); });
    },
    phase(S, k) { return k >= CANDS.length ? 2 : S.dec[k] ? 0 : 1; },
    readouts(S, k) {
      const done = Math.min(k + 1, CANDS.length), kept = S.dec.slice(0, done).filter(Boolean).length;
      return [["box score", k < CANDS.length ? CANDS[S.order[k]][4].toFixed(2) : "-"], ["largest IoU with a kept box", k < CANDS.length ? S.over[k].toFixed(2) : "-"], ["kept", kept], ["removed", done - kept]];
    },
    render(g, S, k) {
      ["  o  ", " /|\\ ", " / \\ "].forEach((s, i) => { g.text(8, 7 + i, s.replace(/ /g, " "), 1); g.text(31, 9 + i, s, 1); g.text(39, 10 + i, s, 1); });
      S.order.forEach((i, n) => {
        const c = CANDS[i];
        if (n >= k) return;
        if (S.dec[n]) { g.box(c[0], c[1], c[2], c[3], 3); g.text(c[0] + 1, c[1], c[4].toFixed(2), 3); }
      });
      if (k < CANDS.length) { const c = CANDS[S.order[k]]; g.box(c[0], c[1], c[2], c[3], 5); g.text(c[0] + 1, c[1], c[4].toFixed(2), 5); }
      g.text(2, 20, "blue = kept    orange = being checked    removed boxes vanish", 2);
    },
  });

  // ======================================================= Data augmentation
  const AUG = ["flip", "rotate", "crop and zoom", "brightness", "noise"];
  R({
    id: "augment", group: "Computer Vision", title: "Data augmentation: same label, new picture",
    link: CV + "data_augmentation/", steps: 60, rate: 8, seed: 5,
    params: [{ id: "aug", label: "transform", min: 0, max: 4, value: 0, fmt: (v) => AUG[v] }],
    phases: [
      { name: "Flip", text: "A mirror image is still a landscape. Training on both teaches the model that left and right do not change the answer. (Do not flip text or digits: a flipped 6 is not a 6.)" },
      { name: "Rotate", text: "Small rotations mimic a tilted camera. The corners that come from outside the photo are filled with black." },
      { name: "Crop and zoom", text: "Taking a random part and scaling it up teaches the model to recognise the scene from partial views and at different sizes. Crop too much and the label may no longer be true." },
      { name: "Brightness", text: "Darker and brighter copies mimic different lighting, so the model does not depend on exact pixel values." },
      { name: "Noise", text: "Random noise mimics a cheap sensor or low light. Every epoch sees a freshly transformed copy, so the model rarely sees the exact same picture twice: a cheap way to fight overfitting." },
    ],
    init(S, r) {
      S.W = 26; S.H = 12;
      S.f = (x, y) => { // 0..1 coords: sun, hill and a small tree
        if (x < 0 || y < 0 || x > 1 || y > 1) return 0;
        let v = 0.15 + 0.25 * y;
        if ((x - 0.75) ** 2 + ((y - 0.25) * 0.55) ** 2 < 0.012) v = 1;
        if (y > 0.65 + 0.12 * Math.sin(x * 5)) v = 0.55;
        if (Math.abs(x - 0.25) < 0.02 && y > 0.45 && y < 0.7) v = 0.9;
        if ((x - 0.25) ** 2 + ((y - 0.42) * 0.6) ** 2 < 0.005) v = 0.85;
        return v;
      };
      S.eps = Array.from({ length: S.H }, () => Array.from({ length: S.W }, () => r.normal()));
    },
    amount: (k) => (k < 30 ? k / 29 : (59 - k) / 29),
    phase: (S) => S.params.aug,
    value(S, k, x, y) {
      const a = this.amount(k), u = (x + 0.5) / S.W, v = (y + 0.5) / S.H;
      switch (S.params.aug) {
        case 0: return S.f(a >= 0.5 ? 1 - u : u, v);
        case 1: { const th = a * 0.35, cx = (u - 0.5) * 2.17, cy = v - 0.5, c = Math.cos(th), s = Math.sin(th); return S.f((c * cx + s * cy) / 2.17 + 0.5, -s * cx + c * cy + 0.5); }
        case 2: { const z = 1 + a; return S.f(0.1 + (u - 0.1) / z, 0.6 + (v - 0.6) / z); }
        case 3: return clamp(S.f(u, v) * (0.4 + 1.2 * a), 0, 1);
        default: return clamp(S.f(u, v) + S.eps[y][x] * 0.3 * a, 0, 1);
      }
    },
    readouts(S, k) {
      const a = this.amount(k), amt = [a >= 0.5 ? "mirrored" : "none", (a * 0.35 * 180 / Math.PI).toFixed(0) + "°", "zoom x" + (1 + a).toFixed(2), "x" + (0.4 + 1.2 * a).toFixed(2), "noise std " + (0.3 * a).toFixed(2)][S.params.aug];
      return [["transform", AUG[S.params.aug]], ["amount", amt], ["label", "landscape (unchanged)"]];
    },
    render(g, S, k) {
      const X1 = 3, X2 = 35, Y0 = 3;
      g.text(X1, 1, "original", 2); g.text(X2, 1, "augmented copy", 2);
      for (let y = 0; y < S.H; y++) for (let x = 0; x < S.W; x++) { g.shade(X1 + x, Y0 + y, S.f((x + 0.5) / S.W, (y + 0.5) / S.H), 1); g.shade(X2 + x, Y0 + y, this.value(S, k, x, y), 3); }
      g.text(X1 + 6, 17, "label: landscape", 2); g.text(X2 + 6, 17, "label: landscape", 3);
      g.text(30, 9, "->", 5);
    },
  });
})();
