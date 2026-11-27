/* Topic visuals. Each scene runs the REAL algorithm (seeded, pre-computed in
 * init) and draws one step of it. Simplified numbers, never simplified logic.
 * Ink: 1 ink, 2 faint, 3 blue, 4 purple, 5 orange.
 */
(function () {
  "use strict";
  const A = window.ASCII, R = A.register;
  const W = 64, H = 22;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const f2 = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2));
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const byRanges = (ranges) => (S, k) => { for (let i = ranges.length - 1; i >= 0; i--) if (k >= ranges[i]) return i; return 0; };
  // axis frame helper: maps data coords to grid coords inside [x0,x1]x[y0,y1]
  function frame(x0, y0, x1, y1, xmin, xmax, ymin, ymax) {
    return {
      X: (x) => x0 + (x - xmin) / (xmax - xmin) * (x1 - x0),
      Y: (y) => y1 - (y - ymin) / (ymax - ymin) * (y1 - y0),
      axes(g) { g.line(x0, y1, x1, y1, "-", 2); g.line(x0, y0, x0, y1, "|", 2); g.set(x0, y1, "+", 2); },
    };
  }

  // =========================================================== MATHEMATICS
  R({
    id: "everything-is-numbers", group: "Mathematics", title: "To a computer, a picture is numbers",
    link: "00_Mathematics/00_Why_Mathematics/", steps: 80, rate: 6,
    phases: [
      { name: "Scan", text: "The computer reads the picture one <b>pixel</b> (tiny square) at a time, left to right, top to bottom. Each pixel is stored as one brightness number: <code>0</code> is black, <code>255</code> is white, in between is grey." },
      { name: "Store", text: "All 64 numbers together <i>are</i> the picture. The computer never sees a face, only this grid. A phone photo works the same way, just with millions of numbers, and three per pixel (red, green, blue)." },
    ],
    phase: byRanges([0, 64]),
    init(S) {
      S.img = [
        [0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 255, 0, 0, 255, 0, 0], [0, 0, 255, 0, 0, 255, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 255, 0, 0, 0, 0, 255, 0], [0, 0, 255, 255, 255, 255, 0, 0], [0, 0, 0, 120, 120, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]];
    },
    readouts(S, k) {
      const i = Math.min(k, 63), r = Math.floor(i / 8), c = i % 8;
      return [["pixel (row, col)", `(${r}, ${c})`], ["brightness", S.img[r][c]], ["numbers stored", `${Math.min(k + 1, 64)} / 64`]];
    },
    render(g, S, k) {
      const y0 = 7, lx = 5, rx = 28;
      g.text(lx, y0 - 2, "what you see", 2); g.text(rx, y0 - 2, "what the computer stores", 2);
      for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
        const v = S.img[r][c], i = r * 8 + c, cur = i === k;
        const ch = v === 255 ? "@" : v === 120 ? "+" : ".";
        const ink = cur ? 3 : v ? 1 : 2;
        g.text(lx + c * 2, y0 + r, ch + ch, ink);
        if (i <= k) g.text(rx + c * 4, y0 + r, String(v).padStart(3), cur ? 3 : v ? 1 : 2);
      }
      g.text(22, y0 + 3, "-->", 3);
      if (k < 64) { const r = Math.floor(k / 8), c = k % 8; g.text(lx + c * 2, y0 + 8, "^^", 3); g.text(rx + c * 4, y0 + 8, "^^^", 3); }
      else g.center(y0 + 10, "64 numbers = 1 picture", 3);
    },
  });

  R({
    id: "gradient-descent", group: "Mathematics", title: "Gradient descent: walking down the error bowl",
    link: "00_Mathematics/05_Optimization/", steps: 45, rate: 3,
    phases: [
      { name: "Small steps", text: "The error of a model is a bowl, <code>loss = w&sup2;</code>. The ball starts high. Each step moves it by <b>learning rate &times; slope</b>, downhill. Steep places give big steps. Near the bottom the slope is almost flat, so the steps shrink by themselves." },
      { name: "Zig-zag", text: "With a bigger learning rate (0.85) the ball jumps <i>over</i> the bottom to the other side. It still gets there, but it bounces back and forth on the way." },
      { name: "Too big", text: "With learning rate 1.05 every jump lands <i>higher</i> than the last. The error grows instead of shrinking: training has <b>diverged</b>. Choosing the learning rate is one of the most important settings in all of ML." },
    ],
    phase: (S, k) => Math.min(2, Math.floor(k / 15)),
    init(S) {
      S.runs = [0.1, 0.85, 1.05].map((lr) => { const p = [0.9]; for (let i = 0; i < 15; i++) p.push(p[i] - lr * 2 * p[i]); return { lr, p }; });
    },
    readouts(S, k) {
      const r = S.runs[Math.min(2, Math.floor(k / 15))], j = k % 15, w = r.p[j];
      return [["learning rate", r.lr], ["step", j], ["w", f2(w)], ["slope 2w", f2(2 * w)], ["loss w²", f2(w * w)]];
    },
    render(g, S, k, f) {
      const run = S.runs[Math.min(2, Math.floor(k / 15))], j = k % 15;
      const F = frame(3, 1, 60, 19, -1.6, 1.6, 0, 2.6);
      F.axes(g);
      for (let x = 3; x <= 60; x++) { const w = -1.6 + (x - 3) / 57 * 3.2; const y = F.Y(w * w); if (y >= 1) g.set(x, y, ".", 2); }
      g.text(F.X(0) - 2, 20, "w = 0", 2);
      for (let i = 0; i < j; i++) {
        const a = run.p[i], b = run.p[i + 1];
        if (Math.abs(a) < 1.6 && Math.abs(b) < 1.6) g.line(F.X(a), F.Y(a * a) - 1, F.X(b), F.Y(b * b) - 1, "'", 4);
        if (Math.abs(a) < 1.6) g.set(F.X(a), F.Y(a * a) - 1, "o", 4);
      }
      const a = run.p[j], b = run.p[j + 1], w = lerp(a, b, f * f);
      if (Math.abs(w) < 1.6 && w * w < 2.6) g.set(F.X(w), F.Y(w * w) - 1, "@", 3);
      else g.text(w > 0 ? 50 : 5, 2, "^ off the chart", 5);
      g.text(5, 1, `lr = ${run.lr}`, 3);
    },
  });

  R({
    id: "galton-board", group: "Mathematics", title: "Probability: coin flips pile into a bell curve",
    link: "00_Mathematics/02_Probability_Statistics/", steps: 150, rate: 12,
    phases: [
      { name: "Bounce", text: "Each ball hits a peg and goes left or right with equal chance, exactly like a coin flip. Ten pegs means ten coin flips per ball." },
      { name: "Pile up", text: "The bin a ball lands in = how many times it went right. Most balls get a mix of lefts and rights, so they land near the middle. Reaching an edge needs ten rights in a row: chance 1 in 1024." },
      { name: "Bell curve", text: "The pile makes a bell shape: the <b>binomial distribution</b>. With many more pegs it becomes the <b>normal distribution</b>, the most common shape in statistics and the reason averages are so predictable." },
    ],
    phase: byRanges([0, 25, 120]),
    init(S, r) {
      S.P = 10; S.M = 130;
      S.path = Array.from({ length: S.M }, () => { const p = [0]; for (let i = 0; i < S.P; i++) p.push(p[i] + (r() < 0.5 ? 1 : 0)); return p; });
    },
    readouts(S, k) {
      const landed = Math.max(0, Math.min(S.M, k - S.P + 1));
      let mid = 0; for (let b = 0; b < landed; b++) { const v = S.path[b][S.P]; if (v >= 4 && v <= 6) mid++; }
      return [["balls landed", landed], ["in middle 3 bins", landed ? Math.round(100 * mid / landed) + "%" : "-"], ["theory (bins 4-6)", "65.6%"]];
    },
    render(g, S, k) {
      const cx = 32, top = 1, P = S.P;
      for (let r = 0; r < P; r++) for (let j = 0; j <= r; j++) g.set(cx + (j - r / 2) * 3, top + r, ".", 2);
      const counts = new Array(P + 1).fill(0);
      for (let b = 0; b < S.M; b++) {
        const age = k - b; if (age < 0) continue;
        if (age < P) { const j = S.path[b][age]; g.set(cx + (j - age / 2) * 3, top + age, "o", 3); }
        else counts[S.path[b][P]]++;
      }
      const base = 21, maxH = 9, scale = maxH / 36;
      for (let j = 0; j <= P; j++) {
        const x = cx + (j - P / 2) * 3, hgt = Math.round(counts[j] * scale);
        for (let y = 0; y < hgt; y++) g.text(x - 1, base - 1 - y, "##", j >= 4 && j <= 6 ? 3 : 1);
        g.text(x - 1, base, String(j).padStart(2), 2);
      }
    },
  });

  R({
    id: "matrix-transform", group: "Mathematics", title: "Linear algebra: a matrix moves space",
    link: "00_Mathematics/03_Linear_Algebra/", steps: 100, rate: 8,
    phases: [
      { name: "Shear", text: "A 2&times;2 matrix tells every point where to go. Watch the two arrows: the <b>first column</b> is where <code>i = (1,0)</code> lands, the <b>second column</b> is where <code>j = (0,1)</code> lands. Everything else follows. A shear slides the top sideways." },
      { name: "Rotate", text: "The matrix <code>[cos &minus;sin; sin cos]</code> rotates everything by 45&deg;. Shapes and areas stay the same, so the determinant stays 1." },
      { name: "Stretch", text: "Now <code>i</code> is stretched to 1.5 and <code>j</code> squashed to 0.5. The unit square's area becomes 1.5 &times; 0.5 = 0.75: that is the <b>determinant</b>." },
      { name: "Flip", text: "A negative determinant means space is flipped like a mirror. Neural-network layers are matrices too: each one moves the data's space so the next layer finds it easier to separate." },
      { name: "Back home", text: "The identity matrix <code>[1 0; 0 1]</code> leaves every point where it is." },
    ],
    phase: (S, k) => Math.min(4, Math.floor(k / 20)),
    init(S) {
      const c = Math.SQRT1_2;
      S.M = [[1, 0, 0, 1], [1, 1, 0, 1], [c, -c, c, c], [1.5, 0, 0, 0.5], [-1, 0, 0, 1], [1, 0, 0, 1]];
    },
    cur(S, k, f) {
      const seg = Math.min(4, Math.floor(k / 20)), j = k % 20, t = clamp((j + f) / 12, 0, 1), e = t * t * (3 - 2 * t);
      const a = S.M[seg], b = S.M[seg + 1];
      return a.map((v, i) => lerp(v, b[i], e));
    },
    readouts(S, k) {
      const m = this.cur(S, k, 0);
      return [["matrix", `[${f2(m[0])} ${f2(m[1])}; ${f2(m[2])} ${f2(m[3])}]`], ["i lands at", `(${f2(m[0])}, ${f2(m[2])})`], ["j lands at", `(${f2(m[1])}, ${f2(m[3])})`], ["determinant", f2(m[0] * m[3] - m[1] * m[2])]];
    },
    render(g, S, k, f) {
      const m = this.cur(S, k, f), ox = 32, oy = 11, sx = 10, sy = 5;
      const P = (x, y) => [ox + (m[0] * x + m[1] * y) * sx, oy - (m[2] * x + m[3] * y) * sy];
      for (let i = -4; i <= 4; i++) for (let t = -4; t <= 4; t += 0.1) {
        let [a, b] = P(i, t); g.set(a, b, ".", 2);[a, b] = P(t, i); g.set(a, b, ".", 2);
      }
      const sq = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]];
      for (let i = 0; i < 4; i++) { const [a, b] = P(...sq[i]), [c, d] = P(...sq[i + 1]); g.line(a, b, c, d, ":", 5); }
      let [a, b] = P(1, 0); g.line(ox, oy, a, b, "*", 3); g.set(a, b, "i", 3);
      [a, b] = P(0, 1); g.line(ox, oy, a, b, "*", 4); g.set(a, b, "j", 4);
      g.set(ox, oy, "o", 1);
    },
  });

  // ---------------------------------------------------------------- ALGEBRA
  R({
    id: "function-machine", group: "Mathematics", title: "Algebra: a function is a machine",
    link: "00_Mathematics/01_Algebra/01_Variables_and_Functions/", steps: 102, rate: 4,
    phases: [
      { name: "One machine", text: "A <b>function</b> takes an input, applies a rule, and gives exactly one output. Here the rule is <code>f(x) = 2x + 3</code>: double, then add 3. Each output becomes a dot on the graph; the dots fall on a straight line." },
      { name: "Chain: f(h(x))", text: "<b>Composition</b>: the output of one machine is the input of the next. First <code>h</code> squares the number, then <code>f</code> doubles and adds 3. So <code>f(h(2)) = f(4) = 11</code>." },
      { name: "Swap the order", text: "Same two machines, opposite order: <code>h(f(x))</code>. Now <code>h(f(2)) = h(7) = 49</code>, not 11. The order of machines matters, just as the order of layers matters in a neural network." },
    ],
    phase: byRanges([0, 42, 72]),
    init(S) {
      const f = (x) => 2 * x + 3, h = (x) => x * x;
      S.jobs = [];
      for (let x = -3; x <= 3; x++) S.jobs.push({ p: 0, x, a: ["x 2", "+ 3"], v1: 2 * x, v2: f(x) });
      for (let x = -2; x <= 2; x++) S.jobs.push({ p: 1, x, a: ["h: square", "f: 2x+3"], v1: h(x), v2: f(h(x)) });
      for (let x = -2; x <= 2; x++) S.jobs.push({ p: 2, x, a: ["f: 2x+3", "h: square"], v1: f(x), v2: h(f(x)) });
      S.at = (k) => ({ j: Math.min(Math.floor(k / 6), S.jobs.length - 1), s: k % 6 });
    },
    readouts(S, k) {
      const { j, s } = S.at(k), J = S.jobs[j];
      return [["input x", J.x], ["after 1st machine", s >= 2 ? J.v1 : "..."], ["output", s >= 5 ? J.v2 : "..."],
        ["rule", ["2x + 3", "f(h(x)) = 2x^2 + 3", "h(f(x)) = (2x + 3)^2"][J.p]]];
    },
    render(g, S, k, f) {
      const { j, s } = S.at(k), J = S.jobs[j];
      // pipeline: input -> box1 -> box2 -> output
      g.text(0, 4, "x = " + J.x, 1);
      g.line(8, 4, 13, 4, "-", 2); g.box(14, 2, 12, 5, J.p === 0 ? 3 : 4); g.text(15 + Math.floor((10 - J.a[0].length) / 2), 4, J.a[0], 1);
      g.line(26, 4, 31, 4, "-", 2); g.box(32, 2, 12, 5, J.p === 0 ? 3 : 4); g.text(33 + Math.floor((10 - J.a[1].length) / 2), 4, J.a[1], 1);
      g.line(44, 4, 49, 4, "-", 2); g.text(50, 4, s >= 5 ? "= " + J.v2 : "= ?", s >= 5 ? 3 : 2);
      const path = [9, 12, 20, 29, 38, 47], pos = s < 5 ? lerp(path[s], path[s + 1], f) : 47;
      if (s < 5) g.set(Math.round(pos), 3, "o", 3);
      if (s >= 2) g.text(17, 7, "= " + J.v1, 4);
      if (s >= 4) g.text(35, 7, "= " + J.v2, 4);
      // finished jobs of this phase
      const done = S.jobs.map((q, i) => [q, i]).filter(([q, i]) => q.p === J.p && (i < j || (i === j && s >= 5)));
      if (J.p === 0) {
        const F = frame(30, 9, 62, 21, -3.5, 3.5, -4, 10); F.axes(g);
        g.line(F.X(0), 9, F.X(0), 21, ":", 2); g.line(30, F.Y(0), 62, F.Y(0), ".", 2);
        if (done.length === 7) for (let gx = 31; gx <= 62; gx++) { const x = -3.5 + (gx - 30) / 32 * 7, y = F.Y(2 * x + 3); if (y >= 9 && y <= 20) g.set(gx, y, "-", 2); }
        done.forEach(([q]) => g.set(F.X(q.x), F.Y(q.v2), "@", 3));
        g.text(0, 10, " x | f(x)", 2); g.text(0, 11, "---+-----", 2);
        done.forEach(([q], i) => g.text(0, 12 + i, `${String(q.x).padStart(2)} | ${String(q.v2).padStart(3)}`, 1));
      } else {
        const fh = (x) => 2 * x * x + 3, hf = (x) => (2 * x + 3) ** 2;
        g.text(4, 10, "  x | f(h(x)) | h(f(x))", 2); g.text(4, 11, "----+---------+--------", 2);
        for (let x = -2; x <= 2; x++) {
          const row = 12 + (x + 2) * 2;
          const showA = J.p === 2 || done.some(([q]) => q.x === x), showB = J.p === 2 && done.some(([q]) => q.x === x);
          g.text(4, row, `${String(x).padStart(3)} | ${showA ? String(fh(x)).padStart(7) : "      ."} | ${showB ? String(hf(x)).padStart(6) : "     ."}`, 1);
        }
        g.text(32, 20, J.p === 1 ? "square first, then 2x+3" : "2x+3 first, then square", J.p === 1 ? 4 : 5);
      }
    },
  });

  R({
    id: "two-lines", group: "Mathematics", title: "Algebra: two equations, two lines, one answer?",
    link: "00_Mathematics/01_Algebra/02_Linear_Equations/", steps: 90, rate: 6,
    phases: [
      { name: "One solution", text: "Each <b>linear equation</b> in two unknowns is a straight line. <code>x + y = 5</code> and <code>x - y = 1</code> cross at exactly one point, <code>(3, 2)</code>: the only pair that makes both true. The <b>determinant</b> is -2, not 0, so a unique answer exists." },
      { name: "No solution", text: "<code>x + y = 5</code> and <code>2x + 2y = 12</code> have the same slope, so the lines are <b>parallel</b> and never meet. The determinant is 0 and <code>np.linalg.solve</code> refuses: \"Singular matrix\"." },
      { name: "Infinitely many", text: "<code>2x + 2y = 10</code> is just <code>x + y = 5</code> doubled: the same line drawn twice. Every point on it works, so there is no single answer. The determinant is 0 again." },
    ],
    phase: byRanges([0, 30, 60]),
    init(S) {
      // each system: a1 x + b1 y = c1 ; a2 x + b2 y = c2
      S.sys = [[1, 1, 5, 1, -1, 1], [1, 1, 5, 2, 2, 12], [1, 1, 5, 2, 2, 10]].map(([a1, b1, c1, a2, b2, c2]) => {
        const det = a1 * b2 - b1 * a2;
        let kind, sol = null;
        if (det !== 0) { sol = [(c1 * b2 - b1 * c2) / det, (a1 * c2 - c1 * a2) / det]; kind = "one solution"; }
        else kind = (a1 * c2 === a2 * c1) ? "infinitely many" : "no solution";
        return { e: [[a1, b1, c1], [a2, b2, c2]], det, sol, kind };
      });
    },
    readouts(S, k) {
      const q = S.sys[Math.floor(k / 30)], t = k % 30, eq = ([a, b, c]) => `${a === 1 ? "" : a}x ${b < 0 ? "-" : "+"} ${Math.abs(b) === 1 ? "" : Math.abs(b)}y = ${c}`;
      return [["equation 1", eq(q.e[0])], ["equation 2", t >= 12 ? eq(q.e[1]) : "..."], ["determinant", t >= 24 ? q.det : "..."],
        ["result", t >= 24 ? (q.sol ? `x = ${q.sol[0]}, y = ${q.sol[1]}` : q.kind) : "..."]];
    },
    render(g, S, k) {
      const q = S.sys[Math.floor(k / 30)], t = k % 30;
      const F = frame(4, 1, 60, 20, -1, 7, -2, 7); F.axes(g);
      g.line(F.X(0), 1, F.X(0), 20, ":", 2); g.line(4, F.Y(0), 60, F.Y(0), ".", 2);
      g.text(F.X(0) + 1, 1, "y", 2); g.text(60, F.Y(0) - 1, "x", 2);
      const draw = ([a, b, c], upto, ch, ink) => {
        for (let gx = 5; gx <= 60; gx++) {
          if ((gx - 5) / 55 > upto) break;
          const x = -1 + (gx - 4) / 56 * 8, y = (c - a * x) / b, gy = F.Y(y);
          if (gy >= 1 && gy <= 20) g.set(gx, gy, ch, ink);
        }
      };
      draw(q.e[0], Math.min(1, t / 11), "-", 3);
      const same = q.kind === "infinitely many";
      if (t >= 12) draw(q.e[1], Math.min(1, (t - 12) / 11), same ? "=" : "~", same ? 4 : 5);
      if (t >= 24) {
        if (q.sol) { const gx = Math.round(F.X(q.sol[0])), gy = Math.round(F.Y(q.sol[1])); g.set(gx, gy, "@", 5); g.text(gx - 8, gy, `(${q.sol[0]}, ${q.sol[1]})`, 5); }
        else g.text(34, 2, q.kind === "no solution" ? "parallel: never meet" : "same line: meet everywhere", 5);
        g.text(34, 3, "det = " + q.det, 4);
      }
    },
  });

  R({
    id: "slope-intercept", group: "Mathematics", title: "Algebra: slope, intercept and distance",
    link: "00_Mathematics/01_Algebra/03_Graphs_and_Coordinates/", steps: 80, rate: 6,
    phases: [
      { name: "Slope", text: "In <code>y = mx + c</code> the <b>slope</b> <code>m</code> is rise over run: how far the line goes up for one step right (the small triangle). Positive slope climbs to the right, 0 is flat, negative falls." },
      { name: "Intercept", text: "Now the slope stays 0.5 and the <b>intercept</b> <code>c</code> changes. The whole line slides up or down without turning. <code>c</code> is where the line crosses the y-axis, the output when <code>x = 0</code>: in ML it is the bias <code>b</code>." },
      { name: "Distance", text: "From <code>P(1, 2)</code> to <code>Q(4, 6)</code>: run 3, rise 4. <b>Pythagoras</b> gives the straight-line distance <code>&radic;(3&sup2; + 4&sup2;) = 5</code>. The same formula, with more terms, measures how similar two data points are." },
    ],
    phase: byRanges([0, 40, 64]),
    init(S) {
      S.mc = (k) => {
        if (k < 20) return [lerp(0, 2, k / 19), 1];
        if (k < 40) return [lerp(2, -2, (k - 20) / 19), 1];
        if (k < 64) return [0.5, lerp(-2, 3, (k - 40) / 23)];
        return [4 / 3, 2 / 3];
      };
    },
    readouts(S, k) {
      const [m, c] = S.mc(k);
      if (k >= 64) return [["run", 3], ["rise", 4], ["slope", "4/3 = 1.33"], ["distance", "5"]];
      return [["slope m", m.toFixed(2)], ["intercept c", c.toFixed(2)], ["rise for run 1", m.toFixed(2)], ["line", `y = ${m.toFixed(2)}x ${c < 0 ? "-" : "+"} ${Math.abs(c).toFixed(2)}`]];
    },
    render(g, S, k) {
      const F = frame(4, 1, 60, 20, -1, 6, -3, 8); F.axes(g);
      const ox = Math.round(F.X(0)), oy = Math.round(F.Y(0));
      g.line(ox, 1, ox, 20, ":", 2); g.line(4, oy, 60, oy, ".", 2); g.text(ox + 1, 1, "y", 2); g.text(60, oy - 1, "x", 2);
      const [m, c] = S.mc(k);
      for (let gx = 5; gx <= 60; gx++) { const x = -1 + (gx - 4) / 56 * 7, gy = F.Y(m * x + c); if (gy >= 1 && gy <= 20) g.set(gx, gy, "*", k >= 64 ? 2 : 3); }
      if (k < 40) {
        const x1 = 1, y1 = m * 1 + c;
        g.line(F.X(x1), F.Y(y1), F.X(x1 + 1), F.Y(y1), "-", 4); g.line(F.X(x1 + 1), F.Y(y1), F.X(x1 + 1), F.Y(y1 + m), "|", 5);
        g.text(F.X(x1) + 1, F.Y(y1) + (m >= 0 ? 1 : -1), "run 1", 4); g.text(F.X(x1 + 1) + 2, F.Y(y1 + m / 2), "rise " + m.toFixed(2), 5);
      } else if (k < 64) {
        g.set(ox, F.Y(c), "@", 5); g.text(ox + 2, F.Y(c) - 1, "c = " + c.toFixed(2), 5);
      } else {
        const t = Math.min(1, (k - 64) / 8);
        g.line(F.X(1), F.Y(2), F.X(1 + 3 * t), F.Y(2), "-", 4);
        if (k >= 68) g.line(F.X(4), F.Y(2), F.X(4), F.Y(2 + 4 * Math.min(1, (k - 68) / 6)), "|", 5);
        if (k >= 72) g.line(F.X(1), F.Y(2), F.X(4), F.Y(6), "#", 3);
        g.set(F.X(1), F.Y(2), "P", 1); g.set(F.X(4), F.Y(6), "Q", 1);
        g.text(F.X(2), F.Y(2) + 1, "run 3", 4); if (k >= 68) g.text(F.X(4) + 2, F.Y(4), "rise 4", 5);
        if (k >= 72) g.text(F.X(1) - 2, F.Y(4.5), "distance 5", 3);
      }
    },
  });

  R({
    id: "exp-log", group: "Mathematics", title: "Exponents and logs: doubling, then taming it",
    link: "00_Mathematics/01_Algebra/04_Exponents_and_Logarithms/", steps: 22, rate: 2,
    phases: [
      { name: "Normal axis", text: "Two ways to grow from 100: <b>add 50</b> every hour (<code>-</code>) or <b>double</b> every hour (<code>@</code>). For a few hours they look alike. After 10 hours, adding gives 600 and doubling gives 102,400. On a normal axis the early doubling values are squashed flat at the bottom." },
      { name: "Log axis", text: "Same numbers, but each step up the axis now <b>multiplies</b> by 10 instead of adding. Doubling becomes a straight line: the <b>logarithm</b> counts how many times we multiplied. <code>log2(102400 / 100) = 10</code> doublings. Adding 50 bends over, because it grows ever more slowly in multiplying terms." },
    ],
    phase: byRanges([0, 11]),
    init(S) {
      S.lin = Array.from({ length: 11 }, (_, t) => 100 + 50 * t);
      S.dbl = Array.from({ length: 11 }, (_, t) => 100 * 2 ** t);
    },
    readouts(S, k) {
      const t = k % 11;
      return [["hour", t], ["add 50", S.lin[t].toLocaleString("en-IN")], ["double", S.dbl[t].toLocaleString("en-IN")], ["doublings = log2(value/100)", Math.log2(S.dbl[t] / 100).toFixed(0)]];
    },
    render(g, S, k) {
      const log = k >= 11, t = k % 11;
      const F = log ? frame(9, 1, 60, 19, 0, 10, 2, 5.1) : frame(9, 1, 60, 19, 0, 10, 0, 105000);
      F.axes(g);
      const Yv = (v) => Math.round(F.Y(log ? Math.log10(v) : v));
      const ticks = log ? [[100, "100"], [1000, "1k"], [10000, "10k"], [100000, "100k"]] : [[0, "0"], [25000, "25k"], [50000, "50k"], [75000, "75k"], [100000, "100k"]];
      ticks.forEach(([v, s]) => { g.text(8 - s.length, Yv(v), s, 2); for (let x = 10; x <= 60; x += 3) g.set(x, Yv(v), ".", 2); });
      for (let i = 0; i <= 10; i += 2) g.text(Math.round(F.X(i)), 20, String(i), 2);
      g.text(28, 21, "hours", 2);
      for (let i = 0; i <= t; i++) {
        g.set(Math.round(F.X(i)), Yv(S.lin[i]), "-", 4);
        g.set(Math.round(F.X(i)), Yv(S.dbl[i]), "@", i === t ? 5 : 3);
      }
      g.text(12, 1, log ? "LOG axis: x10 per step" : "NORMAL axis", log ? 4 : 1);
      g.text(42, 21, "@ double  - add 50", 2);
    },
  });

  // ======================================================= MACHINE LEARNING
  R({
    id: "linear-regression", group: "Machine Learning", title: "Linear regression learns a line",
    link: "11_Algorithm_Atlas/01_Machine_Learning/linear_regression/", steps: 50, rate: 6,
    hint: "click the grid to add a data point",
    params: [{ id: "lr", label: "learning rate", min: 0.1, max: 1.6, step: 0.1, value: 0.5, fmt: (v) => (+v).toFixed(1) }],
    phases: [
      { name: "Guess", text: "Start with a flat line, a bad guess. Each dotted gap is one <b>error</b>: the distance between the line and a real point." },
      { name: "Learn", text: "Every epoch (one pass over the data), gradient descent tilts and shifts the line a little in the direction that makes the <b>mean squared error</b> smaller." },
      { name: "Settle", text: "The changes are now tiny: the line sits at the bottom of the error bowl. The error is not zero, because real data is noisy." },
      { name: "Overshoot", text: "The <b>learning rate</b> is too big: every step jumps past the bottom of the error bowl and lands higher up. The error grows instead of shrinking. Lower the slider." },
    ],
    phase(S, k) {
      if (k === 0) return 0;
      if (S.div && k >= 3) return 3;
      return Math.abs(S.hist[k][2] - S.hist[k - 1][2]) < 0.002 * S.hist[0][2] ? 2 : 1;
    },
    init(S, r) {
      S.x = Array.from({ length: 22 }, () => 0.05 + r() * 0.9);
      S.y = S.x.map((x) => clamp(0.15 + 0.65 * x + r.normal() * 0.07, 0.02, 0.98));
    },
    compute(S) {
      let w = 0, b = 0.5; S.hist = [];
      const n = S.x.length, lr = S.params.lr;
      for (let e = 0; e < 50; e++) {
        let mse = 0; S.x.forEach((x, i) => { mse += (w * x + b - S.y[i]) ** 2; });
        S.hist.push([w, b, mse / n]);
        let dw = 0, db = 0; S.x.forEach((x, i) => { const e2 = w * x + b - S.y[i]; dw += 2 * e2 * x / n; db += 2 * e2 / n; });
        w -= lr * dw; b -= lr * db;
      }
      S.div = S.hist[49][2] > S.hist[0][2];
    },
    pointer(S, gx, gy, t) {
      if (t !== "down" || gx < 5 || gx > 60 || gy < 1 || gy > 19) return false;
      S.x.push((gx - 4) / 56); S.y.push((19 - gy) / 18); return "compute";
    },
    readouts(S, k) { const [w, b, m] = S.hist[k]; return [["epoch", k], ["slope w", f2(w)], ["intercept b", f2(b)], ["MSE", m < 1000 ? m.toFixed(4) : m.toExponential(2)]]; },
    render(g, S, k) {
      const F = frame(4, 1, 60, 19, 0, 1, 0, 1); F.axes(g);
      const [w, b] = S.hist[k];
      S.x.forEach((x, i) => { const y0 = F.Y(S.y[i]), y1 = clamp(F.Y(w * x + b), -1, 23); g.line(F.X(x), y0, F.X(x), y1, ":", 2); });
      for (let gx = 4; gx <= 60; gx++) { const x = (gx - 4) / 56; const y = F.Y(w * x + b); if (y >= 1 && y <= 19) g.set(gx, y, "-", 3); }
      S.x.forEach((x, i) => g.set(F.X(x), F.Y(S.y[i]), "o", 1));
      g.text(6, 20, "x: input", 2); g.text(46, 1, "y = w x + b", 3);
    },
  });
  R({
    id: "logistic-regression", group: "Machine Learning", title: "Logistic regression draws a boundary",
    link: "11_Algorithm_Atlas/01_Machine_Learning/logistic_regression/", steps: 60, rate: 6,
    phases: [
      { name: "Random line", text: "Two classes: <code>o</code> and <code>x</code>. The model computes a score <code>w&middot;x + b</code> for every point and squashes it with the <b>sigmoid</b> into a probability between 0 and 1. The dotted area is where it says \"x\" (probability &gt; 0.5)." },
      { name: "Push apart", text: "Gradient descent on the <b>log loss</b> turns and shifts the boundary (<code>:</code>) so that more points end up on their own side, and pushes probabilities towards 0 or 1." },
      { name: "Separated", text: "The boundary is a straight line, because the score is linear. For curved boundaries we will need trees, kernels or neural networks." },
    ],
    phase: byRanges([0, 3, 35]),
    init(S, r) {
      S.p = [];
      for (let i = 0; i < 40; i++) { const c = i % 2; S.p.push([c ? 0.65 + r.normal() * 0.12 : 0.35 + r.normal() * 0.12, c ? 0.62 + r.normal() * 0.13 : 0.36 + r.normal() * 0.13, c]); }
      let w1 = -1, w2 = 0.4, b = 0.2; S.hist = [];
      for (let e = 0; e < 60; e++) {
        let loss = 0, acc = 0;
        S.p.forEach(([x, y, c]) => { const p = clamp(sig(w1 * (x - 0.5) * 6 + w2 * (y - 0.5) * 6 + b), 1e-6, 1 - 1e-6); loss -= c ? Math.log(p) : Math.log(1 - p); acc += (p > 0.5) === !!c; });
        S.hist.push([w1, w2, b, loss / S.p.length, acc / S.p.length]);
        for (let s = 0; s < 3; s++) {
          let g1 = 0, g2 = 0, gb = 0;
          S.p.forEach(([x, y, c]) => { const p = sig(w1 * (x - 0.5) * 6 + w2 * (y - 0.5) * 6 + b); g1 += (p - c) * (x - 0.5) * 6; g2 += (p - c) * (y - 0.5) * 6; gb += p - c; });
          const n = S.p.length; w1 -= 0.3 * g1 / n; w2 -= 0.3 * g2 / n; b -= 0.3 * gb / n;
        }
      }
    },
    readouts(S, k) { const h = S.hist[k]; return [["epoch", k], ["log loss", h[3].toFixed(3)], ["accuracy", Math.round(h[4] * 100) + "%"], ["weights", `${f2(h[0])}, ${f2(h[1])}`]]; },
    render(g, S, k) {
      const [w1, w2, b] = S.hist[k];
      for (let gy = 1; gy < 21; gy++) for (let gx = 2; gx < 62; gx++) {
        const x = (gx - 2) / 60, y = 1 - (gy - 1) / 20, p = sig(w1 * (x - 0.5) * 6 + w2 * (y - 0.5) * 6 + b);
        if (Math.abs(p - 0.5) < 0.035) g.set(gx, gy, ":", 3); else if (p > 0.5 && (gx + gy) % 2) g.set(gx, gy, ".", 2);
      }
      S.p.forEach(([x, y, c]) => g.set(2 + x * 60, 1 + (1 - y) * 20, c ? "x" : "o", c ? 4 : 1));
    },
  });

  R({
    id: "k-means", group: "Machine Learning", title: "K-Means finds groups without labels",
    link: "11_Algorithm_Atlas/01_Machine_Learning/k_means/", seed: 11, steps: 1, rate: 2.5,
    hint: "click the grid to add a point",
    params: [{ id: "K", label: "K (number of groups)", min: 2, max: 5, value: 3 }],
    phases: [
      { name: "Assign", text: "Nobody told the computer the groups. K-Means drops K centres (<code>A B C ...</code>) and gives every point to its <b>nearest</b> centre." },
      { name: "Update", text: "Each centre moves to the <b>average position</b> of the points it owns. Then we assign again. Assign, update, repeat." },
      { name: "Converged", text: "Nothing changes any more. The <b>inertia</b> (total squared distance from points to their centre) never goes up along the way. Try other K: the algorithm always returns K groups, even when that is the wrong number." },
    ],
    init(S, r) {
      const blobs = [[0.2, 0.3], [0.75, 0.25], [0.5, 0.78]];
      S.pts = []; blobs.forEach(([cx, cy]) => { for (let i = 0; i < 18; i++) S.pts.push([clamp(cx + r.normal() * 0.08, 0, 1), clamp(cy + r.normal() * 0.09, 0, 1)]); });
    },
    compute(S) {
      const K = S.params.K, idx = [...Array(K).keys()];
      let C = [[0.1, 0.9], [0.15, 0.8], [0.9, 0.9], [0.5, 0.1], [0.95, 0.5]].slice(0, K), lab = S.pts.map(() => -1);
      const d2 = (p, c) => (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2;
      const inertia = () => S.pts.reduce((s, p, i) => s + (lab[i] < 0 ? 0 : d2(p, C[lab[i]])), 0);
      S.st = [{ C: C.map((c) => c.slice()), lab: lab.slice(), kind: 0, inr: null }];
      for (let it = 0; it < 20; it++) {
        const nl = S.pts.map((p) => idx.reduce((bi, j) => (d2(p, C[j]) < d2(p, C[bi]) ? j : bi), 0));
        const changed = nl.some((v, i) => v !== lab[i]); lab = nl;
        S.st.push({ C: C.map((c) => c.slice()), lab: lab.slice(), kind: 0, inr: inertia(), it });
        if (!changed) break;
        C = C.map((c, j) => { const m = S.pts.filter((_, i) => lab[i] === j); return m.length ? [m.reduce((s, p) => s + p[0], 0) / m.length, m.reduce((s, p) => s + p[1], 0) / m.length] : c; });
        S.st.push({ C: C.map((c) => c.slice()), lab: lab.slice(), kind: 1, inr: inertia(), it });
      }
      for (let i = 0; i < 3; i++) S.st.push(Object.assign({}, S.st[S.st.length - 1], { kind: 2 }));
      this.steps = S.st.length;
    },
    pointer(S, gx, gy, t) { if (t !== "down") return false; S.pts.push([clamp((gx - 3) / 58, 0, 1), clamp(1 - (gy - 1) / 19, 0, 1)]); return "compute"; },
    phase: (S, k) => S.st[k].kind,
    readouts(S, k) { const s = S.st[k]; return [["K", S.params.K], ["iteration", s.it == null ? 0 : s.it + 1], ["inertia", s.inr == null ? "-" : s.inr.toFixed(3)], ["points", S.pts.length]]; },
    render(g, S, k, f) {
      const s = S.st[k], nx = S.st[Math.min(k + 1, S.st.length - 1)];
      const X = (x) => 3 + x * 58, Y = (y) => 1 + (1 - y) * 19, sym = ["o", "x", "+", "*", "#"], ink = [3, 4, 5, 1, 3];
      S.pts.forEach((p, i) => g.set(X(p[0]), Y(p[1]), s.lab[i] < 0 ? "." : sym[s.lab[i]], s.lab[i] < 0 ? 2 : ink[s.lab[i]]));
      s.C.forEach((c, j) => {
        const t = nx.kind === 1 && s.kind === 0 ? f : 0;
        const x = X(lerp(c[0], nx.C[j][0], t)), y = Y(lerp(c[1], nx.C[j][1], t));
        g.text(x - 1, y, "[" + "ABCDE"[j] + "]", ink[j]);
      });
    },
  });
  R({
    id: "overfitting", group: "Machine Learning", title: "Underfitting, good fit, overfitting",
    link: "02_Machine_Learning/01_Fundamentals/", seed: 3, steps: 72, rate: 8,
    phases: [
      { name: "Too simple", text: "A straight line (degree 1) cannot bend to follow the wave. It misses the training points <code>o</code> and the new test points <code>x</code> alike: <b>underfitting</b>, also called high bias." },
      { name: "Just right", text: "A degree-3 curve follows the real pattern (the faint dotted wave) and ignores most of the noise. Its error on the unseen <code>x</code> points is the lowest of the three." },
      { name: "Too flexible", text: "A degree-9 curve threads through almost every training point, so training error is tiny. But it wiggles wildly in between, and its error on the unseen <code>x</code> points shoots up: <b>overfitting</b>, also called high variance." },
    ],
    phase: (S, k) => Math.min(2, Math.floor(k / 24)),
    init(S, r) {
      const truth = (x) => Math.sin(3 * x);
      S.truth = truth;
      S.tr = Array.from({ length: 10 }, (_, i) => { const x = -1 + 2 * (i + 0.5) / 10 + r.normal() * 0.04; return [x, truth(x) + r.normal() * 0.25]; });
      S.te = Array.from({ length: 30 }, (_, i) => { const x = -0.97 + 1.94 * (i + 0.5) / 30; return [x, truth(x) + r.normal() * 0.25]; });
      function fit(deg) {
        const n = deg + 1, Aa = Array.from({ length: n }, () => new Array(n + 1).fill(0));
        S.tr.forEach(([x, y]) => { for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) Aa[i][j] += x ** (i + j); Aa[i][n] += y * x ** i; } });
        for (let i = 0; i < n; i++) Aa[i][i] += 1e-9;
        for (let c = 0; c < n; c++) {
          let p = c; for (let r2 = c + 1; r2 < n; r2++) if (Math.abs(Aa[r2][c]) > Math.abs(Aa[p][c])) p = r2;
          [Aa[c], Aa[p]] = [Aa[p], Aa[c]];
          for (let r2 = 0; r2 < n; r2++) if (r2 !== c) { const m = Aa[r2][c] / Aa[c][c]; for (let j = c; j <= n; j++) Aa[r2][j] -= m * Aa[c][j]; }
        }
        const co = Aa.map((row, i) => row[n] / row[i]);
        const pf = (x) => co.reduce((s, c, i) => s + c * x ** i, 0);
        const mse = (D) => D.reduce((s, [x, y]) => s + (pf(x) - y) ** 2, 0) / D.length;
        return { deg, pf, train: mse(S.tr), test: mse(S.te) };
      }
      S.fits = [fit(1), fit(3), fit(9)];
    },
    readouts(S, k) { const F = S.fits[Math.min(2, Math.floor(k / 24))]; return [["polynomial degree", F.deg], ["train error (MSE)", F.train.toFixed(3)], ["test error (MSE)", F.test.toFixed(3)]]; },
    render(g, S, k) {
      const F = S.fits[Math.min(2, Math.floor(k / 24))], j = k % 24, fr = frame(3, 1, 60, 19, -1, 1, -2, 2);
      fr.axes(g);
      for (let gx = 3; gx <= 60; gx++) { const x = -1 + (gx - 3) / 57 * 2; g.set(gx, fr.Y(S.truth(x)), (gx % 2) ? "." : " ", 2); }
      const upto = 3 + 57 * Math.min(1, (j + 1) / 14);
      for (let gx = 3; gx <= upto; gx++) { const x = -1 + (gx - 3) / 57 * 2, y = fr.Y(F.pf(x)); if (y >= 1 && y <= 19) g.set(gx, y, "*", 3); }
      S.tr.forEach(([x, y]) => g.set(fr.X(x), fr.Y(y), "o", 1));
      S.te.forEach(([x, y]) => g.set(fr.X(x), fr.Y(y), "x", 5));
      g.text(5, 20, "o train   x test   ... true pattern", 2);
    },
  });

  R({
    id: "threshold-tradeoff", group: "Machine Learning", title: "Precision vs recall: moving the threshold",
    link: "02_Machine_Learning/06_Model_Evaluation/", seed: 3, steps: 80, rate: 8,
    phases: [
      { name: "Catch everything", text: "The model gives each case a score. Anything right of the threshold <code>|</code> is called positive. A low threshold catches almost every real positive (high <b>recall</b>, few misses) but raises many <b>false alarms</b> (low precision)." },
      { name: "Balance", text: "In the middle, both kinds of mistakes are moderate. Top row: real positives (blue = caught <b>TP</b>, orange = missed <b>FN</b>). Bottom row: real negatives (purple = false alarm <b>FP</b>, grey = correctly ignored <b>TN</b>)." },
      { name: "Be picky", text: "A high threshold only flags very confident cases: few false alarms (high <b>precision</b>) but many misses (low recall). Which side is better depends on the cost: missing a disease vs. a spam email in your inbox." },
    ],
    phase(S, k) { const t = this.th(k); return t < 0.38 ? 0 : t < 0.62 ? 1 : 2; },
    th: (k) => { const u = k < 40 ? k / 39 : (79 - k) / 39; return 0.08 + 0.84 * u; },
    init(S, r) {
      S.pos = Array.from({ length: 60 }, () => clamp(0.64 + r.normal() * 0.15, 0.01, 0.99));
      S.neg = Array.from({ length: 60 }, () => clamp(0.36 + r.normal() * 0.15, 0.01, 0.99));
    },
    counts(S, k) { const t = this.th(k); const TP = S.pos.filter((v) => v >= t).length, FN = 60 - TP, FP = S.neg.filter((v) => v >= t).length, TN = 60 - FP; return { t, TP, FN, FP, TN }; },
    readouts(S, k) {
      const c = this.counts(S, k), P = c.TP + c.FP ? c.TP / (c.TP + c.FP) : 1, Rc = c.TP / 60;
      return [["threshold", c.t.toFixed(2)], ["TP / FN", `${c.TP} / ${c.FN}`], ["FP / TN", `${c.FP} / ${c.TN}`], ["precision", P.toFixed(2)], ["recall", Rc.toFixed(2)]];
    },
    render(g, S, k) {
      const t = this.th(k), bins = 20, X0 = 2, mid = 11;
      const hp = new Array(bins).fill(0), hn = new Array(bins).fill(0);
      S.pos.forEach((v) => hp[Math.min(bins - 1, Math.floor(v * bins))]++);
      S.neg.forEach((v) => hn[Math.min(bins - 1, Math.floor(v * bins))]++);
      for (let b = 0; b < bins; b++) {
        const right = (b + 0.5) / bins >= t;
        for (let i = 0; i < hp[b] && i < 9; i++) g.text(X0 + b * 3, mid - 1 - i, "##", right ? 3 : 5);
        for (let i = 0; i < hn[b] && i < 9; i++) g.text(X0 + b * 3, mid + 1 + i, "##", right ? 4 : 2);
      }
      g.line(X0, mid, X0 + 59, mid, "-", 2);
      const tx = X0 + t * 60;
      for (let y = 0; y < 21; y++) g.set(tx, y, "|", 1);
      g.text(2, 0, "real positives", 3); g.text(2, 21, "real negatives", 2);
      g.text(Math.min(52, tx + 2), 0, "-> called positive", 1);
    },
  });

  R({
    id: "q-learning", group: "Machine Learning", title: "Reinforcement learning: an agent learns a path",
    link: "02_Machine_Learning/05_Reinforcement_Learning/", seed: 4, steps: 1, rate: 7,
    phases: [
      { name: "Explore", text: "The agent <code>@</code> knows nothing. It wanders, mostly at random. Reaching <code>$</code> gives +1, falling in a pit <code>X</code> gives &minus;1, every move costs a little. After each move it updates a table of <b>Q-values</b>: how good each action is in each square." },
      { name: "Learning", text: "Good news travels backwards: squares next to the goal learn first, then their neighbours. The arrows show the best action the agent currently believes in for each square." },
      { name: "Learned", text: "After 300 practice episodes, with exploration switched off, the agent walks the short path and avoids the pits. This trial-and-error loop is <b>Q-learning</b>, the ancestor of the deep RL that plays games." },
    ],
    init(S, r) {
      const Wd = 9, Hd = 5, walls = new Set(["2,1", "2,2", "6,2", "6,3"]), pits = new Set(["4,4", "4,0", "7,1"]);
      Object.assign(S, { Wd, Hd, walls, pits, goal: [8, 0], start: [0, 4] });
      const Q = {}, key = (x, y) => x + "," + y, q = (x, y) => (Q[key(x, y)] ||= [0, 0, 0, 0]);
      const D = [[0, -1], [1, 0], [0, 1], [-1, 0]];
      const stepEnv = (x, y, a) => {
        let nx = x + D[a][0], ny = y + D[a][1];
        if (nx < 0 || ny < 0 || nx >= Wd || ny >= Hd || walls.has(key(nx, ny))) { nx = x; ny = y; }
        if (nx === 8 && ny === 0) return [nx, ny, 1, true];
        if (pits.has(key(nx, ny))) return [nx, ny, -1, true];
        return [nx, ny, -0.02, false];
      };
      const snap = () => { const o = {}; for (const kk in Q) o[kk] = Q[kk].slice(); return o; };
      const record = new Set([1, 3, 12, 40, 120]);
      S.frames = []; S.recEps = [];
      const runEp = (ep, eps, learn, rec) => {
        let [x, y] = S.start, tot = 0;
        const Qs = rec ? snap() : null;
        for (let t = 0; t < 45; t++) {
          const qa = q(x, y); const a = r() < eps ? r.int(4) : qa.indexOf(Math.max(...qa));
          const [nx, ny, rew, done] = stepEnv(x, y, a); tot += rew;
          if (learn) { const target = rew + (done ? 0 : 0.9 * Math.max(...q(nx, ny))); qa[a] += 0.5 * (target - qa[a]); }
          if (rec) S.frames.push({ ep, x, y, tot, Q: Qs, eps, done: false });
          x = nx; y = ny;
          if (done) { if (rec) S.frames.push({ ep, x, y, tot, Q: Qs, eps, done: true, rew }); break; }
        }
      };
      for (let ep = 1; ep <= 300; ep++) runEp(ep, 0.25, true, record.has(ep));
      runEp(301, 0, false, true);
      S.frames.forEach((fr) => { fr.ph = fr.ep <= 3 ? 0 : fr.ep <= 120 ? 1 : 2; });
      this.steps = S.frames.length;
      S.key = key;
    },
    phase: (S, k) => S.frames[k].ph,
    readouts(S, k) { const fr = S.frames[k]; return [["episode", fr.ep > 300 ? "300 (test, no exploring)" : fr.ep], ["exploration", fr.eps], ["reward so far", f2(fr.tot)]]; },
    render(g, S, k) {
      const fr = S.frames[k], cw = 6, ch = 4, X0 = 5, Y0 = 1, arrows = ["^", ">", "v", "<"];
      for (let y = 0; y < S.Hd; y++) for (let x = 0; x < S.Wd; x++) {
        const gx = X0 + x * cw + 2, gy = Y0 + y * ch + 1, kk = S.key(x, y);
        if (S.walls.has(kk)) { g.text(gx - 1, gy, "###", 1); g.text(gx - 1, gy + 1, "###", 1); continue; }
        if (S.pits.has(kk)) { g.text(gx, gy, "X", 5); continue; }
        if (x === 8 && y === 0) { g.text(gx, gy, "$", 3); continue; }
        const qa = fr.Q[kk];
        if (!qa || qa.every((v) => v === 0)) g.set(gx, gy, ".", 2);
        else { const a = qa.indexOf(Math.max(...qa)); g.set(gx, gy, arrows[a], Math.max(...qa) > 0 ? 4 : 2); }
      }
      g.set(X0 + fr.x * cw + 2, Y0 + fr.y * ch + 2, "@", 3);
      g.box(X0 - 1, Y0 - 1, S.Wd * cw + 1, S.Hd * ch + 1, 2);
      if (fr.done) g.text(X0 + 1, 21, fr.rew > 0 ? "reached the goal!" : "fell in a pit, episode over", fr.rew > 0 ? 3 : 5);
    },
  });

  // ========================================================== DEEP LEARNING
  R({
    id: "neural-network", group: "Deep Learning", title: "A neural network: forward pass and backprop",
    link: "11_Algorithm_Atlas/02_Deep_Learning/neural_network/", seed: 9, steps: 84, rate: 9,
    params: [{ id: "x0", label: "first input", min: 0, max: 1, step: 0.1, value: 0.9, fmt: (v) => (+v).toFixed(1), reinit: true }],
    phases: [
      { name: "Input", text: "Three input numbers enter on the left (for example: size, age, distance). Each circle is a <b>neuron</b>; its symbol shows how strongly it is switched on." },
      { name: "Forward pass", text: "Each neuron takes a <b>weighted sum</b> of the previous layer, adds a bias, and applies an <b>activation</b> (here ReLU: keep positives, zero out negatives). Signals flow left to right, layer by layer." },
      { name: "Output & loss", text: "The two outputs become probabilities with <b>softmax</b>. The loss (cross-entropy) measures how far they are from the correct answer, class 1." },
      { name: "Backpropagation", text: "The error flows <b>backwards</b> (purple). Using the chain rule, every weight learns how much it contributed to the mistake and in which direction to change. Then the next forward pass is a little better." },
    ],
    phase: byRanges([0, 6, 42, 54]),
    init(S, r) {
      S.L = [3, 5, 5, 2];
      S.W = S.L.slice(1).map((n, l) => Array.from({ length: n }, () => Array.from({ length: S.L[l] }, () => r.normal() * 0.8)));
      S.B = S.L.slice(1).map((n) => Array.from({ length: n }, () => r.normal() * 0.1));
      const x = [S.params.x0, 0.2, 0.6]; S.act = [x];
      for (let l = 0; l < 3; l++) {
        const z = S.W[l].map((row, i) => row.reduce((s, w, j) => s + w * S.act[l][j], S.B[l][i]));
        S.act.push(l < 2 ? z.map((v) => Math.max(0, v)) : z);
      }
      const z = S.act[3], m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), sum = e.reduce((a, b) => a + b);
      S.prob = e.map((v) => v / sum); S.loss = -Math.log(S.prob[1]);
      const all = S.act.flat(), mx = Math.max(...all.map(Math.abs)); S.scale = mx;
      S.pos = S.L.map((n, l) => Array.from({ length: n }, (_, i) => [8 + l * 16, 2 + (i + 0.5) * (18 / n)]));
    },
    readouts(S, k) {
      const shown = k >= 42;
      return [["input", `[${S.params.x0.toFixed(2)}, 0.20, 0.60]`], ["P(class 0)", shown ? S.prob[0].toFixed(3) : "-"], ["P(class 1)", shown ? S.prob[1].toFixed(3) : "-"], ["correct class", "1"], ["loss", shown ? S.loss.toFixed(3) : "-"]];
    },
    render(g, S, k, f) {
      const P = S.pos;
      for (let l = 0; l < 3; l++) for (const a of P[l]) for (const b of P[l + 1]) g.line(a[0] + 2, a[1], b[0] - 2, b[1], ".", 2);
      const fwdLayer = k < 6 ? -1 : k < 42 ? Math.floor((k - 6) / 12) : 3;
      const fwdT = k < 6 || k >= 42 ? 0 : ((k - 6) % 12 + f) / 12;
      if (fwdLayer >= 0 && fwdLayer < 3 && k < 42)
        for (const a of P[fwdLayer]) for (const b of P[fwdLayer + 1]) g.set(lerp(a[0] + 2, b[0] - 2, fwdT), lerp(a[1], b[1], fwdT), "*", 3);
      if (k >= 54) {
        const bl = 2 - Math.min(2, Math.floor((k - 54) / 10)), bt = ((k - 54) % 10 + f) / 10;
        for (const a of P[bl]) for (const b of P[bl + 1]) g.set(lerp(b[0] - 2, a[0] + 2, bt), lerp(b[1], a[1], bt), "*", 4);
      }
      P.forEach((layer, l) => layer.forEach(([x, y], i) => {
        const known = l === 0 || l <= fwdLayer;
        const v = known ? Math.min(1, Math.abs(S.act[l][i]) / S.scale) : 0;
        const c = known ? " .:-=+*#%@"[Math.max(1, Math.round(v * 9))] : " ";
        g.text(x - 1, y, "(" + c + ")", known ? (l === 3 && k >= 42 ? 3 : 1) : 2);
      }));
      ["input", "hidden 1", "hidden 2", "output"].forEach((t, l) => g.text(P[l][0][0] - 3, 21, t, 2));
      if (k >= 42) S.prob.forEach((p, i) => g.text(P[3][i][0] + 3, P[3][i][1], (p * 100).toFixed(0) + "%", 3));
    },
  });

  const KERNELS = [
    ["Sobel-x", [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]],
    ["Sobel-y", [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]],
    ["blur", [[1, 1, 1], [1, 1, 1], [1, 1, 1]]],
    ["sharpen", [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]],
  ];
  R({
    id: "convolution", group: "Deep Learning", title: "Convolution: a 3x3 filter slides over an image",
    link: "11_Algorithm_Atlas/02_Deep_Learning/cnn/", steps: 82, rate: 8,
    params: [{ id: "kern", label: "kernel", min: 0, max: 3, value: 0, fmt: (v) => KERNELS[v][0] }],
    phases: [
      { name: "Slide", text: "The 3&times;3 <b>kernel</b> (bottom left) is laid on a patch of the image (blue). Multiply the 9 pairs of numbers and add them up: that one sum becomes one pixel of the <b>feature map</b> on the right. Then slide one step and repeat." },
      { name: "Feature map: vertical edges", text: "Sobel-x gives big positive values where the image goes dark&rarr;bright left-to-right, big negative values on bright&rarr;dark, and 0 on flat areas: a <b>vertical edge detector</b>. A CNN <i>learns</i> its kernel numbers instead of being given them." },
      { name: "Feature map: horizontal edges", text: "Sobel-y is Sobel-x turned on its side, so it lights up the <b>top and bottom</b> edges and ignores the left and right ones. Same sliding, different numbers, different feature." },
      { name: "Feature map: blur", text: "All nine weights are 1, so each output is the sum of a 3&times;3 patch (divide by 9 for the average). Flat areas give 9 or 0 and edges give values in between: the picture gets <b>smoothed</b>." },
      { name: "Feature map: sharpen", text: "Centre 5, the four neighbours &minus;1: flat areas keep their value (1 or 0) but pixels next to a change are pushed further apart (2, 3 and &minus;1), so edges look <b>sharper</b>." },
    ],
    phase: (S, k) => (k < 70 ? 0 : 1 + S.params.kern),
    init(S) {
      S.h = 9; S.w = 12;
      S.img = Array.from({ length: 9 }, (_, y) => Array.from({ length: 12 }, (_, x) => (x >= 3 && x <= 8 && y >= 2 && y <= 6 ? 1 : 0)));
    },
    compute(S) {
      S.K = KERNELS[S.params.kern][1];
      S.out = Array.from({ length: 7 }, (_, y) => Array.from({ length: 10 }, (_, x) => { let s = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += S.K[i][j] * S.img[y + i][x + j]; return s; }));
    },
    readouts(S, k) {
      const i = Math.min(k, 69), r = Math.floor(i / 10), c = i % 10;
      return [["kernel at row, col", `${r}, ${c}`], ["sum of 9 products", (S.out[r][c] > 0 ? "+" : "") + S.out[r][c]], ["input size", "9 x 12"], ["output size", "7 x 10 (no padding)"]];
    },
    render(g, S, k) {
      const i = Math.min(k, 69), r = Math.floor(i / 10), c = i % 10, X0 = 2, Y0 = 2, OX = 31;
      g.text(X0, 0, "input image (0 dark, 1 bright)", 2); g.text(OX, 0, "feature map (output)", 2);
      for (let y = 0; y < 9; y++) for (let x = 0; x < 12; x++) {
        const inWin = k < 70 && y >= r && y < r + 3 && x >= c && x < c + 3;
        g.text(X0 + x * 2, Y0 + y, S.img[y][x] ? "1" : "0", inWin ? 3 : S.img[y][x] ? 1 : 2);
      }
      for (let y = 0; y < 7; y++) for (let x = 0; x < 10; x++) {
        const idx = y * 10 + x; if (idx > i) continue;
        const v = S.out[y][x], s = v === 0 ? " 0" : (v > 0 ? "+" : "") + v;
        g.text(OX + x * 3, Y0 + 1 + y, s.padStart(2), idx === i && k < 70 ? 3 : v > 0 ? 4 : v < 0 ? 5 : 2);
      }
      g.text(X0, 13, "kernel (" + KERNELS[S.params.kern][0] + ")", 2);
      S.K.forEach((row, y) => g.text(X0, 14 + y, row.map((v) => String(v).padStart(3)).join(""), 3));
      if (k < 70) g.text(OX, 13, `out[${r}][${c}] = ${S.out[r][c]}`, 3);
      g.text(OX, 15, "+ positive", 4); g.text(OX, 16, "- negative", 5); g.text(OX, 17, "0 zero", 2);
    },
  });

  R({
    id: "attention", group: "Deep Learning", title: "Self-attention: each word looks at every word",
    link: "11_Algorithm_Atlas/02_Deep_Learning/transformer/", steps: 72, rate: 6,
    params: [{ id: "sharp", label: "score scale", min: 0.5, max: 8, step: 0.5, value: 3, fmt: (v) => (+v).toFixed(1) }],
    phases: [
      { name: "Scores", text: "Each word is a vector. For the blue word (the <b>query</b>), we take a dot product with every word's vector (the <b>keys</b>): a bigger number means more similar." },
      { name: "Softmax", text: "Softmax turns the scores in a row into weights that are positive and add up to 1. The new vector for the word is the weighted average of all the words' vectors. That is <code>softmax(QK&#7488;/&radic;d)V</code>. Raise the score scale and each word focuses on fewer words; lower it and the weights spread out evenly." },
    ],
    phase(S, k) { return k % 12 < 6 ? 0 : 1; },
    init(S) {
      S.tok = ["the", "cat", "sat", "on", "the", "mat"];
    },
    compute(S) {
      // small hand-made embeddings: [animal/object, function word, action, place]
      const E = { the: [0, 1, 0, 0.1], cat: [1, 0, 0.2, 0.3], sat: [0.2, 0, 1, 0.2], on: [0, 0.8, 0.2, 0.6], mat: [0.8, 0, 0, 0.9] };
      S.X = S.tok.map((t) => E[t]);
      const d = 4;
      S.score = S.X.map((q) => S.X.map((kk) => q.reduce((s, v, i) => s + v * kk[i], 0) / Math.sqrt(d) * S.params.sharp));
      S.wt = S.score.map((row) => { const m = Math.max(...row), e = row.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map((v) => v / s); });
    },
    readouts(S, k) {
      const q = Math.floor(k / 12), row = S.wt[q], best = row.indexOf(Math.max(...row));
      return [["query word", `${S.tok[q]} (#${q + 1})`], ["looks most at", `${S.tok[best]} (#${best + 1})`], ["its weight", row[best].toFixed(2)], ["row sum", row.reduce((a, b) => a + b).toFixed(2)]];
    },
    render(g, S, k) {
      const q = Math.floor(k / 12), soft = k % 12 >= 6, X0 = 10, Y0 = 3, cw = 8;
      S.tok.forEach((t, j) => g.text(X0 + j * cw + 1, Y0 - 2, t, 2));
      S.tok.forEach((t, i) => g.text(1, Y0 + i * 2, t.padStart(5), i === q ? 3 : 2));
      for (let i = 0; i <= q; i++) for (let j = 0; j < 6; j++) {
        const cur = i === q, v = cur && !soft ? S.score[i][j] : S.wt[i][j];
        const shown = cur && !soft ? v.toFixed(2) : v.toFixed(2);
        const vv = cur && !soft ? v / (S.params.sharp * 1.2) : v;
        const bar = " .:-=+*#%@"[Math.max(0, Math.min(9, Math.round(vv * 9)))];
        g.text(X0 + j * cw, Y0 + i * 2, bar + bar + " " + shown.replace(/^0/, ""), cur ? 3 : 2);
      }
      g.text(1, 16, soft ? "row = softmax weights (sum to 1)" : "row = raw dot-product scores", 3);
      g.text(1, 18, "embeddings here are hand-made for clarity, and scaled by " + S.params.sharp + ";", 2);
      g.text(1, 19, "a trained model learns its own", 2);
    },
  });

  R({
    id: "diffusion", group: "Deep Learning", title: "Diffusion: from picture to noise and back",
    link: "11_Algorithm_Atlas/02_Deep_Learning/diffusion/", seed: 2, steps: 100, rate: 10,
    phases: [
      { name: "Add noise", text: "The <b>forward process</b> mixes the picture with random noise, a little more at every step <code>t</code>: <code>x_t = &radic;&#257;_t &middot; picture + &radic;(1&minus;&#257;_t) &middot; noise</code>. At the end only noise is left. This part needs no learning." },
      { name: "Remove noise", text: "The <b>reverse process</b> goes back from pure noise to a picture. A trained network predicts the noise at each step so it can be subtracted. Here we replay the exact formula backwards to show the path; a real model has to <i>learn</i> it, and can then start from brand-new noise to create new images." },
    ],
    phase: byRanges([0, 50]),
    init(S, r) {
      const art = [
        "                        ",
        "    #####    ######     ",
        "   ##   ##     ##       ",
        "   #######     ##       ",
        "   ##   ##     ##       ",
        "   ##   ##   ######     ",
        "                        "];
      S.cols = 48; S.rows = 14;
      S.x0 = Array.from({ length: S.rows }, (_, y) => Array.from({ length: S.cols }, (_, x) => (art[Math.floor(y / 2)][Math.floor(x / 2)] === "#" ? 1 : -1)));
      S.eps = S.x0.map((row) => row.map(() => r.normal()));
    },
    abar(t) { const s = 0.008, T = 50, f = (u) => Math.cos(((u / T + s) / (1 + s)) * Math.PI / 2) ** 2; return f(t) / f(0); },
    tOf: (k) => (k < 50 ? k : 99 - k),
    readouts(S, k) { const t = this.tOf(k), a = this.abar(t); return [["step t", `${t} / 49`], ["picture share", (Math.sqrt(a) * 100).toFixed(0) + "%"], ["noise share", (Math.sqrt(1 - a) * 100).toFixed(0) + "%"]]; },
    render(g, S, k) {
      const t = this.tOf(k), a = this.abar(t), sa = Math.sqrt(a), sn = Math.sqrt(1 - a), X0 = 8, Y0 = 3;
      for (let y = 0; y < S.rows; y++) for (let x = 0; x < S.cols; x++) {
        const v = sa * S.x0[y][x] + sn * S.eps[y][x];
        g.shade(X0 + x, Y0 + y, (v + 0.9) / 2.2, v > 0.6 ? 3 : 1);
      }
      g.text(X0, 1, k < 50 ? "forward: picture -> noise" : "reverse: noise -> picture", k < 50 ? 5 : 3);
      g.text(X0 + 30, 1, "t = " + t, 2);
    },
  });

  // ======================================================== COMPUTER VISION
  R({
    id: "resolution", group: "Computer Vision", title: "Resolution: how many pixels describe the scene",
    link: "04_Computer_Vision/01_Image_Fundamentals/", steps: 60, rate: 3,
    phases: [
      { name: "Few pixels", text: "The same scene sampled with very few pixels. Each pixel can only hold the <b>average</b> brightness of everything inside its square, so details melt together." },
      { name: "More pixels", text: "Doubling the resolution in each direction gives four times as many pixels. Edges sharpen and small objects appear. Models often <b>resize</b> images to a fixed size (like 224&times;224) to save memory, which throws detail away." },
    ],
    phase: (S, k) => (Math.floor(k / 10) % 6 < 3 ? 0 : 1),
    init(S) {
      S.f = (x, y) => { // x 0..1, y 0..1: sun, hill and a small tree
        let v = 0.15 + 0.25 * y;
        if ((x - 0.75) ** 2 + ((y - 0.25) * 0.55) ** 2 < 0.012) v = 1;
        if (y > 0.65 + 0.12 * Math.sin(x * 5)) v = 0.55;
        if (Math.abs(x - 0.25) < 0.015 && y > 0.45 && y < 0.7) v = 0.9;
        if ((x - 0.25) ** 2 + ((y - 0.42) * 0.6) ** 2 < 0.004) v = 0.85;
        return v;
      };
      S.blocks = [12, 6, 4, 2, 1, 1];
    },
    readouts(S, k) { const b = S.blocks[Math.floor(k / 10)]; return [["pixel size", `${b} x ${b} chars`], ["resolution", `${Math.ceil(60 / b)} x ${Math.ceil(20 / b)}`], ["pixels", Math.ceil(60 / b) * Math.ceil(20 / b)]]; },
    render(g, S, k) {
      const b = S.blocks[Math.floor(k / 10)], X0 = 2, Y0 = 1, Wd = 60, Hd = 20;
      for (let by = 0; by < Hd; by += b) for (let bx = 0; bx < Wd; bx += b) {
        let s = 0, n = 0;
        for (let y = by; y < Math.min(Hd, by + b); y++) for (let x = bx; x < Math.min(Wd, bx + b); x++) { s += S.f((x + 0.5) / Wd, (y + 0.5) / Hd); n++; }
        const v = s / n;
        for (let y = by; y < Math.min(Hd, by + b); y++) for (let x = bx; x < Math.min(Wd, bx + b); x++) g.shade(X0 + x, Y0 + y, v, v > 0.8 ? 3 : 1);
      }
    },
  });

  R({
    id: "edge-detection", group: "Computer Vision", title: "Edge detection with the Sobel operator",
    link: "11_Algorithm_Atlas/03_Computer_Vision/edge_detection/", steps: 90, rate: 10,
    params: [{ id: "thr", label: "edge threshold", min: 0.1, max: 0.9, step: 0.05, value: 0.4, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Gradients", text: "Left: the image as brightness. Right: the <b>edge strength</b> at every pixel. Two 3&times;3 Sobel kernels measure how fast brightness changes left-right (<code>Gx</code>) and up-down (<code>Gy</code>). Edge strength is <code>&radic;(Gx&sup2; + Gy&sup2;)</code>; pixels above the threshold are marked <code>#</code>." },
      { name: "Any direction", text: "Because it combines both directions, edges at every angle show up as the square turns. Flat areas, bright or dark, give zero. A low threshold also keeps the weak edges of the grey half-circle; a high one keeps only the strong square. Canny starts from this gradient, then thins and links the edges." },
    ],
    phase: byRanges([0, 45]),
    init(S) { S.w = 28; S.h = 18; },
    img(S, k) {
      const a = (k / 90) * Math.PI / 2, ca = Math.cos(a), sa = Math.sin(a);
      return Array.from({ length: S.h }, (_, y) => Array.from({ length: S.w }, (_, x) => {
        const px = (x - 9) / 2, py = y - 9, rx = ca * px + sa * py, ry = -sa * px + ca * py;
        let v = 0.1; if (Math.abs(rx) < 4.5 && Math.abs(ry) < 4.5) v = 0.9;
        if (((x - 22) / 2) ** 2 + (y - 9) ** 2 < 9 && x > 17) v = 0.5;
        return v;
      }));
    },
    mag(S, k) {
      const I = this.img(S, k);
      return I.map((row, y) => row.map((_, x) => {
        if (x === 0 || y === 0 || x === S.w - 1 || y === S.h - 1) return 0;
        const p = (dy, dx) => I[y + dy][x + dx];
        const gx = -p(-1, -1) - 2 * p(0, -1) - p(1, -1) + p(-1, 1) + 2 * p(0, 1) + p(1, 1);
        const gy = -p(-1, -1) - 2 * p(-1, 0) - p(-1, 1) + p(1, -1) + 2 * p(1, 0) + p(1, 1);
        return Math.hypot(gx, gy) / 3.2;
      }));
    },
    readouts(S, k) {
      const n = this.mag(S, k).flat().filter((m) => m > S.params.thr).length;
      return [["rotation", Math.round(k / 90 * 90) + "°"], ["kernel Gx", "[-1 0 1; -2 0 2; -1 0 1]"], ["kernel Gy", "Gx turned 90°"], ["edge pixels (#)", n]];
    },
    render(g, S, k) {
      const I = this.img(S, k), M = this.mag(S, k), X0 = 2, OX = 34, Y0 = 2;
      g.text(X0, 0, "image", 2); g.text(OX, 0, "edges: # above threshold", 2);
      for (let y = 0; y < S.h; y++) for (let x = 0; x < S.w; x++) {
        g.shade(X0 + x, Y0 + y, I[y][x], 1);
        const m = M[y][x];
        if (m > S.params.thr) g.set(OX + x, Y0 + y, "#", 3); else g.shade(OX + x, Y0 + y, m, 2);
      }
    },
  });

  R({
    id: "iou-detection", group: "Computer Vision", title: "Object detection: boxes and IoU",
    link: "11_Algorithm_Atlas/03_Computer_Vision/object_detection/", steps: 96, rate: 8,
    params: [{ id: "thr", label: "IoU needed", min: 0.3, max: 0.9, step: 0.05, value: 0.5, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Hit", text: "The dashed box is the <b>ground truth</b> (where the object really is). The solid box is the model's <b>prediction</b>. <b>IoU</b> = overlap area &divide; combined area. Here IoU is at least the threshold (0.5 is the usual choice), so it counts as a correct detection." },
      { name: "Miss", text: "The prediction drifted: the overlap is now too small (IoU below the threshold), so this counts as a <b>false positive</b> and the object as <b>missed</b>. Detection metrics like mAP are built from exactly these IoU decisions; a stricter threshold (e.g. 0.75) demands tighter boxes. (The prediction here is simulated with a wobble.)" },
    ],
    phase(S, k) { return this.iou(this.boxes(k)) >= S.params.thr ? 0 : 1; },
    boxes(k) {
      const t = k / 96 * Math.PI * 2;
      const gt = [10 + 6 * Math.sin(t), 5, 22, 10];
      const pr = [gt[0] + 7 * Math.sin(t * 2), gt[1] + 3 * Math.sin(t * 3 + 1), 22 + 4 * Math.sin(t * 2 + 2), 10 + 2 * Math.cos(t * 2)];
      return [gt, pr];
    },
    iou([a, b]) {
      const ix = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
      const I = ix * iy; return I / (a[2] * a[3] + b[2] * b[3] - I);
    },
    init() { },
    readouts(S, k) {
      const [a, b] = this.boxes(k), ix = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
      const I = ix * iy, U = a[2] * a[3] + b[2] * b[3] - I;
      return [["overlap area", I.toFixed(0)], ["union area", U.toFixed(0)], ["IoU", (I / U).toFixed(2)], ["counts as", I / U >= S.params.thr ? "correct (TP)" : "wrong (FP)"]];
    },
    render(g, S, k) {
      const [a, b] = this.boxes(k), v = this.iou([a, b]), ok = v >= S.params.thr;
      // the object: a simple car drawn in ink
      const ox = Math.round(a[0]) + 3, oy = Math.round(a[1]) + 3;
      ["     ______", "  __/  |   \\__", " |  _      _  |", " '-(_)----(_)-'"].forEach((s, i) => g.text(ox, oy + i, s, 1));
      const ix0 = Math.max(a[0], b[0]), iy0 = Math.max(a[1], b[1]), ix1 = Math.min(a[0] + a[2], b[0] + b[2]), iy1 = Math.min(a[1] + a[3], b[1] + b[3]);
      for (let y = Math.ceil(iy0); y < iy1; y++) for (let x = Math.ceil(ix0); x < ix1; x++) if (g.c[y * 64 + x] === " " && (x + y) % 2) g.set(x, y, ".", ok ? 3 : 5);
      g.box(a[0], a[1], a[2], a[3], 2, true);
      g.box(b[0], b[1], b[2], b[3], ok ? 3 : 5);
      g.text(Math.round(b[0]), Math.round(b[1]) - 1, `car  IoU ${v.toFixed(2)}`, ok ? 3 : 5);
      g.text(44, 18, "- - ground truth", 2); g.text(44, 19, "--- prediction", ok ? 3 : 5); g.text(44, 20, "... overlap", 2);
    },
  });

  R({
    id: "segmentation-dice", group: "Computer Vision", title: "Segmentation: a label for every pixel",
    link: "11_Algorithm_Atlas/03_Computer_Vision/segmentation/", steps: 80, rate: 8,
    params: [{ id: "cut", label: "model's mask threshold", min: 0.7, max: 2, step: 0.05, value: 1.15, fmt: (v) => (+v).toFixed(2) }],
    phases: [
      { name: "Compare masks", text: "Segmentation gives every pixel a label: object or background. On the right, the model's mask is compared with the true mask pixel by pixel. <code>#</code> correct object pixels (TP), <code>+</code> wrongly added (FP), <code>-</code> missed (FN)." },
      { name: "Score", text: "<b>IoU</b> = TP &divide; (TP + FP + FN). <b>Dice</b> = 2TP &divide; (2TP + FP + FN). Dice is always at least as large as IoU. Medical imaging papers usually report Dice. Raise the model's mask threshold and its mask shrinks: fewer <code>+</code> (FP), more <code>-</code> (FN). (The predicted mask here is simulated as a slightly shifted, smoothed copy.)" },
    ],
    phase: byRanges([0, 40]),
    init(S) { S.w = 28; S.h = 18; },
    field(k, x, y, shift) {
      const t = k / 80 * Math.PI * 2, c1 = [10 + 4 * Math.cos(t), 8 + 2 * Math.sin(t)], c2 = [18 - 3 * Math.cos(t), 10 - 2 * Math.sin(t * 2)];
      const d = (c) => 6 / (((x - c[0] - shift) / 2) ** 2 + (y - c[1]) ** 2 + 0.5);
      return d(c1) + d(c2);
    },
    masks(S, k) {
      const gt = [], pr = [];
      for (let y = 0; y < S.h; y++) for (let x = 0; x < S.w; x++) { gt.push(this.field(k, x, y, 0) > 1); pr.push(this.field(k, x, y, 1.6 * Math.sin(k / 13)) > S.params.cut); }
      return [gt, pr];
    },
    readouts(S, k) {
      const [gt, pr] = this.masks(S, k); let TP = 0, FP = 0, FN = 0;
      gt.forEach((v, i) => { if (v && pr[i]) TP++; else if (pr[i]) FP++; else if (v) FN++; });
      return [["TP / FP / FN", `${TP} / ${FP} / ${FN}`], ["IoU", (TP / (TP + FP + FN)).toFixed(2)], ["Dice", (2 * TP / (2 * TP + FP + FN)).toFixed(2)]];
    },
    render(g, S, k) {
      const [gt, pr] = this.masks(S, k), X0 = 2, OX = 34, Y0 = 2;
      g.text(X0, 0, "image", 2); g.text(OX, 0, "predicted vs true mask", 2);
      for (let y = 0; y < S.h; y++) for (let x = 0; x < S.w; x++) {
        const i = y * S.w + x, v = Math.min(1, this.field(k, x, y, 0) / 2.2);
        g.shade(X0 + x, Y0 + y, v, 1);
        if (gt[i] && pr[i]) g.set(OX + x, Y0 + y, "#", 3);
        else if (pr[i]) g.set(OX + x, Y0 + y, "+", 4);
        else if (gt[i]) g.set(OX + x, Y0 + y, "-", 5);
        else if ((x + y) % 4 === 0) g.set(OX + x, Y0 + y, ".", 2);
      }
    },
  });

  R({
    id: "vit-patches", group: "Computer Vision", title: "Vision Transformer: an image becomes tokens",
    link: "11_Algorithm_Atlas/03_Computer_Vision/vision_transformer/", steps: 110, rate: 8,
    phases: [
      { name: "Image", text: "A Vision Transformer cannot read a grid of pixels directly. It first treats the image like a sentence." },
      { name: "Cut into patches", text: "The image is cut into equal squares called <b>patches</b> (real ViTs use 16&times;16 pixels: a 224&times;224 image gives 14&times;14 = 196 patches). Here we use 12." },
      { name: "Number them", text: "Patches are read in order, row by row. Each one will be flattened into a list of numbers and multiplied by a learned matrix: the <b>patch embedding</b>." },
      { name: "Tokens", text: "The patches become a sequence of tokens, plus an extra learnable <code>[CLS]</code> token whose final value is used for classification. A <b>position embedding</b> is added to each token so the model knows where it came from. Then self-attention runs over the sequence." },
    ],
    phase: byRanges([0, 12, 32, 46]),
    init(S) {
      S.pw = 8; S.ph = 4; S.nx = 4; S.ny = 3;
      S.f = (x, y) => { // x 0..31, y 0..11: a cat face
        const cx = (x - 16) / 2, cy = y - 6.5;
        let v = 0;
        if (cx * cx / 30 + cy * cy / 26 < 1) v = 0.45;
        if (Math.abs(cx + 4) < 2 && cy < -3 && cy > -6 - Math.abs(cx + 4) * -1) v = 0.45;
        if ((y <= 2) && (Math.abs(cx + 3.5) < 1.6 || Math.abs(cx - 3.5) < 1.6)) v = 0.45;
        if ((Math.abs(cx + 2) < 0.8 || Math.abs(cx - 2) < 0.8) && Math.abs(cy + 1) < 0.6) v = 1;
        if (Math.abs(cx) < 0.6 && Math.abs(cy - 1) < 0.6) v = 0.9;
        if (Math.abs(cy - 2.5) < 0.5 && Math.abs(cx) < 2.2) v = 0.8;
        return v;
      };
    },
    readouts(S, k) {
      const shown = k < 46 ? 0 : Math.min(12, Math.floor((k - 46) / 4));
      return [["image", "32 x 12 chars"], ["patch", "8 x 4"], ["patches", "4 x 3 = 12"], ["tokens so far", k < 46 ? "-" : `[CLS] + ${shown}`]];
    },
    render(g, S, k, f) {
      const gap = k < 12 ? 0 : Math.min(2, (k - 12 + f) / 8), X0 = 14, Y0 = 1;
      const cur = k < 46 ? -1 : Math.min(11, Math.floor((k - 46) / 4));
      for (let py = 0; py < S.ny; py++) for (let px = 0; px < S.nx; px++) {
        const idx = py * S.nx + px, ox = X0 + px * (S.pw + gap * 2), oy = Y0 + py * (S.ph + gap);
        for (let y = 0; y < S.ph; y++) for (let x = 0; x < S.pw; x++) {
          const v = S.f(px * S.pw + x, py * S.ph + y);
          g.shade(ox + x, oy + y, v || 0.12, idx === cur ? 3 : v ? 1 : 2);
        }
        if (k >= 32) g.text(ox, oy, String(idx + 1), idx === cur ? 3 : 4);
      }
      if (k >= 46) {
        const n = Math.min(12, Math.floor((k - 46) / 4) + 1);
        g.text(2, 18, "[CLS]", 4);
        for (let i = 0; i < n; i++) g.text(8 + i * 4, 18, ("p" + (i + 1)).padEnd(3), i === cur ? 3 : 1);
        if (k >= 96) { g.text(2, 19, "+pos ", 5); for (let i = 0; i < 12; i++) g.text(8 + i * 4, 19, "+", 5); }
        g.text(2, 20, "sequence of 13 tokens -> Transformer encoder", 2);
      }
    },
  });
})();
