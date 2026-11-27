/* ASCII explainer engine.
 *
 * Every visual is driven by ONE number, the driver d (0 <= d < scene.steps).
 * Play, step, scrub and speed only ever change d, so any moment can be
 * revisited exactly. Scenes pre-compute their algorithm in init() with a seeded
 * random generator, then render(g, S, k, f) draws step k (f = 0..1 progress
 * towards step k+1, for smooth motion).
 *
 * Scene fields (see ascii-scenes.js):
 *   id, title, group, link, steps, rate (steps per second at 1x),
 *   phases: [{name, text}], phase(S, k) -> index into phases,
 *   readouts(S, k) -> [[label, value], ...],
 *   init(S, rng), render(g, S, k, f)
 * SVG scenes (svg: true, optional size: [W, H], default 640 x 360) use
 *   draw(V, S, k, f) instead of render; V is a VIZ.Ctx (viz-kit.js) and
 *   pointer() receives viewBox coordinates instead of grid cells.
 * Optional, for hands-on scenes:
 *   params: [{id, label, min, max, step, value, fmt}]  -> sliders; S.params[id]
 *   compute(S)        re-runs the algorithm after a slider or pointer change
 *                     (if absent, init is re-run with the same seed)
 *   pointer(S, gx, gy, type) type = "down" | "drag" | "hover" | "up";
 *                     return "compute" to re-run the algorithm, true to redraw
 *   hint: short text shown next to the controls ("Click to move the point")
 *
 * Markup:
 *   <div class="ink-figure" data-scene="id"></div>   compact card (status line)
 *   <div class="ink-sheet"  data-scene="id"></div>   full explainer sheet
 *   <div class="ink-sheet" data-scene-from-hash></div> scene chosen by URL hash
 */
(function () {
  "use strict";
  const SHADES = " .:-=+*#%@";
  const PAL = {
    light: ["", "#2b2b2b", "#b0b0b0", "#1677ff", "#a855f7", "#e8590c"],
    dark: ["", "#dedede", "#5c5c5c", "#4c9bff", "#c084fc", "#ff8a4c"],
  };
  const COLS = 64, ROWS = 22;

  class Grid {
    constructor(w, h) { this.w = w; this.h = h; this.c = new Array(w * h).fill(" "); this.k = new Uint8Array(w * h); }
    clear() { this.c.fill(" "); this.k.fill(0); }
    set(x, y, ch, ink = 1) {
      x = Math.round(x); y = Math.round(y);
      if (x < 0 || y < 0 || x >= this.w || y >= this.h) return;
      this.c[y * this.w + x] = ch; this.k[y * this.w + x] = ink;
    }
    text(x, y, s, ink = 1) { s = String(s); for (let i = 0; i < s.length; i++) this.set(x + i, y, s[i], ink); }
    center(y, s, ink = 1) { this.text(Math.floor((this.w - String(s).length) / 2), y, s, ink); }
    line(x0, y0, x1, y1, ch, ink = 1) {
      x0 = Math.round(x0); y0 = Math.round(y0); x1 = Math.round(x1); y1 = Math.round(y1);
      const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
      let err = dx + dy;
      for (let n = 0; n < 400; n++) {
        this.set(x0, y0, ch, ink);
        if (x0 === x1 && y0 === y1) break;
        const e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
      }
    }
    box(x, y, w, h, ink = 1, dashed = false) {
      x = Math.round(x); y = Math.round(y); w = Math.round(w); h = Math.round(h);
      if (w < 2 || h < 2) return;
      for (let i = 1; i < w - 1; i++) { const c = dashed && i % 2 ? " " : "-"; this.set(x + i, y, c, ink); this.set(x + i, y + h - 1, c, ink); }
      for (let j = 1; j < h - 1; j++) { const c = dashed && j % 2 ? " " : "|"; this.set(x, y + j, c, ink); this.set(x + w - 1, y + j, c, ink); }
      ["+", "+", "+", "+"].forEach((c, i) => this.set(x + (i % 2) * (w - 1), y + (i > 1) * (h - 1), c, ink));
    }
    shade(x, y, v, ink = 1) {
      v = Math.max(0, Math.min(1, v));
      const ch = SHADES[Math.round(v * (SHADES.length - 1))];
      if (ch !== " ") this.set(x, y, ch, ink);
    }
  }

  function rng(seed) {
    let a = seed >>> 0;
    const r = () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    r.normal = () => { let u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    r.int = (n) => Math.floor(r() * n);
    return r;
  }

  const scenes = {}, order = [];
  function register(s) { scenes[s.id] = s; order.push(s.id); }
  const reduced = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const isDark = () => document.body && document.body.getAttribute("data-md-color-scheme") === "slate";
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

  // ---------------------------------------------------------------- player
  class Player {
    constructor(host, scene, mode) {
      this.host = host; this.scene = scene; this.mode = mode;
      this.g = new Grid(COLS, ROWS);
      this.S = this.fresh();
      this.d = 0; this.speed = 1; this.playing = !reduced; this.visible = true; this.lastPhase = -1;
      this.build();
      new ResizeObserver(() => this.resize()).observe(this.stage);
      new IntersectionObserver((es) => { this.visible = es[0].isIntersecting; }, { rootMargin: "120px" }).observe(host);
      this.resize();
      Player.all.push(this);
    }
    get k() { return Math.floor(this.d); }
    fresh(params) {
      const s = this.scene, S = { params: {} };
      (s.params || []).forEach((p) => { S.params[p.id] = params ? params[p.id] : p.value; });
      s.init(S, rng(s.seed || 7));
      if (s.compute) s.compute(S);
      return S;
    }
    recompute(full) {
      const s = this.scene;
      if (full || !s.compute) this.S = this.fresh(this.S.params); else s.compute(this.S);
      this.d = Math.min(this.d, s.steps - 1);
      if (this.segs) this.buildSegs();
      this.lastPhase = -1; this.render();
    }
    buildSegs() {
      const s = this.scene; let prev = -1, start = 0; const segList = [];
      for (let k = 0; k <= s.steps; k++) {
        const p = k < s.steps ? s.phase(this.S, k) : -2;
        if (p !== prev) { if (prev >= 0) segList.push([prev, start, k]); prev = p; start = k; }
      }
      this.segs.innerHTML = "";
      segList.forEach(([p, a, b]) => {
        const seg = el("span", "ink-seg p" + (p % 4), `<i>${s.phases[p].name}</i>`);
        seg.style.width = (100 * (b - a) / s.steps) + "%";
        this.segs.append(seg);
      });
      this.segList = segList;
      if (this.range) this.range.max = s.steps - 1;
    }
    buildControls() {
      const s = this.scene;
      if (!s.params && !s.pointer) return null;
      const box = el("div", "ink-controls"); this.ctl = {};
      (s.params || []).forEach((p) => {
        const lab = el("label", "ink-param");
        const fmt = p.fmt || ((v) => v);
        const out = el("output", "", String(fmt(this.S.params[p.id])));
        const inp = el("input");
        Object.assign(inp, { type: "range", min: p.min, max: p.max, step: p.step || 1, value: this.S.params[p.id] });
        inp.setAttribute("aria-label", p.label);
        inp.oninput = () => { this.S.params[p.id] = +inp.value; out.textContent = String(fmt(+inp.value)); this.recompute(p.reinit); };
        lab.append(el("span", "", p.label), inp, out);
        box.append(lab);
        this.ctl[p.id] = [inp, out];
      });
      const reset = el("button", "ink-btn", "Reset");
      reset.title = "Reset the data and the sliders";
      reset.onclick = () => { this.S = this.fresh(); (s.params || []).forEach((p) => { const [i, o] = this.ctl[p.id]; i.value = p.value; o.textContent = String((p.fmt || ((v) => v))(p.value)); }); this.d = 0; this.recompute(false); };
      box.append(reset);
      if (s.hint) box.append(el("span", "ink-hint", s.hint));
      return box;
    }
    bindPointer() {
      const s = this.scene; if (!s.pointer) return;
      const c = this.svgEl || this.canvas; let down = false;
      c.style.cursor = "crosshair"; c.style.touchAction = "none";
      const at = this.svgEl
        ? (e) => { const pt = this.svgEl.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY; const q = pt.matrixTransform(this.svgEl.getScreenCTM().inverse()); return [q.x, q.y]; }
        : (e) => { const r = c.getBoundingClientRect(); return [Math.floor((e.clientX - r.left) / this.cw), Math.floor((e.clientY - r.top) / this.lh)]; };
      const send = (e, type) => {
        const [gx, gy] = at(e), r = s.pointer(this.S, gx, gy, type);
        if (r === "compute") this.recompute(false); else if (r) this.render();
      };
      c.addEventListener("pointerdown", (e) => { down = true; c.setPointerCapture(e.pointerId); this.pause(); send(e, "down"); });
      c.addEventListener("pointermove", (e) => send(e, down ? "drag" : "hover"));
      c.addEventListener("pointerup", (e) => { down = false; send(e, "up"); });
    }
    build() {
      const s = this.scene, h = this.host;
      h.innerHTML = "";
      if (this.mode === "figure") {
        this.stage = el("div", "ink-stage");
        this.status = el("div", "ink-status");
        h.append(this.stage, this.status);
      } else {
        const head = el("div", "ink-head",
          `<span class="ink-group">${s.group}</span><h2 class="ink-title">${s.title}</h2>`);
        const body = el("div", "ink-body");
        this.stage = el("div", "ink-stage");
        const panel = el("aside", "ink-panel");
        this.chip = el("div", "ink-chip");
        this.pname = el("h3", "ink-pname");
        this.ptext = el("p", "ink-ptext");
        this.reads = el("dl", "ink-reads");
        panel.append(this.chip, this.pname, this.ptext, this.reads);
        body.append(this.stage, panel);
        const tr = el("div", "ink-transport");
        const btn = (label, title, fn) => { const b = el("button", "ink-btn", label); b.title = title; b.setAttribute("aria-label", title); b.onclick = fn; tr.append(b); return b; };
        btn("|&lt;", "Restart", () => { this.d = 0; this.render(); });
        btn("&lt;", "Step back", () => { this.pause(); this.d = Math.max(0, this.k - 1); this.render(); });
        this.playBtn = btn("", "Play / pause", () => { this.playing ? this.pause() : this.play(); });
        btn("&gt;", "Step forward", () => { this.pause(); this.d = Math.min(s.steps - 1, this.k + 1); this.render(); });
        btn("&gt;|", "Jump to next phase", () => { this.pause(); this.nextPhase(); });
        const sp = el("div", "ink-speed");
        [0.25, 0.5, 1, 2].forEach((v) => {
          const b = el("button", "ink-btn ink-sp" + (v === 1 ? " on" : ""), v + "x");
          b.onclick = () => { this.speed = v; sp.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); };
          sp.append(b);
        });
        tr.append(sp);
        // timeline: coloured phase segments + scrubber
        const tl = el("div", "ink-timeline");
        this.segs = el("div", "ink-segs");
        this.buildSegs();
        this.range = el("input", "ink-range");
        Object.assign(this.range, { type: "range", min: 0, max: s.steps - 1, step: 1, value: 0 });
        this.range.setAttribute("aria-label", "Scrub through the animation");
        this.range.oninput = () => { this.pause(); this.d = +this.range.value; this.render(); };
        tl.append(this.segs, this.range);
        const foot = el("div", "ink-foot",
          `<span>Sheet: ${s.id}</span><span>Driver: step k of ${s.steps}</span>` +
          (s.link ? `<a href="${Player.base}${s.link}">Open the lesson &rarr;</a>` : `<span>Lesson coming soon</span>`));
        const ctl = this.buildControls();
        h.append(head, body, tr, ...(ctl ? [ctl] : []), tl, foot);
        document.addEventListener("keydown", (e) => {
          if (!this.visible || /input|textarea/i.test(document.activeElement.tagName)) return;
          if (e.key === " ") { e.preventDefault(); this.playing ? this.pause() : this.play(); }
          if (e.key === "ArrowRight") { this.pause(); this.d = Math.min(s.steps - 1, this.k + 1); this.render(); }
          if (e.key === "ArrowLeft") { this.pause(); this.d = Math.max(0, this.k - 1); this.render(); }
        });
        this.updatePlay();
      }
      if (s.svg) {
        const [W, H] = s.size || [640, 360];
        this.svgEl = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        this.svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
        this.svgEl.setAttribute("class", "viz");
        this.svgEl.setAttribute("role", "img");
        this.svgEl.setAttribute("aria-label", s.title);
        this.stage.append(this.svgEl);
        this.V = new window.VIZ.Ctx(this.svgEl, W, H);
      } else {
        this.canvas = el("canvas");
        this.canvas.setAttribute("role", "img");
        this.canvas.setAttribute("aria-label", s.title);
        this.stage.append(this.canvas);
      }
      this.bindPointer();
    }
    nextPhase() {
      const p = this.scene.phase(this.S, this.k);
      const seg = this.segList.find(([q, a]) => a > this.k && q !== p);
      this.d = seg ? seg[1] : 0; this.render();
    }
    play() { this.playing = true; this.updatePlay(); }
    pause() { this.playing = false; this.updatePlay(); }
    updatePlay() { if (this.playBtn) { this.playBtn.innerHTML = this.playing ? "||" : "&#9654;"; this.playBtn.classList.toggle("on", this.playing); } }
    resize() {
      if (this.svgEl) { this.render(); return; }
      const dpr = window.devicePixelRatio || 1, W = this.stage.clientWidth || 320;
      const ctx = this.canvas.getContext("2d");
      ctx.font = "100px 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace";
      const ratio = ctx.measureText("M").width / 100;
      this.fs = W / (COLS * ratio); this.cw = this.fs * ratio; this.lh = this.fs * 1.2;
      const H = this.lh * ROWS;
      this.canvas.width = Math.round(W * dpr); this.canvas.height = Math.round(H * dpr);
      this.canvas.style.height = H + "px";
      this.ctx = ctx; this.dpr = dpr;
      this.render();
    }
    tick(dt) {
      if (!this.visible || !this.playing || this.host.dataset.off) return;
      this.d += dt * (this.scene.rate || 8) * this.speed;
      if (this.d >= this.scene.steps) this.d = 0;
      this.acc = (this.acc || 0) + dt;
      if (this.acc < 1 / 24) return; // draw at most 24 times a second
      this.acc = 0;
      this.render();
    }
    render() {
      const s = this.scene, k = Math.min(this.k, s.steps - 1), f = this.d - Math.floor(this.d);
      if (this.V) { this.V.clear(); s.draw(this.V, this.S, k, f); }
      else { this.g.clear(); s.render(this.g, this.S, k, f); this.paint(); }
      const pi = s.phase(this.S, k), ph = s.phases[pi];
      if (this.mode === "figure") {
        if (pi === this.lastPhase) return;
        this.lastPhase = pi;
        this.status.innerHTML = `<b>${ph.name}</b><span>${s.title}</span><a href="${Player.base}visuals/explainer/#${s.id}">Step through &rarr;</a>`;
        return;
      }
      this.range.value = k;
      if (pi !== this.lastPhase) {
        this.chip.textContent = `Phase ${pi + 1} of ${s.phases.length}`;
        this.chip.className = "ink-chip p" + (pi % 4);
        this.pname.textContent = ph.name;
        this.ptext.innerHTML = ph.text;
        this.lastPhase = pi;
      }
      this.reads.innerHTML = (s.readouts ? s.readouts(this.S, k) : []).map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join("");
    }
    paint() {
      const { ctx, g, dpr } = this; if (!ctx) return;
      const pal = isDark() ? PAL.dark : PAL.light;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      ctx.font = this.fs + "px 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace";
      ctx.textBaseline = "top";
      for (let y = 0; y < g.h; y++) for (let x = 0; x < g.w; x++) {
        const i = y * g.w + x, ch = g.c[i];
        if (ch === " ") continue;
        ctx.fillStyle = pal[g.k[i]] || pal[1];
        ctx.fillText(ch, x * this.cw, y * this.lh);
      }
    }
  }
  Player.all = [];
  Player.base = "";

  let lastT = 0;
  function loop(ts) {
    const dt = lastT ? Math.min(0.1, (ts - lastT) / 1000) : 0; lastT = ts;
    for (const p of Player.all) p.tick(dt);
    requestAnimationFrame(loop);
  }

  function mount(root = document) {
    root.querySelectorAll("[data-scene],[data-scene-from-hash]").forEach((h) => {
      if (h.dataset.mounted) return;
      let id = h.dataset.scene;
      if (h.hasAttribute("data-scene-from-hash")) id = (location.hash || "").slice(1) || order[0];
      const s = scenes[id];
      if (!s) { h.innerHTML = `<p>Unknown visual: ${id}</p>`; return; }
      h.dataset.mounted = "1";
      const p = new Player(h, s, h.classList.contains("ink-figure") ? "figure" : "sheet");
      h._player = p;
      if (reduced) { p.d = Math.floor(s.steps * 0.6); p.render(); }
    });
  }

  // --------------------------------------------------- page ASCII background
  function background() {
    if (document.querySelector("canvas.ascii-bg")) return;
    const c = document.createElement("canvas");
    c.className = "ascii-bg"; c.setAttribute("aria-hidden", "true");
    document.body.prepend(c);
    const ctx = c.getContext("2d"), chars = " .·:-=+*";
    let W, H, cols, rows, cw, lh = 16, dpr;
    const mouse = { x: -1e4, y: -1e4 };
    addEventListener("pointermove", (e) => { mouse.x = e.clientX; mouse.y = e.clientY; }, { passive: true });
    function size() {
      dpr = devicePixelRatio || 1; W = innerWidth; H = innerHeight;
      c.width = W * dpr; c.height = H * dpr;
      ctx.font = "13px 'JetBrains Mono', ui-monospace, monospace";
      cw = ctx.measureText("M").width; cols = Math.ceil(W / cw); rows = Math.ceil(H / lh);
    }
    size(); addEventListener("resize", size);
    let t = 0, prev = 0, acc = 0;
    function draw(ts) {
      const dt = prev ? Math.min(0.1, (ts - prev) / 1000) : 0.06; prev = ts; acc += dt;
      if (acc >= 1 / 18 || t === 0) {
        t += acc; acc = 0;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
        ctx.font = "13px 'JetBrains Mono', ui-monospace, monospace"; ctx.textBaseline = "top";
        const dark = isDark(), base = dark ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.11)", hot = dark ? "rgba(76,155,255,0.6)" : "rgba(22,119,255,0.5)";
        for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
          let v = Math.sin(x * 0.09 + t * 0.5) + Math.sin(y * 0.19 - t * 0.35) + Math.sin((x + y) * 0.045 + t * 0.25);
          v = (v + 3) / 6;
          const px = x * cw, py = y * lh, d = Math.hypot(px - mouse.x, py - mouse.y);
          const boost = d < 170 ? (1 - d / 170) * 0.6 * (0.5 + 0.5 * Math.sin(d * 0.07 - t * 5)) : 0;
          const val = Math.max(0, Math.min(0.999, v * 0.6 - 0.12 + boost));
          const ch = chars[Math.floor(val * chars.length)];
          if (ch === " ") continue;
          ctx.fillStyle = boost > 0.06 ? hot : base;
          ctx.fillText(ch, px, py);
        }
      }
      if (!reduced) requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
  }

  window.ASCII = { register, scenes, order, mount, Grid, rng, background, Player };

  document.addEventListener("DOMContentLoaded", () => {
    const b = document.querySelector('meta[name="site-root"]');
    Player.base = b ? b.content : "";
    background(); mount(); requestAnimationFrame(loop);
  });
})();
