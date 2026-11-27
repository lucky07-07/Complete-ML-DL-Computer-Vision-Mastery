/* Site behaviour: home corridor, help card, gallery, revision app, progress. */
(function () {
  "use strict";
  const A = () => window.ASCII;
  const root = () => (document.querySelector('meta[name="site-root"]') || {}).content || "";
  const store = {
    get(k, d) { try { return JSON.parse(localStorage.getItem("mlm." + k)) ?? d; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem("mlm." + k, JSON.stringify(v)); } catch (e) { /* private mode */ } },
  };
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const typeset = (el) => window.MathJax && MathJax.typesetPromise && MathJax.typesetPromise([el]).catch(() => { });

  // ------------------------------------------------------------ pill nav
  function pillNav() {
    const path = location.pathname.replace(/\/+$/, "/");
    document.querySelectorAll(".pill-nav a").forEach((a) => {
      const href = new URL(a.getAttribute("href"), location.href).pathname.replace(/\/+$/, "/");
      const home = a.dataset.k === "home";
      if ((home && path === href) || (!home && path.startsWith(href))) a.classList.add("on");
    });
    const card = $(".help-card"), open = () => { card.hidden = false; }, close = () => { card.hidden = true; store.set("helpSeen", 1); };
    $(".pill-help").onclick = () => (card.hidden ? open() : close());
    $(".help-ok").onclick = close;
    if (document.body.classList.contains("is-home") && !store.get("helpSeen", 0)) setTimeout(open, 1200);
  }

  // ------------------------------------------------------------ corridor
  function corridor() {
    const host = $("#corridor"); if (!host) return;
    document.body.classList.add("is-home");
    const ids = A().order.filter((id) => !A().scenes[id].svg || A().scenes[id].featured), frames = [];
    ids.forEach((id, i) => {
      const s = A().scenes[id];
      const fr = document.createElement("div");
      fr.className = "cframe";
      fr.innerHTML = `<span class="sel-label">${esc(s.group)}</span><div class="ink-figure" data-scene="${id}"></div><span class="sel-size">${esc(s.title)}</span>`;
      fr.onclick = (e) => {
        if (e.target.closest("a")) return;
        if (Math.round(target) === i) location.href = root() + "visuals/explainer/#" + id;
        else target = i;
      };
      host.appendChild(fr); frames.push(fr);
    });
    A().mount(host);
    let focus = 0, target = 0;
    const clampT = (v) => Math.max(0, Math.min(ids.length - 1, v));
    host.addEventListener("wheel", (e) => {
      const d = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
      if (Math.abs(d) < 2) return;
      e.preventDefault(); target = clampT(target + d / 260);
    }, { passive: false });
    host.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") { target = clampT(Math.round(target) + 1); e.preventDefault(); }
      if (e.key === "ArrowLeft") { target = clampT(Math.round(target) - 1); e.preventDefault(); }
      if (e.key === "Enter") location.href = root() + "visuals/explainer/#" + ids[Math.round(target)];
    });
    let drag = null;
    host.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, t: target, moved: false }; });
    addEventListener("pointermove", (e) => { if (!drag) return; const dx = e.clientX - drag.x; if (Math.abs(dx) > 5) drag.moved = true; target = clampT(drag.t - dx / 240); });
    addEventListener("pointerup", () => { if (drag && drag.moved) { target = Math.round(target); host.addEventListener("click", (ev) => ev.stopPropagation(), { capture: true, once: true }); } drag = null; });
    let idle = 0;
    const gT = $("#corr-title"), gG = $("#corr-group");
    function step() {
      if (!drag) { idle++; if (idle > 6 && Math.abs(target - Math.round(target)) > 0.001) target += (Math.round(target) - target) * 0.15; }
      focus += (target - focus) * 0.12;
      const mobile = innerWidth < 760, gap = mobile ? 250 : 360, far = mobile ? 120 : 190;
      frames.forEach((fr, i) => {
        const o = i - focus, a = Math.abs(o), s = Math.sign(o);
        const x = s * (a < 1 ? a * gap : gap + (a - 1) * far);
        const ry = -s * Math.min(a, 1) * 48, z = -Math.min(a, 1) * 160 - Math.max(0, a - 1) * 40;
        fr.style.transform = `translateX(${x}px) translateZ(${z}px) rotateY(${ry}deg)`;
        fr.style.zIndex = String(100 - Math.round(a * 10));
        fr.style.opacity = a > 4.5 ? "0" : String(1 - Math.max(0, a - 2.5) * 0.4);
        fr.classList.toggle("front", a < 0.5);
        const off = a > 4.5; if (off) fr.firstElementChild.nextElementSibling.dataset.off = "1"; else delete fr.firstElementChild.nextElementSibling.dataset.off;
      });
      const s = A().scenes[ids[Math.round(focus)]];
      if (s && gT.textContent !== s.title) { gT.textContent = s.title; gG.textContent = s.group; }
      requestAnimationFrame(step);
    }
    host.addEventListener("wheel", () => { idle = 0; }, { passive: true });
    requestAnimationFrame(step);

    // phase cards: progress meters saved by the Progress page
    const sums = store.get("progressSummary", {});
    document.querySelectorAll(".phase-card").forEach((c) => {
      const v = sums[c.dataset.sec]; const i = c.querySelector(".meter i");
      if (v && v[1]) { i.style.width = (100 * v[0] / v[1]) + "%"; c.querySelector(".meter").dataset.t = `${v[0]} / ${v[1]} done`; }
      else c.querySelector(".meter").dataset.t = "not started";
    });
  }

  // ------------------------------------------------------------ gallery
  function gallery() {
    const g = $("#gallery"); if (!g) return;
    const groups = {};
    A().order.forEach((id) => { const s = A().scenes[id]; (groups[s.group] ||= []).push(s); });
    Object.entries(groups).forEach(([name, list]) => {
      const h = document.createElement("h2"); h.textContent = name; g.appendChild(h);
      const grid = document.createElement("div"); grid.className = "gal-grid";
      list.forEach((s) => {
        const a = document.createElement("a");
        a.className = "gal-card"; a.href = "../visuals/explainer/#" + s.id;
        a.href = root() + "visuals/explainer/#" + s.id;
        a.innerHTML = `<span class="sel-label">${esc(s.group)}</span><div class="ink-figure" data-scene="${s.id}"></div>`;
        grid.appendChild(a);
      });
      g.appendChild(grid);
    });
    A().mount(g);
  }

  function explainerMore() {
    const m = $("#explainer-more"); if (!m) return;
    addEventListener("hashchange", () => location.reload());
    const cur = (location.hash || "").slice(1);
    m.innerHTML = "<h3>More explainers</h3><div class='chips'>" + A().order.map((id) =>
      `<a class="chip${id === cur ? " on" : ""}" href="#${id}">${esc(A().scenes[id].title)}</a>`).join("") + "</div>";
    const s = A().scenes[cur || A().order[0]]; if (s) document.title = s.title + " · Explainer";
  }

  // ------------------------------------------------------------ revise
  async function revise() {
    const app = $("#revise-app"); if (!app) return;
    let data;
    try { data = await (await fetch(root() + "assets/data/revision.json")).json(); } catch (e) { app.textContent = "Could not load the revision data."; return; }
    const cards = data.flatMap((l) => l.cards.map((c) => Object.assign({ lesson: l.title }, c)));
    const mcqs = data.flatMap((l) => l.mcqs.map((q) => Object.assign({ lesson: l.title }, q)));
    const known = new Set(store.get("known", []));
    app.innerHTML = `
      <div class="rv-tabs"><button class="on" data-t="cards">Flashcards</button><button data-t="quiz">MCQ quiz</button></div>
      <section class="rv-pane" data-p="cards">
        <div class="rv-bar"><select class="rv-level"><option value="">All levels</option><option>Beginner</option><option>Intermediate</option><option>Advanced</option><option>Scenario-based</option></select>
        <label><input type="checkbox" class="rv-due" checked> only cards I don't know yet</label>
        <button class="rv-shuffle">Shuffle</button><span class="rv-count"></span></div>
        <div class="flip" tabindex="0"><div class="flip-in"><div class="face front"></div><div class="face back"></div></div></div>
        <div class="rv-bar center"><button class="rv-prev">&larr; Prev</button><button class="rv-again">Again</button><button class="rv-know primary">I knew it</button><button class="rv-next">Next &rarr;</button></div>
        <p class="rv-hint">Click the card (or press Space) to flip it.</p>
      </section>
      <section class="rv-pane" data-p="quiz" hidden>
        <div class="quiz"></div>
      </section>`;
    app.querySelectorAll(".rv-tabs button").forEach((b) => b.onclick = () => {
      app.querySelectorAll(".rv-tabs button").forEach((x) => x.classList.toggle("on", x === b));
      app.querySelectorAll(".rv-pane").forEach((p) => { p.hidden = p.dataset.p !== b.dataset.t; });
    });
    // flashcards
    let deck = [], i = 0;
    const flip = $(".flip", app), front = $(".front", app), back = $(".back", app);
    function build() {
      const lv = $(".rv-level", app).value, due = $(".rv-due", app).checked;
      deck = cards.filter((c) => (!lv || c.level === lv) && (!due || !known.has(c.id)));
      i = 0; show();
    }
    function show() {
      flip.classList.remove("flipped");
      $(".rv-count", app).textContent = `${deck.length ? i + 1 : 0} / ${deck.length} · known ${known.size} of ${cards.length}`;
      if (!deck.length) { front.innerHTML = "<p>All done here. Untick the filter to see every card again.</p>"; back.innerHTML = ""; return; }
      const c = deck[i];
      front.innerHTML = `<span class="tag">${esc(c.level)}</span><p class="q">${c.q}</p><span class="src">${esc(c.lesson)}</span>`;
      back.innerHTML = `<span class="tag">Answer</span><p>${c.a}</p>`;
      typeset(flip);
    }
    flip.onclick = () => flip.classList.toggle("flipped");
    flip.onkeydown = (e) => { if (e.key === " ") { e.preventDefault(); flip.classList.toggle("flipped"); } };
    $(".rv-next", app).onclick = () => { if (deck.length) { i = (i + 1) % deck.length; show(); } };
    $(".rv-prev", app).onclick = () => { if (deck.length) { i = (i - 1 + deck.length) % deck.length; show(); } };
    $(".rv-again", app).onclick = () => { if (!deck.length) return; known.delete(deck[i].id); store.set("known", [...known]); i = (i + 1) % deck.length; show(); };
    $(".rv-know", app).onclick = () => {
      if (!deck.length) return; known.add(deck[i].id); store.set("known", [...known]);
      if ($(".rv-due", app).checked) { deck.splice(i, 1); if (i >= deck.length) i = 0; } else i = (i + 1) % deck.length;
      show();
    };
    $(".rv-shuffle", app).onclick = () => { for (let j = deck.length - 1; j > 0; j--) { const r = Math.floor(Math.random() * (j + 1));[deck[j], deck[r]] = [deck[r], deck[j]]; } i = 0; show(); };
    $(".rv-level", app).onchange = build; $(".rv-due", app).onchange = build;
    build();
    // quiz
    const qz = $(".quiz", app); let qi = 0, score = 0, answered = 0;
    function q() {
      if (qi >= mcqs.length) { qz.innerHTML = `<div class="q-done"><h3>Score: ${score} / ${mcqs.length}</h3><button class="q-restart primary">Try again</button></div>`; $(".q-restart", qz).onclick = () => { qi = score = answered = 0; q(); }; return; }
      const m = mcqs[qi];
      qz.innerHTML = `<div class="q-head"><span class="tag">Question ${qi + 1} of ${mcqs.length}</span><span class="src">${esc(m.lesson)}</span><span class="q-score">score ${score}/${answered}</span></div>
        <p class="q">${m.q}</p><div class="opts">${m.options.map((o, j) => `<button data-j="${j}"><b>${"abcd"[j]}</b> ${o}</button>`).join("")}</div><div class="why"></div>`;
      qz.querySelectorAll(".opts button").forEach((b) => b.onclick = () => {
        if (qz.dataset.done === String(qi)) return;
        qz.dataset.done = String(qi);
        const j = +b.dataset.j, ok = j === m.answer; answered++; if (ok) score++;
        qz.querySelectorAll(".opts button").forEach((x) => { x.disabled = true; if (+x.dataset.j === m.answer) x.classList.add("right"); });
        if (!ok) b.classList.add("wrong");
        $(".why", qz).innerHTML = `<p><b>${ok ? "Correct." : "Not quite."}</b> ${m.why}</p><button class="q-next primary">Next question &rarr;</button>`;
        $(".q-next", qz).onclick = () => { qi++; q(); };
        $(".q-score", qz).textContent = `score ${score}/${answered}`;
        typeset(qz);
      });
      typeset(qz);
    }
    q();
  }

  // ------------------------------------------------------------ progress
  function progress() {
    const sum = $("#progress-summary"); if (!sum) return;
    const saved = store.get("progress", {});
    const article = sum.closest("article") || document;
    const boxes = [];
    let section = "";
    article.querySelectorAll("h2, input[type=checkbox]").forEach((n) => {
      if (n.tagName === "H2") { section = n.textContent.replace(/[¶#]/g, "").trim(); return; }
      const holder = n.closest("li") || n.closest("tr");
      const label = (holder ? holder.textContent : "").replace(/\s+/g, " ").trim().slice(0, 120);
      const key = section + " :: " + label;
      n.disabled = false; n.checked = !!saved[key];
      n.closest("label")?.classList.add("clickable");
      boxes.push({ n, key, section });
      n.addEventListener("change", () => { saved[key] = n.checked; store.set("progress", saved); paint(); });
    });
    function paint() {
      const per = {};
      boxes.forEach(({ n, section }) => { per[section] ||= [0, 0]; per[section][1]++; if (n.checked) per[section][0]++; });
      store.set("progressSummary", per);
      const done = boxes.filter((b) => b.n.checked).length;
      sum.innerHTML = `<div class="ps-total"><b>${done}</b> of ${boxes.length} topics done <div class="meter big"><i style="width:${100 * done / Math.max(1, boxes.length)}%"></i></div></div>` +
        `<div class="ps-grid">${Object.entries(per).map(([k, [a, b]]) => `<div><span>${esc(k)}</span><div class="meter"><i style="width:${100 * a / b}%"></i></div><small>${a} / ${b}</small></div>`).join("")}</div>` +
        `<p class="ps-note">Saved in this browser only.</p>`;
    }
    paint();
  }

  document.addEventListener("DOMContentLoaded", () => {
    try { corridor(); } catch (e) { console.error(e); }
    try { pillNav(); } catch (e) { console.error(e); }
    try { gallery(); } catch (e) { console.error(e); }
    try { explainerMore(); } catch (e) { console.error(e); }
    try { progress(); } catch (e) { console.error(e); }
    revise();
  });
})();
