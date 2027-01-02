/* The news feed on the front page: 150 supplied records, replayed as if each one were being checked.

   It checks the RECORD only: are the fields there, does the link belong to the named publisher, are the picture's file and
   credit there. It never judges whether a story is true or who wrote it, and nothing here is ever sent to a detector.
   The first half needs no page, so tests/news_feed.js can run it in Node. */
"use strict";
const NewsFeed = (() => {

/* ---------------------------------------------------------------- one record */
const SOURCES = new Map([["BBC", ["bbc.co.uk", "bbc.com"]], ["CNN", ["cnn.com"]], ["The New York Times", ["nytimes.com"]]]);
const DEMO = "VERITAS · Fictional demo";
const RESULT = { linked: "Source linked", demo: "AI-generated demo", review: "Needs review" };

function hostOf(url) {
  try { const u = new URL(url); return u.protocol === "https:" ? u.hostname.toLowerCase() : ""; } catch { return ""; }
}
const belongs = (host, publisher) => (SOURCES.get(publisher) || []).some(d => host === d || host.endsWith("." + d));
/* the same stories in a random order, every order equally likely; the supplied list is left as it is */
function shuffle(list, random = Math.random) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
const short = publisher => String(publisher).replace(/^The /, "");

/* What the record says and whether it hangs together. A picture problem is kept apart: it never changes the result. */
function inspect(s) {
  const image = s.image || {}, host = hostOf(s.sourceUrl);
  const gaps = ["id", "headline", "category", "origin"].filter(k => !s[k]);
  const credit = ["title", "author", "sourcePage", "license", "licenseUrl"].filter(k => !image[k]);
  let result = "review", source;
  if (s.origin === "ai_demo") {
    if (s.publisher || s.sourceUrl || s.listingUrl) source = "This fictional record names a publisher or a link. It should have neither.";
    else { source = "Fictional record. It has no publisher and no link, as expected."; result = "demo"; }
  } else if (s.origin !== "publisher_linked") source = "The record does not say where the story comes from.";
  else if (!s.publisher) source = "The record does not name a publisher.";
  else if (!SOURCES.has(s.publisher)) source = `${s.publisher} is not on the supplied list of publishers.`;
  else if (!host) source = "The link is missing, or it is not a secure web address.";
  else if (!belongs(host, s.publisher)) source = `The link goes to ${host}, which does not belong to ${short(s.publisher)}.`;
  else { source = `${host} belongs to ${short(s.publisher)}.`; result = "linked"; }
  const sourceOk = result !== "review";
  if (gaps.length) result = "review";
  const why = result === "linked" ? `This story links to a ${short(s.publisher)} listing. The headline was paraphrased. Authorship and image origin were not assessed.`
    : result === "demo" ? "This story was written by AI for the VERITAS simulation. The photo is illustrative."
    : "The record is incomplete or does not match its source, so a person should look at it. This says nothing about who wrote the story.";
  return { result, host, gaps, credit, source, sourceOk, why, link: s.origin === "publisher_linked" && belongs(host, s.publisher) ? s.sourceUrl : null };
}
const byline = s => s.origin === "ai_demo" ? DEMO : s.publisher || "Source not named";

/* ---------------------------------------------------------------- the queue: one clock for every row, so there is only one thing to stop */
const STEPS = [[600, "Reading record"], [1300, "Checking source"], [2000, "Checking image credit"], [2400, "Revealing label"]];
const LENGTH = 2400, CREDIT_DONE = 2000, GAP = 800, AT_ONCE = 3, TICK = 50;
const stepAt = t => { const k = STEPS.findIndex(([end]) => t < end); return k < 0 ? 3 : k; };
const within = (t, a, b) => Math.max(0, Math.min(1, (t - a) / (b - a)));

class Replay {
  constructor(size, pictureKnown = () => true) { this.size = size; this.pictureKnown = pictureKnown; this.reset(); }
  reset() { this.rows = Array.from({ length: this.size }, () => ({ state: "waiting", t: 0 })); this.active = []; this.next = 0; this.since = GAP; this.phase = "idle"; }
  start() { this.reset(); this.phase = "running"; this.launch(0); }
  pause() { if (this.phase === "running") this.phase = "paused"; }
  resume() { if (this.phase === "paused") this.phase = "running"; }
  /* settles everything that is left, once */
  finish() {
    if (this.phase !== "running" && this.phase !== "paused") return false;
    for (const r of this.rows) r.state = "done";
    this.active = []; this.next = this.size; this.phase = "finished";
    return true;
  }
  launch(ms) {
    while (this.next < this.size && this.active.length < AT_ONCE && this.since >= GAP) {
      this.rows[this.next].state = "active"; this.active.push(this.next++); this.since = Math.min(this.since - GAP, ms);
    }
  }
  advance(ms) { for (let left = ms; left > 0 && this.phase === "running"; left -= TICK) this.tick(Math.min(TICK, left)); }
  tick(ms) {
    this.since += ms;
    for (const i of this.active) {
      const r = this.rows[i], t = r.t + ms;
      r.t = t >= CREDIT_DONE && !this.pictureKnown(i) ? CREDIT_DONE - 1 : t;      // wait for the picture's file to load or fail
      if (r.t >= LENGTH) r.state = "done";
    }
    this.active = this.active.filter(i => this.rows[i].state === "active");
    this.launch(ms);
    if (this.next === this.size && !this.active.length) this.phase = "finished";
  }
  count() { return this.rows.filter(r => r.state === "done").length; }
  queued(i) { return this.phase !== "idle" && i >= this.next && i < this.next + 2; }
}

/* ---------------------------------------------------------------- the page */
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const line = (d, box = 24) => `<svg viewBox="0 0 ${box} ${box}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
const ICON = {
  linked: line('<path d="M10 13.500a4 4 0 0 0 6 .5l3-3a4 4 0 0 0-5.700-5.700l-1.500 1.500"/><path d="M14 10.500a4 4 0 0 0-6-.5l-3 3a4 4 0 0 0 5.700 5.700l1.500-1.500"/>'),
  demo: line('<path d="M5 19l1-4L16.500 4.500a2.100 2.100 0 0 1 3 3L9 18z"/><path d="M14.500 6.500l3 3"/>'),
  review: line('<circle cx="12" cy="12" r="8.500"/><path d="M9.700 9.500c0-3 4.800-3 4.800 0 0 1.900-2.400 1.900-2.400 4M12.100 16.600v.1"/>'),
  wait: line('<circle cx="12" cy="12" r="8"/>'), next: line('<circle cx="12" cy="12" r="8.500"/><path d="M12 7.500V12l3 2"/>'),
  open: line('<path d="M6 9.500l6 6 6-6"/>'), yes: line('<path d="M5 12.500l4.500 4.500L19 7.500"/>'), no: line('<circle cx="12" cy="12" r="8.500"/><path d="M12 7.500v5.500M12 16.300v.1"/>') };
/* quiet drawings for a picture that will not load, one for each section of the news */
const DRAW = {
  World: '<circle cx="12" cy="12" r="8"/><path d="M4 12h16M12 4c5 5 5 11 0 16M12 4c-5 5-5 11 0 16"/>', Technology: '<rect x="7" y="7" width="10" height="10" rx="2"/><path d="M10 4v3M14 4v3M10 17v3M14 17v3M4 10h3M4 14h3M17 10h3M17 14h3"/>',
  Culture: '<rect x="4" y="6" width="16" height="12" rx="2"/><path d="M8 6v12M16 6v12M4 12h4M16 12h4"/>', Business: '<path d="M4 20h16M7 20v-6M12 20V9M17 20V5"/>',
  Science: '<path d="M10 4h4M11 4v6l-5 8a1.500 1.500 0 0 0 1.300 2h9.400a1.500 1.500 0 0 0 1.300-2l-5-8V4M8.500 15h7"/>', Sport: '<circle cx="12" cy="12" r="8"/><path d="M5 8c4 1 6 5 5 11.500M19 8c-4 1-6 5-5 11.500"/>',
  Environment: '<path d="M5 19C4 9 10 5 20 5c0 10-5 15-13 13M5 19c2-5 5-8 9-9"/>', Cities: '<path d="M4 20h16M6 20V9h5v11M11 20V5h7v15M14 9h1M14 13h1M8 13h1"/>',
  Weather: '<path d="M7 17a4 4 0 0 1 .5-8A5.500 5.500 0 0 1 18 10.500 3.300 3.300 0 0 1 17.500 17z"/>', Food: '<path d="M4 11h16a8 8 0 0 1-16 0zM9 20h6M9 4v3M13 4v3"/>',
  Design: '<path d="M5 19V6l13 13zM9 15v-1.500"/>', Politics: '<path d="M4 20h16M5 9l7-5 7 5zM7 9v8M12 9v8M17 9v8M5 17h14"/>',
  Justice: '<path d="M12 4v16M8 20h8M5 7h14M5 7l-2.500 6h5zM19 7l-2.500 6h5z"/>', Travel: '<rect x="4" y="8" width="16" height="11" rx="2"/><path d="M9 8V5h6v3M9 12v3M15 12v3"/>',
  Health: '<path d="M9.500 4h5v5.500H20v5h-5.500V20h-5v-5.500H4v-5h5.500z"/>', Transport: '<rect x="5" y="4" width="14" height="13" rx="2"/><path d="M5 11h14M8 20v-3M16 20v-3M8.500 14h.1M15.500 14h.1"/>' };
const ARCH = "M20 190V120A100 100 0 0 1 220 120V190";        // the window on the front page, as a small progress arc
const arc = `<svg class="arc" viewBox="0 0 240 210" aria-hidden="true"><path d="${ARCH}" class="a0"/><path d="${ARCH}" class="a1" pathLength="1"/><path d="M78 132l30 30 56-62" class="a2" pathLength="1"/></svg>`;
const day = iso => { const [y, m, d] = iso.split("-").map(Number); return new Date(y, m - 1, d).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }); };
const FROM = { article_url: "taken from the article’s address", feed_timestamp_utc: "taken from the publisher’s feed" };
const away = (url, text, more = "") => `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer"${more}>${text}</a>`;

function mount({ root, url, calm, changed = () => {} }) {
  const $ = s => root.querySelector(s), list = $(".stories"), main = $("[data-do=main]"), bar = $("[role=progressbar]");
  let rows = [], replay = new Replay(0), speed = 1, raf = 0, last = 0, here = true, wanted = false, words = "", result = "all", source = "all", said = 0, looked = 0, drawn = "";

  /* ---- building the rows, once */
  function build(s, i) {
    const found = inspect(s), key = esc(s.id), el = document.createElement("li");
    el.className = "story"; el.dataset.id = s.id;
    el.innerHTML = `<div class="story-main">
      <div class="thumb"><img alt="${esc(s.image?.alt)}" width="148" height="96" loading="lazy" decoding="async"><i class="beam"></i></div>
      <div class="story-say"><p class="story-by"><b>${esc(byline(s))}</b> · ${esc(s.category)}</p><h3>${esc(s.headline)}</h3>
        <p class="story-more">${found.link ? away(found.link, "Open source", ` aria-label="Open source: ${esc(s.headline)}, ${esc(s.publisher)}, new tab"`) : ""}<span class="story-pic">Illustrative image</span></p></div>
      <div class="story-state"><div class="slot"><span class="now"><span class="mark"></span><span class="now-text"></span></span><span class="tag" hidden></span></div>
        <span class="story-bar"><i></i></span>
        <button type="button" class="peek" aria-expanded="false" aria-controls="more-${key}"><span>View details</span><span class="sr">: ${esc(s.headline)}</span>${ICON.open}</button></div>
    </div><div class="story-details" id="more-${key}" hidden></div>`;
    const r = { i, s, el, found, open: false, sig: "", picture: "waiting", img: el.querySelector("img"), more: el.querySelector(".story-details"), now: el.querySelector(".now"), mark: el.querySelector(".mark"), text: el.querySelector(".now-text"), tag: el.querySelector(".tag"), peek: el.querySelector(".peek") };
    r.img.addEventListener("load", () => { const k = r.img.naturalWidth / r.img.naturalHeight; r.img.classList.toggle("whole", k < .95 || k > 2.6); picture(r, "here"); });
    r.img.addEventListener("error", () => picture(r, "missing"));
    if (s.image?.path) r.img.src = new URL(s.image.path, new URL(url, location.href)).href; else picture(r, "missing");
    return r;
  }
  /* the picture's file loaded or failed. This is a fact about the picture, never about the story. */
  function picture(r, state) {
    r.picture = state;
    if (state === "missing") {
      const art = document.createElement("div");
      art.className = "drawing"; art.setAttribute("role", "img"); art.setAttribute("aria-label", `Drawing for the ${r.s.category || "news"} section. The illustrative image could not be loaded.`);
      art.innerHTML = line(DRAW[r.s.category] || DRAW.World); r.img.replaceWith(art);
      const note = r.el.querySelector(".story-pic"); note.textContent = "Image unavailable"; note.classList.add("lost");
    }
    if (r.open) details(r);
  }
  const settled = r => replay.rows[r.i].state === "done";

  /* ---- the details under a row */
  function details(r) {
    const { s, found } = r, im = s.image || {}, point = (ok, name, text) => `<li class="${ok ? "" : "odd"}">${ok ? ICON.yes : ICON.no}<span><b>${name}</b> ${esc(text)}</span></li>`;
    const pictured = r.picture === "missing" ? "The image file is missing. This is a media issue and does not change the label." : found.credit.length ? "The image credit is incomplete. This is a media issue and does not change the label."
      : r.picture === "here" ? "The file is here, with its author and licence." : "The credit is complete. The file is still loading.";
    const origin = s.origin === "ai_demo" ? "<p>Fictional record. It has no publisher.</p>" : found.link ? `<p>${away(found.link, `Read the original story at ${esc(short(s.publisher))}`)}<br>${esc(found.host)}</p>` : `<p>${esc(found.source)}</p>`;
    const web = (u, text) => hostOf(u) ? away(u, esc(text)) : esc(text);
    r.more.innerHTML = `<div><h4>Why this label</h4><p>${settled(r) ? esc(found.why) : "This story has not been checked yet."}</p>${origin}
        <p class="quiet">${s.sourceDate ? `Dated ${day(s.sourceDate)}${FROM[s.dateBasis] ? `, ${FROM[s.dateBasis]}` : ""}.` : "No date supplied."}</p></div>
      <div><h4>What was checked</h4>${settled(r) ? `<ul>${point(!found.gaps.length, "Record.", found.gaps.length ? `Missing: ${found.gaps.join(", ")}.` : "Every required field is filled in.")}${point(found.sourceOk, "Source.", found.source)}${point(r.picture !== "missing" && !found.credit.length, "Image.", pictured)}</ul>` : "<p>Nothing yet.</p>"}</div>
      <div><h4>Illustrative image</h4><p>${web(im.sourcePage, im.title || "Untitled")}<br>By ${esc(im.author || "an unnamed author")}<br>Licence: ${web(im.licenseUrl, im.license || "not given")}</p>
        <p class="quiet">It is not the publisher’s photo or a picture of the event, and VERITAS did not analyse it.</p></div>`;
  }
  function toggle(r, open = !r.open) {
    r.open = open; r.peek.setAttribute("aria-expanded", open); r.peek.firstElementChild.textContent = open ? "Hide details" : "View details";
    if (open) details(r); r.more.hidden = !open;
  }

  /* ---- drawing. Every number comes from the rows' own states. */
  function paint() {
    let fresh = false;
    for (const r of rows) {
      const q = replay.rows[r.i], k = q.state === "active" ? stepAt(q.t) : -1, next = q.state === "waiting" && replay.queued(r.i), sig = `${q.state}${k}${next}`;
      if (sig !== r.sig) {
        fresh ||= q.state === "done" || r.sig.startsWith("done"); r.sig = sig;
        r.el.dataset.state = q.state; r.el.dataset.step = k;
        const shown = k === 3 || q.state === "done", res = r.found.result;
        r.tag.hidden = !shown; r.tag.className = `tag ${res}`; r.tag.innerHTML = shown ? `${ICON[res]}<span>${RESULT[res]}</span>` : "";
        r.now.hidden = q.state === "done"; r.text.textContent = k >= 0 ? STEPS[k][1] : next ? "Queued" : "Not checked yet";
        const kind = k >= 0 ? arc : next ? ICON.next : ICON.wait;
        if (kind !== r.kind) r.mark.innerHTML = r.kind = kind;
        if (next || k >= 0) r.img.loading = "eager";
        if (k >= 0) r.el.setAttribute("aria-busy", "true"); else r.el.removeAttribute("aria-busy");
        if (r.open && q.state !== "active") details(r);
      }
      if (k >= 0) {
        const t = calm.matches ? [0, 600, 1300, 2000][k] + 1 : q.t, v = (name, x) => r.el.style.setProperty(name, x.toFixed(3));
        v("--all", calm.matches ? (k + 1) / 4 : t / LENGTH); v("--beam", within(t, 0, 600)); v("--tick", calm.matches ? +(k > 0) : within(t, 600, 1000)); v("--arc", calm.matches ? +(k > 1) : within(t, 1300, 1950)); v("--show", calm.matches ? 1 : within(t, 2220, 2400));
      }
    }
    if (fresh && result !== "all") sift();
    if (performance.now() - looked > 120) look();
    const n = replay.count(), all = rows.length, p = replay.phase, over = p === "finished", totals = `${n} ${all} ${p}`;
    if (totals === drawn) return; drawn = totals;
    $(".news-count").textContent = `${n} of ${all} checked`; bar.setAttribute("aria-valuenow", n); bar.firstElementChild.style.transform = `scaleX(${all ? n / all : 0})`;
    main.textContent = p === "idle" ? "Start" : p === "paused" ? "Resume" : "Pause"; main.classList.toggle("blue", p === "idle" || p === "paused");
    main.setAttribute("aria-disabled", over || !all); $("[data-do=finish]").setAttribute("aria-disabled", over || p === "idle"); $("[data-do=replay]").setAttribute("aria-disabled", p === "idle");
    tell(n, all, over); look(); changed();
  }
  /* an occasional total for screen readers: every 25 stories and at the end */
  function tell(n, all, over) {
    const mark = over ? Infinity : Math.floor(n / 25);
    if (mark === said || !all) return; said = mark;
    const count = k => rows.filter(r => settled(r) && r.found.result === k).length, lost = rows.filter(r => r.picture === "missing").length;
    $(".news-said").textContent = !over ? (n ? `${n} of ${all} stories checked.` : "") : `All ${all} stories checked. ${count("linked")} source linked, ${count("demo")} AI-generated demo${count("review") ? `, ${count("review")} ${count("review") === 1 ? "needs" : "need"} review` : ""}.${lost ? ` ${lost} ${lost === 1 ? "image" : "images"} unavailable.` : ""}`;
  }
  /* the row being checked now, and whether to offer a way to it */
  const current = () => { const i = replay.active[0]; return i === undefined ? null : rows[i]; };
  function look() {
    looked = performance.now();
    const r = current(), box = r && !r.el.hidden && r.el.getBoundingClientRect(), top = root.getBoundingClientRect().top;
    $(".news-jump").hidden = !(box && top < innerHeight * .5 && (box.bottom < 190 || box.top > innerHeight - 60));
  }

  /* ---- searching and filtering only hide rows, so the replay never notices */
  function sift() {
    let n = 0;
    for (const r of rows) {
      const q = replay.rows[r.i].state === "done" ? r.found.result : "none", from = r.s.origin === "ai_demo" ? "demo" : r.s.publisher;
      r.el.hidden = !((result === "all" || q === result) && (source === "all" || from === source) && (!words || String(r.s.headline).toLowerCase().includes(words)));
      n += !r.el.hidden;
    }
    const all = n === rows.length;
    $(".news-shown").textContent = all ? `Showing all ${n}` : `Showing ${n} of ${rows.length}`;
    $(".news-none").hidden = n > 0 || !rows.length;
    $(".news-none span").textContent = result !== "all" && !words && source === "all" && replay.phase !== "finished" ? "No story has this result yet." : "No stories match.";
    look();
  }
  function clear() { words = ""; result = source = "all"; $("[type=search]").value = ""; $("[data-by=result]").value = $("[data-by=source]").value = "all"; sift(); }

  /* ---- the single clock. It stops when the page is hidden, when another view is open, on pause and at the end. */
  function frame(at) { raf = 0; const ms = last ? Math.min(250, Math.max(0, at - last)) : 0; last = at; replay.advance(ms * speed); paint(); wake(); }
  function wake() { if (raf || !here || replay.phase !== "running") return; raf = requestAnimationFrame(frame); }
  function sleep() { cancelAnimationFrame(raf); raf = 0; last = 0; }

  function start() {
    wanted = !rows.length; if (wanted) return;
    sleep(); said = 0; for (const r of rows) { toggle(r, false); r.sig = ""; }
    replay.start(); paint(); sift(); wake();
  }
  function finish() { if (!replay.finish()) return; sleep(); for (const r of rows) r.img.loading = "eager"; paint(); sift(); }
  const act = {
    main() { if (replay.phase === "idle") start(); else if (replay.phase === "running") { replay.pause(); sleep(); paint(); } else if (replay.phase === "paused") { replay.resume(); paint(); wake(); } },
    finish, replay() { if (replay.phase !== "idle") start(); }, clear() { clear(); $("[type=search]").focus(); }, load,
    jump() { const r = current(); if (!r) return; r.el.scrollIntoView({ block: "center", behavior: calm.matches ? "auto" : "smooth" }); r.peek.focus({ preventScroll: true }); } };

  function click(e) {
    const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.do) act[b.dataset.do]();
    else if (b.dataset.speed) { speed = +b.dataset.speed; for (const x of root.querySelectorAll("[data-speed]")) x.setAttribute("aria-pressed", x === b); }
    else if (b.classList.contains("peek")) toggle(rows.find(r => r.peek === b));
  }
  function typed(e) { const t = e.target; if (t.type === "search") words = t.value.trim().toLowerCase(); else if (t.dataset.by === "result") result = t.value; else if (t.dataset.by === "source") source = t.value; else return; sift(); }
  function scrolled() { if (performance.now() - looked > 120) look(); }
  const on = [[root, "click", click], [root, "input", typed], [document, "scroll", scrolled], [window, "pagehide", sleep], [window, "pageshow", wake]];
  for (const [who, what, fn] of on) who.addEventListener(what, fn, { capture: what === "scroll", passive: true });

  async function load() {
    const note = $(".news-load"); note.hidden = false; note.textContent = "Loading the stories";
    try {
      const at = await fetch(url); if (!at.ok) throw 0;
      const data = await at.json();
      rows = shuffle(data.stories).map(build);               // a new order on every page load. The reserves stay in the file: not listed, counted or offered in a filter
      replay = new Replay(rows.length, i => rows[i].picture !== "waiting");
      list.replaceChildren(...rows.map(r => r.el)); bar.setAttribute("aria-valuemax", rows.length);
      note.hidden = true; paint(); sift(); if (wanted) start();
    } catch { note.innerHTML = 'The stories could not be loaded. Check that VERITAS is running. <button type="button" class="link" data-do="load">Try again</button>'; }
  }
  load();

  return {
    start() { clear(); start(); },
    show(yes) { here = yes; if (yes) { paint(); wake(); } else sleep(); },        // called when another view opens or closes
    stop() { sleep(); replay.reset(); for (const [who, what, fn] of on) who.removeEventListener(what, fn, { capture: what === "scroll" }); },
    get phase() { return replay.phase; }, get size() { return rows.length; }, count: () => replay.count() };
}

return { mount, inspect, shuffle, byline, hostOf, stepAt, Replay, RESULT, STEPS, DEMO };
})();
if (typeof module !== "undefined") module.exports = NewsFeed;
