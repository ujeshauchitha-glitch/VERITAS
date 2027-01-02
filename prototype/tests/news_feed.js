/* Checks the news feed's rules and its queue, without a page. Run by tests/news_feed.py, or: node tests/news_feed.js */
"use strict";
const fs = require("fs"), path = require("path"), dir = path.join(__dirname, "..", "veritas", "static");
const { inspect, shuffle, byline, hostOf, stepAt, Replay, STEPS, DEMO } = require(path.join(dir, "newsfeed.js"));
const data = JSON.parse(fs.readFileSync(path.join(dir, "feed", "VERITAS-feed.json"), "utf8"));
let bad = 0;
const check = (name, ok) => { bad += !ok; console.log((ok ? "ok    " : "FAIL  ") + name); };
const count = (list, f) => list.filter(f).length, linked = data.stories.find(s => s.origin === "publisher_linked"), demo = data.stories.find(s => s.origin === "ai_demo");
const change = (s, more) => ({ ...s, ...more }), result = s => inspect(s).result;

// what each record is called
const all = data.stories.map(inspect);
check("116 source linked, 34 AI-generated demo, none to review", count(all, x => x.result === "linked") === 116 && count(all, x => x.result === "demo") === 34);
check("every label matches the record's own origin", data.stories.every((s, i) => all[i].result === (s.origin === "ai_demo" ? "demo" : "linked")));
check("no fictional story names a publisher or has a link", data.stories.every((s, i) => s.origin !== "ai_demo" || (byline(s) === DEMO && all[i].link === null && !/BBC|CNN|Times/.test(all[i].why + all[i].source))));
check("the publisher sentence", inspect(change(linked, { publisher: "BBC" })).why === "This story links to a BBC listing. The headline was paraphrased. Authorship and image origin were not assessed.");
check("the fictional sentence", inspect(demo).why === "This story was written by AI for the VERITAS simulation. The photo is illustrative.");
check("no percentages or claims of proof anywhere", all.every(x => !/%|watermark|human-written|proves|verified/i.test(x.why + x.source)));

// records that do not add up
for (const [name, s] of Object.entries({
  "a link to another publisher": change(linked, { publisher: "CNN", sourceUrl: "https://www.bbc.co.uk/news/1" }), "a look-alike address": change(linked, { publisher: "BBC", sourceUrl: "https://notbbc.co.uk/1" }),
  "the publisher's name inside another address": change(linked, { publisher: "BBC", sourceUrl: "https://bbc.co.uk.evil.example/1" }), "no link": change(linked, { sourceUrl: null }), "an unsafe link": change(linked, { sourceUrl: "javascript:alert(1)" }),
  "an insecure link": change(linked, { sourceUrl: "http://www.bbc.co.uk/1" }), "an unknown publisher": change(linked, { publisher: "constructor" }), "no publisher": change(linked, { publisher: null }), "no origin": change(linked, { origin: undefined }),
  "a fictional story with a publisher": change(demo, { publisher: "BBC" }), "a fictional story with a link": change(demo, { sourceUrl: "https://www.cnn.com/1" }) }))
  check(`${name}: needs review, no link`, result(s) === "review" && inspect(s).link === null);
check("no headline: needs review", result(change(linked, { headline: "" })) === "review" && inspect(change(linked, { headline: "" })).gaps.join() === "headline");
check("a picture without a credit is noted but does not change the label", result(change(linked, { image: {} })) === "linked" && result(change(demo, { image: undefined })) === "demo" && inspect(change(demo, { image: {} })).credit.length === 5);
check("only secure addresses count", hostOf("https://WWW.BBC.co.uk/x") === "www.bbc.co.uk" && hostOf("http://a.b") === "" && hostOf("nonsense") === "" && hostOf(null) === "");

// the order on the page
const ids = list => list.map(s => s.id).join(), given = ids(data.stories), orders = Array.from({ length: 20 }, () => shuffle(data.stories));
check("every shuffle holds the same 150 stories, once each", orders.every(x => x.length === 150 && new Set(x).size === 150 && x.every(s => data.stories.includes(s))));
check("20 shuffles give 20 different orders", new Set(orders.map(ids)).size === 20 && !orders.some(x => ids(x) === given));
check("the supplied list itself is not changed", ids(data.stories) === given);
const first = [0, 0, 0, 0, 0]; for (let i = 0; i < 50000; i++) first[shuffle([0, 1, 2, 3, 4])[0]]++;
check("every story is equally likely to come first", first.every(n => Math.abs(n - 10000) < 600));

// the queue
check("the four steps start at 0, 0.6, 1.3 and 2.0 seconds", [0, 599, 600, 1299, 1300, 1999, 2000, 2399, 2400].map(stepAt).join("") === "001122333" && STEPS.length === 4);
const states = r => r.rows.map(x => x.state), active = r => count(r.rows, x => x.state === "active");
let r = new Replay(150); check("nothing is checked at the start", r.phase === "idle" && r.count() === 0 && active(r) === 0);
r.advance(5000); check("time does nothing before the start", r.count() === 0);
r.start(); check("the first is being checked, the next two are queued, the rest can be read", states(r).slice(0, 4).join() === "active,waiting,waiting,waiting" && r.queued(1) && r.queued(2) && !r.queued(3));
let most = 0, time = 0, order = [], order2 = [];
for (; r.phase === "running" && time < 2e5; time += 16) { r.advance(16); most = Math.max(most, active(r)); states(r).forEach((x, i) => { if (x === "done" && !order2[i]) { order2[i] = 1; order.push(i); } }); }
check(`three at a time at most, in order, all 150 done in ${(time / 1000).toFixed(0)} s`, most === 3 && r.count() === 150 && order.every((x, i) => x === i) && Math.abs(time - 121600) < 2500);
check("a finished feed stays finished", (r.advance(9999), r.phase === "finished" && r.count() === 150 && r.finish() === false));
r = new Replay(150); r.start(); r.advance(2350); check("one story takes 2.4 seconds", r.count() === 0); r.advance(60); check("and is then done", r.count() === 1 && active(r) === 3);
const big = new Replay(150); big.start(); big.advance(30400); const small = new Replay(150); small.start(); for (let i = 0; i < 1900; i++) small.advance(16); check("a slow screen gives the same pace as a fast one", Math.abs(big.count() - small.count()) <= 1);
r = new Replay(150); r.start(); r.advance(900); r.pause(); const frozen = JSON.stringify(r); r.advance(60000); check("pause freezes the step it is in", JSON.stringify(r) === frozen && r.rows[0].t === 900);
r.resume(); r.advance(100); check("resume carries on from there", r.rows[0].t === 1000);
r.pause(); check("finish works while paused, once", r.finish() === true && r.count() === 150 && active(r) === 0 && r.finish() === false);
r.start(); check("replay starts from zero", r.count() === 0 && active(r) === 1 && r.next === 1); r.advance(4000); r.start(); check("replay again, in the middle, leaves nothing running", r.count() === 0 && active(r) === 1 && r.rows.every((x, i) => i === 0 || x.t === 0));
let here = false; r = new Replay(5, i => i !== 0 || here); r.start(); r.advance(10000); check("a picture still loading holds only its own row", r.rows[0].state === "active" && stepAt(r.rows[0].t) === 2 && r.count() === 4);
here = true; r.advance(500); check("and lets go when it has loaded or failed", r.phase === "finished" && r.count() === 5);

console.log(bad ? `${bad} failed` : "all passed"); process.exit(bad ? 1 : 0);
