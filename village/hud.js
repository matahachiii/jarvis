/*
hud.js - the Jarvis interface (Phase 7 steps 3-4)

  http://127.0.0.1:8765/hud         live: follows the real Jarvis (jarvis/core/live.py -> jarvis/hud.py -> here)
  http://127.0.0.1:8765/hud?demo    buttons at the bottom that play made-up moments; nothing there is measured

1. SHOW     show({...}) puts new facts on the screen; fields that are not given stay as they were
              state      off | starting | listening | hearing | thinking | working | speaking
              agent      who works: jarvis | market | research | agenda | mail | memory
              question, answer
              systems    [{ name, status: "ok" | "busy" | "down" | "idle", detail }]
              ram        { used, total } in GB        cpu  0-100
2. SCENE    where the ring and the camera are
              rest    waiting: ring large in the middle, village dark behind it
              awake   he hears you, thinks or speaks without an agent: the ring stays, the village lights up a little
              work    an agent is needed: the ring moves up, the camera glides along to the house and stays there
                      while Jarvis speaks. Jarvis' voice never waits for the pictures.
3. RING     every part means something:
              60 marks outside    the seconds of this minute
              4 coloured arcs     the houses of the village, in the same place and colour: Jarvis on top, library right,
                                  post office below, market left. The one that works lights up.
              the middle          what Jarvis does: breathing = waiting, bars = he hears you, turning = thinking or
                                  working, wave = speaking, dashes = off
4. LIVE     play one moment of the real Jarvis; ask the server for the next ones, and every 3 s for the systems
5. DEMO     the buttons
*/
"use strict";
const $ = id => document.getElementById(id);
const CALM = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const CYAN = "148,243,245";

// --- 1. SHOW ----------------------------------------------------------------------------------
const AGENTS = {                                // angle on the ring (0 = right, clockwise), colour, what they do
  jarvis:   { arc: 0, text: "On it" },
  memory:   { arc: 0, text: "Writing it down" },
  research: { arc: 1, text: "Looking it up" },
  agenda:   { arc: 2, text: "Checking the calendar" },
  mail:     { arc: 2, text: "Going through the mail" },
  market:   { arc: 3, text: "Reading the markets" },
};
const ARCS = [
  { angle: -90, colour: CYAN },
  { angle: 0,   colour: "180,140,255" },
  { angle: 90,  colour: "255,138,61" },
  { angle: 180, colour: "92,224,138" },
];
const STATES = {                                // big line, small line
  off:       ["Jarvis is off", "Open the Jarvis app in the Dock"],
  starting:  ["Starting up", ""],
  listening: ["Say \u201cHey Jarvis\u201d", ""],
  hearing:   ["Go ahead, sir", ""],
  thinking:  ["Thinking", ""],
  working:   ["On it", ""],
  speaking:  ["Speaking", ""],
};
const facts = { state: "listening", agent: "jarvis", question: "", answer: "", systems: [], ram: null, cpu: null };
const READY = { text: "Type your question", voice: "Press Enter and speak" };       // the other two ways to start him
let mode = "listen";

function meter(id, share, text) {
  $(id).textContent = text;
  $(id + "_bar").firstElementChild.style.width = Math.min(100, share) + "%";
  $(id + "_bar").classList.toggle("high", share >= 90);
}

function show(news) {
  const before = { ...facts };
  Object.assign(facts, news);
  const [title, hint] = STATES[facts.state] || STATES.off;
  $("state").textContent = facts.state === "working" ? (AGENTS[facts.agent] || AGENTS.jarvis).text
    : facts.state === "listening" ? READY[mode] || title
    : facts.state === "hearing" && facts.confirm ? "Yes or no, sir?" : title;
  $("question").textContent = facts.question || hint;    // textContent: never HTML, whatever the text is
  if (facts.answer !== before.answer) showAnswer(facts.answer);
  if (facts.state !== before.state || facts.agent !== before.agent) changeScene(before.state);
  if (facts.ram) meter("ram", facts.ram.used / facts.ram.total * 100, `${facts.ram.used.toFixed(1)} of ${facts.ram.total} GB`);
  if (facts.cpu !== null) meter("cpu", facts.cpu, `${Math.round(facts.cpu)}%`);
  if (news.systems) $("system_list").replaceChildren(...facts.systems.map(system => {
    const item = document.createElement("li"), name = document.createElement("span"), detail = document.createElement("small");
    item.className = system.status; name.textContent = system.name; detail.textContent = system.detail;
    item.append(name, detail);
    return item;
  }));
  if (CALM) requestAnimationFrame(() => drawRing(1));
}

function showAnswer(text) {                     // a new answer, word by word at about the speed of his voice
  $("answer").replaceChildren();
  $("answer").scrollTop = 0;
  $("answer").classList.remove("long");
  if (text) addWords(text, text.split(" ").length * 0.27);
}

function addWords(text, seconds) {              // these words appear during so many seconds
  const box = $("answer"), words = text.split(/(?<=\s)/);
  if (box.textContent.length + text.length > 130) box.classList.add("long");
  box.append(...words.map((word, i) => {
    const span = document.createElement("span");
    span.textContent = word; span.style.animationDelay = `${(i / words.length * seconds).toFixed(2)}s`;
    span.onanimationstart = () => {               // a long answer moves up: the line he speaks stays in sight
      const below = span.offsetTop + span.offsetHeight - box.clientHeight;
      if (below > box.scrollTop) box.scrollTop = below;
    };
    return span;
  }));
}

function showClock() {
  const now = new Date();
  $("time").textContent = now.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  $("date").textContent = now.toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" });
}

// --- 2. SCENE ---------------------------------------------------------------------------------
const LINGER_S = 1.4;                           // stay this long at the house after his last word
const FORGET_S = 12;                            // then the question and the answer leave the screen
let agentUsed = false;                          // did this question need an agent?
let change = 0;                                 // goes up at every change: an old timer then does nothing

function village(action) {                      // the village in the background; without it the HUD works too
  try { const api = $("village").contentWindow.villageApi; if (api && api.ready) return action(api); } catch { /* not loaded */ }
  return undefined;
}

function setScene(name) {
  document.body.dataset.scene = name;
  village(api => {
    api.stay(name === "work" && facts.state !== "listening");
    api.look(name === "work" ? facts.agent : name);
    api.pace(name === "rest" ? 10 : 30);        // slower while it is only a dark background: easy on the battery
  });
}

function changeScene(before) {
  const mine = ++change, still = () => mine === change;
  document.body.dataset.state = facts.state;
  if (facts.state === "hearing" && before !== "hearing") {       // he woke up: one wave over the whole screen
    $("wave").classList.remove("go"); void $("wave").offsetWidth; $("wave").classList.add("go");
  }
  if (facts.state === "working") agentUsed = true;
  if (facts.state === "listening" && agentUsed) {                // done: look a little longer, then back to rest
    const start = performance.now();
    village(api => api.stay(false));
    const leave = () => {
      if (!still()) return;
      const waited = (performance.now() - start) / 1000;
      if (waited < LINGER_S || (waited < 6 && village(api => api.busy()))) return void setTimeout(leave, 150);
      agentUsed = false;
      setScene("rest");
    };
    leave();
  } else {
    if (["listening", "hearing", "starting", "off"].includes(facts.state) && !facts.confirm) agentUsed = false;
    setScene(agentUsed ? "work" : facts.state === "listening" || facts.state === "off" ? "rest" : "awake");
  }
  if (facts.state === "listening") setTimeout(() => { if (still()) show({ question: "", answer: "" }); }, FORGET_S * 1000);
}

addEventListener("message", event => {          // the village has loaded its pictures
  if (event.origin === location.origin && event.data === "village ready") setScene(document.body.dataset.scene);
});

// --- 3. RING ----------------------------------------------------------------------------------
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const TURN = Math.PI * 2, rad = degrees => degrees * Math.PI / 180;
const level = { off: 0, starting: 0, listening: 0, hearing: 0, thinking: 0, working: 0, speaking: 0 };   // how visible: 0-1, fades
const lit = [0, 0, 0, 0];
let small = 0;                                  // 1 = the ring is small at the top: then the lines are drawn thicker
let R = 0;                                      // everything below is a share of this radius

function fitRing() {
  const size = canvas.clientWidth * Math.min(2, window.devicePixelRatio || 1);
  canvas.width = canvas.height = Math.round(size);
  R = size / 2;
}

function arc(radius, from, to, colour, alpha, width) {
  if (alpha <= 0.004) return;
  ctx.strokeStyle = `rgba(${colour},${alpha})`; ctx.lineWidth = width * R * (1 + small);
  ctx.beginPath(); ctx.arc(0, 0, radius * R, from, to); ctx.stroke();
}

function glowArc(radius, from, to, colour, alpha, width) {       // wide faint lines under the sharp one
  for (const wide of [5, 4.2, 3.4, 2.7, 2.1, 1.5]) arc(radius, from, to, colour, alpha * 0.07, width * wide);
  arc(radius, from, to, colour, alpha, width);
}

function drawRing(dt) {
  if (!R) return;
  const t = CALM ? 0 : performance.now() / 1000, ease = Math.min(1, dt * 6);
  const active = facts.state === "working" ? (AGENTS[facts.agent] || AGENTS.jarvis).arc : -1;
  for (const name in level) level[name] += ((facts.state === name ? 1 : 0) - level[name]) * ease;
  lit.forEach((value, i) => { lit[i] += ((i === active ? 1 : 0) - value) * ease; });
  small += ((document.body.dataset.scene === "work" ? 1 : 0) - small) * ease;
  const on = 1 - level.off * 0.72, colour = active >= 0 ? ARCS[active].colour : CYAN;

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.translate(R, R);

  const second = new Date().getSeconds();                        // the seconds
  for (let i = 0; i < 60; i++) {
    const a = rad(i * 6 - 90), inner = i % 5 ? 0.945 : 0.92;
    ctx.strokeStyle = `rgba(${CYAN},${(i === second ? 1 : i < second ? 0.6 : 0.17) * on})`;
    ctx.lineWidth = (i % 5 ? 0.007 : 0.011) * R;
    ctx.beginPath(); ctx.moveTo(Math.cos(a) * inner * R, Math.sin(a) * inner * R);
    ctx.lineTo(Math.cos(a) * 0.98 * R, Math.sin(a) * 0.98 * R); ctx.stroke();
  }

  ARCS.forEach((house, i) => {                                   // the houses
    const from = rad(house.angle - 39), to = rad(house.angle + 39);
    arc(0.81, from, to, house.colour, 0.42 * on * (1 - lit[i]), 0.022);
    glowArc(0.81, from, to, house.colour, lit[i], 0.05);
    if (lit[i] > 0.01) for (let k = 0; k < 5; k++) {             // work travels between the middle and the house
      const p = (t * 0.7 + k / 5) % 1, d = (0.56 + p * 0.19) * R, a = rad(house.angle);
      ctx.fillStyle = `rgba(${house.colour},${lit[i] * Math.sin(p * Math.PI)})`;
      ctx.beginPath(); ctx.arc(Math.cos(a) * d, Math.sin(a) * d, (0.013 + small * 0.009) * R, 0, TURN); ctx.fill();
    }
  });

  const breath = 0.42 + 0.014 * Math.sin(t * 1.5);               // the middle: waiting
  glowArc(breath, 0, TURN, CYAN, level.listening * 0.75, 0.012);
  arc(breath - 0.07, 0, TURN, CYAN, level.listening * 0.25, 0.005);

  if (level.hearing > 0.01) for (let i = 0; i < 72; i++) {       // he hears you
    const a = i / 72 * TURN;
    const loud = 0.03 + 0.11 * Math.abs(Math.sin(t * 5.3 + i * 0.9) * Math.sin(t * 3.1 + i * 0.37)) * level.hearing;
    ctx.strokeStyle = `rgba(${CYAN},${level.hearing * 0.95})`; ctx.lineWidth = 0.013 * R;
    ctx.beginPath(); ctx.moveTo(Math.cos(a) * (0.42 - loud) * R, Math.sin(a) * (0.42 - loud) * R);
    ctx.lineTo(Math.cos(a) * (0.42 + loud) * R, Math.sin(a) * (0.42 + loud) * R); ctx.stroke();
  }

  const turning = Math.max(level.thinking, level.working, level.starting);   // thinking, waiting for an agent, starting
  [[0.46, 1.9, 1.5], [0.37, -2.6, 2.3], [0.28, 3.4, 1.1]].forEach(([radius, speed, length]) =>
    glowArc(radius, t * speed, t * speed + length, colour, turning * 0.9, 0.016));

  if (level.speaking > 0.01) for (const [phase, alpha] of [[0, 0.95], [1.7, 0.45], [3.1, 0.25]]) {     // his voice
    ctx.strokeStyle = `rgba(${CYAN},${level.speaking * alpha})`; ctx.lineWidth = 0.012 * R;
    ctx.beginPath();
    for (let i = 0; i <= 180; i++) {
      const a = i / 180 * TURN, swell = 0.55 + 0.45 * Math.sin(t * 4.2 + phase);
      const r = (0.4 + 0.045 * swell * (Math.sin(a * 7 + t * 5 + phase) + 0.6 * Math.sin(a * 12 - t * 7))) * R;
      ctx[i ? "lineTo" : "moveTo"](Math.cos(a) * r, Math.sin(a) * r);
    }
    ctx.stroke();
  }

  if (level.off > 0.01) for (let i = 0; i < 24; i++)             // off
    arc(0.42, rad(i * 15), rad(i * 15 + 7), "185,196,230", level.off * 0.4, 0.008);
}

let last = 0;
function tick(time) {
  requestAnimationFrame(tick);
  const quiet = (facts.state === "listening" || facts.state === "off") && level[facts.state] > 0.99;
  const dt = (time - last) / 1000;
  if (dt < (quiet ? 1 / 16 : 1 / 31)) return;                    // slower while nothing happens: easy on the battery
  last = time;
  drawRing(Math.min(dt, 0.2));
}

// --- 4. LIVE ----------------------------------------------------------------------------------
let said = "";                                  // what he has said of this answer

/** One moment of the real Jarvis (jarvis/core/live.py). */
function moment(event) {
  if (event.kind === "start") said = "", show({ state: "starting", question: "", answer: "" });
  else if (event.kind === "notice") { said = ""; show({ question: "", answer: "" }); }      // he speaks up by himself
  else if (event.kind === "ready") show({ state: "listening", confirm: false });
  else if (event.kind === "hearing" && event.confirm) show({ state: "hearing", confirm: true });      // yes or no? keep the text
  else if (event.kind === "hearing") { said = ""; show({ state: "hearing", confirm: false, question: "", answer: "" }); }
  else if (event.kind === "thinking") show({ state: "thinking" });
  else if (event.kind === "question") { said = ""; agentUsed = false; show({ state: "thinking", confirm: false, question: event.text, answer: "" }); }
  else if (event.kind === "tool") {
    show({ state: "working", agent: AGENTS[event.agent] ? event.agent : "jarvis" });
    village(api => api.play({ role: "tool", tool: event.tool, agent: event.agent, success: true, duration_s: 0 }));
  } else if (event.kind === "say") {
    addWords((said ? " " : "") + event.text, event.seconds * 0.9);
    said += event.text;
    facts.answer = said;                        // already on the screen: show() must not write it again, only clear it later
    show({ state: "speaking" });
  } else if (event.kind === "answer" && !said) show({ state: "speaking", answer: event.text });       // not spoken: text only
}

async function followJarvis() {
  let session = "", next = 0, alive = null;
  for (;;) {
    try {
      const reply = await fetch(`/hud/events?session=${session}&after=${next}&alive=${alive}`);
      if (!reply.ok) throw new Error(reply.status);
      const news = await reply.json();
      mode = news.mode || "listen";
      if (news.alive) news.events.forEach(moment);
      else if (alive !== false || news.events.length) { said = ""; show({ state: "off", question: "", answer: "" }); }
      ({ session, next, alive } = news);
      showSystems();
    } catch {
      alive = null;
      await pause(2);                           // the server is away: launchd brings it back
    }
  }
}

let measured = null;                            // the last answer of /hud/systems; null = the server does not answer

function showSystems() {
  const microphone = facts.state === "off" ? ["idle", "Off"] : facts.state === "starting" ? ["busy", "Starting"]
    : mode === "listen" ? ["ok", "Open"] : mode === "voice" ? ["ok", "On Enter"] : ["idle", "Not used"];
  show({ ...(measured ? { ram: measured.ram, cpu: measured.cpu } : {}), systems: [
    ...(measured ? measured.systems : facts.systems.filter(system => ["Ollama", "SearXNG"].includes(system.name))),
    { name: "Village", status: measured ? "ok" : "down", detail: measured ? "Running" : "Not answering" },
    { name: "Microphone", status: microphone[0], detail: microphone[1] },
  ] });
}

async function followSystems() {
  for (;;) {
    if (!document.hidden) {
      try { const reply = await fetch("/hud/systems"); measured = reply.ok ? await reply.json() : null; }
      catch { measured = null; }
      showSystems();
    }
    await pause(3);
  }
}

// --- 5. DEMO ----------------------------------------------------------------------------------
const pause = seconds => new Promise(done => setTimeout(done, seconds * 1000));
const DEMO = new URLSearchParams(location.search).has("demo");
const HEALTHY = [
  { name: "Ollama", status: "ok", detail: "Running" },
  { name: "SearXNG", status: "ok", detail: "Running" },
  { name: "Village", status: "ok", detail: "Running" },
  { name: "Microphone", status: "ok", detail: "Open" },
];
const searxng = (status, detail) => HEALTHY.map(system => system.name === "SearXNG" ? { ...system, status, detail } : system);
let scene = 0;                                  // goes up with every button: an older scene then stops

async function play(steps) {
  const mine = ++scene;
  for (const [news, seconds] of steps) {
    if (mine !== scene) return;
    show(news);
    if (news.state === "working") village(api => api.play({ role: "tool", tool: "", agent: news.agent, success: true, duration_s: 1 }));
    await pause(seconds);
  }
}

const talk = (question, agent, answer) => [
  [{ state: "hearing", question: "", answer: "" }, 2.4],
  [{ state: "thinking", question }, 1.6],
  ...(agent ? [[{ state: "working", agent }, 2]] : []),          // about as fast as the real Jarvis
  [{ state: "speaking", answer }, 1.2 + answer.split(" ").length * 0.33],
  [{ state: "listening" }, 0],
];
const SCENES = {
  "Market question": talk("What is the Nvidia price?", "market", "Nvidia is up two percent today, sir."),
  "Research question": talk("Who founded Econopolis?", "research", "Econopolis was founded by Geert Noels, sir."),
  "Calendar question": talk("What is on my calendar tomorrow?", "agenda", "Tomorrow you have lunch at noon and football at seven, sir."),
  "Clock question": talk("What time is it?", "jarvis", "It is eight minutes past four, sir."),
  "Small talk": talk("How are you today?", null, "Running smoothly, sir, which is more than one can say for the weather."),
  "SearXNG fails": [
    [{ systems: searxng("busy", "Stopped, restarting") }, 4],
    [{ systems: searxng("ok", "Running") }, 0]],
  "Restart fails": [[{ systems: searxng("down", "Does not restart"), state: "speaking", question: "", answer: "Sir, the web search is down and will not restart." }, 5],
    [{ state: "listening" }, 0]],
  "Jarvis off": [[{ state: "off", question: "", answer: "", systems: HEALTHY.map(system => system.name === "Microphone" ? { ...system, status: "idle", detail: "Off" } : system) }, 0]],
};

function buildDemo() {
  for (const [name, steps] of Object.entries(SCENES)) {
    const button = document.createElement("button");
    button.textContent = name;
    button.onclick = () => play(name === "SearXNG fails" || name === "Restart fails" ? steps : [[{ systems: HEALTHY }, 0], ...steps]);
    $("demo").append(button);
  }
}

showClock();
setInterval(showClock, 1000);
fitRing();
addEventListener("resize", () => { fitRing(); if (CALM) drawRing(1); });
setScene("rest");                               // in case the village was faster than this page
if (DEMO) {
  buildDemo();
  show({ systems: HEALTHY, ram: { used: 5.9, total: 8 }, cpu: 14 });
} else {
  $("demo").remove();
  document.body.dataset.live = "";
  show({ state: "off" });
  followJarvis();
  followSystems();
}
if (!CALM) requestAnimationFrame(tick);
else setInterval(() => drawRing(1), 1000);
