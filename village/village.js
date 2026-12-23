/*
village.js - the Jarvis village (Phase 6): Jarvis walks to an agent, the agent works, Jarvis walks back.

Three ways to open it:
- double click village/index.html        demo: you press the buttons, no server and no internet needed
- python -m jarvis.village              live: the village follows the real Jarvis (jarvis/village.py)
- /?hud                                 the background of the Jarvis interface (hud.html): hud.js tells it what to play
                                        and where to look (window.villageApi); it does not follow the log itself

How it works, from top to bottom:
1. SETTINGS   where everything stands, how fast everybody walks
2. MAP        points on the paths + which points are connected (a figure only walks along these lines)
3. FIGURE     one character: walk, talk, stroll
4. EVENTS     playEvent(event) acts out ONE line of the session log. The demo buttons send made-up
              lines; in live mode followJarvis() asks the server twice per second for the real ones.
5. DRAWING    30 times per second: scene, buildings and figures from back to front, glow, bubbles
              While an agent works it shows its work pose (<name>_work: 2x2 cells, 4 frames), if there is one.
6. CAMERA     only for the HUD: glides over the village and zooms in on the house where the work is
*/
"use strict";

// --- 1. SETTINGS ------------------------------------------------------------------------------
const SPRITES = window.SPRITES || {};        // all pictures, from sprites.js (made by build_village.py)
const WIDTH = 1536, HEIGHT = 1274;
const CELL = 96, FEET = 87;                 // one cell of a walk sheet, and the row the feet stand on
const HUD = new URLSearchParams(location.search).has("hud");
const WALK_SPEED = HUD ? 400 : 210, STROLL_SPEED = 75;  // pixels per second (HUD: keep up with the spoken answer)
const WORK_FPS = 3;                         // frames per second of a work pose (4 frames: one loop in 1.3 s)
const MIN_WORK_S = 2.6;                     // a tool takes 0.06-0.7 s: too short to see, so work at least this long
const MAX_WORK_S = 8;
const CALM = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// x = middle, y = bottom of the building (its place from back to front)
const HOUSES = {
  town_hall:   { x: 768,  y: 476,  accent: "#94f3f5", label: "Town hall" },
  library:     { x: 1350, y: 785,  accent: "#b48cff", label: "Library" },
  market:      { x: 186,  y: 785,  accent: "#5ce08a", label: "Market stall" },
  post_office: { x: 335,  y: 1130, accent: "#ff8a3d", label: "Post office" },
};

// Which agent name in the session log belongs to which figure and house.
const AGENTS = {
  market:   { figure: "market",   house: "market" },
  research: { figure: "research", house: "library" },
  agenda:   { figure: "mail",     house: "post_office" },
  mail:     { figure: "mail",     house: "post_office" },
  memory:   { figure: "jarvis",   house: "town_hall" },     // Jarvis does these himself, in the light ring
  jarvis:   { figure: "jarvis",   house: "town_hall" },
};

// --- 2. MAP -----------------------------------------------------------------------------------
const POINTS = {
  hall: [768, 492], north: [768, 590], plaza: [768, 738], ringL: [700, 745], ringR: [838, 745],
  west: [610, 742], westPath: [440, 742], marketCorner: [374, 770], marketRight: [322, 812], marketDoor: [236, 812],
  east: [926, 742], eastPath: [1096, 742], libraryCorner: [1162, 770], libraryLeft: [1212, 812], libraryDoor: [1350, 812],
  southWest: [648, 852], postCorner: [566, 946], postSide: [560, 1090], postRight: [500, 1158], postDoor: [335, 1158],
  southEast: [888, 852], plotCorner: [1010, 966], plot: [1170, 1070], plotRight: [1270, 1040],
};
const LINES = [
  ["hall", "north"], ["north", "plaza"], ["plaza", "ringL"], ["plaza", "ringR"], ["ringL", "west"], ["ringR", "east"],
  ["west", "westPath"], ["westPath", "marketCorner"], ["marketCorner", "marketRight"], ["marketRight", "marketDoor"],
  ["east", "eastPath"], ["eastPath", "libraryCorner"], ["libraryCorner", "libraryLeft"], ["libraryLeft", "libraryDoor"],
  ["ringL", "southWest"], ["southWest", "postCorner"], ["postCorner", "postSide"], ["postSide", "postRight"], ["postRight", "postDoor"],
  ["ringR", "southEast"], ["southEast", "plotCorner"], ["plotCorner", "plot"], ["plot", "plotRight"],
];
const NEIGHBOURS = {};
for (const [a, b] of LINES) {
  (NEIGHBOURS[a] ||= []).push(b);
  (NEIGHBOURS[b] ||= []).push(a);
}
const distance = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);

/** Shortest route over the lines from one point to another (Dijkstra). Returns { path, length }. */
function route(from, to) {
  const best = { [from]: 0 }, previous = {}, open = new Set([from]);
  while (open.size) {
    let here = null;
    for (const name of open) if (here === null || best[name] < best[here]) here = name;
    open.delete(here);
    if (here === to) break;
    for (const next of NEIGHBOURS[here]) {
      const length = best[here] + distance(POINTS[here], POINTS[next]);
      if (!(next in best) || length < best[next]) { best[next] = length; previous[next] = here; open.add(next); }
    }
  }
  const path = [to];
  while (path[0] !== from) path.unshift(previous[path[0]]);
  return { path, length: best[to] };
}

// --- clock: everything waits on game time, so it simply pauses when the tab is hidden -----------
let now = 0;
let waiting = [];
const wait = seconds => new Promise(done => waiting.push({ at: now + seconds, done }));
const pick = list => list[Math.floor(Math.random() * list.length)];

// --- 3. FIGURE --------------------------------------------------------------------------------
class Figure {
  constructor(name, home, strollTo) {
    this.name = name;
    this.home = home;                       // point where it waits for work
    this.strollTo = strollTo;               // points it likes to visit when idle
    this.x = POINTS[home][0]; this.y = POINTS[home][1];
    this.ends = [home, home];               // it stands on the line between these two points
    this.target = null; this.speed = STROLL_SPEED;
    this.direction = 0;                     // row in the sheet: 0 down, 1 left, 2 right, 3 up
    this.walked = 0;
    this.behindCounter = false;             // only for the market agent
    this.task = 0;                          // goes up when a new job starts: an old stroll then stops
    this.working = false;                   // true while it does a job: then the work pose is drawn
    this.bubble = null; this.bubbleUntil = 0;
  }

  say(text, seconds, accent) { this.bubble = { text, accent }; this.bubbleUntil = now + seconds; }

  /** Walk along the paths to a point. Resolves to false when a newer job took over. */
  async goTo(goal, speed) {
    const task = this.task;
    const here = [this.x, this.y];
    const options = this.ends.map(start => {
      const r = route(start, goal);
      return { path: r.path, total: distance(here, POINTS[start]) + r.length };
    });
    const { path } = options[0].total <= options[1].total ? options[0] : options[1];
    let last = path[0];
    for (const point of path) {
      this.ends = point === last ? this.ends : [last, point];
      this.speed = speed;
      await new Promise(done => { this.target = { point: POINTS[point], done }; });
      if (task !== this.task) return false;
      this.ends = [point, point];
      last = point;
    }
    this.direction = 0;
    return true;
  }

  /** Start a new job: whatever it was doing stops here. */
  interrupt() {
    this.task += 1;
    this.working = false;
    if (this.target) { const { done } = this.target; this.target = null; done(); }
    this.behindCounter = false;
    return this.task;
  }

  move(dt) {
    if (!this.target) { this.walked = 0; return; }
    const [tx, ty] = this.target.point, dx = tx - this.x, dy = ty - this.y, left = Math.hypot(dx, dy), step = this.speed * dt;
    if (left > 0.5) this.direction = Math.abs(dx) > Math.abs(dy) * 0.8 ? (dx < 0 ? 1 : 2) : (dy < 0 ? 3 : 0);
    if (left <= step) {
      this.x = tx; this.y = ty;
      const { done } = this.target; this.target = null; done();
    } else {
      this.x += dx / left * step; this.y += dy / left * step; this.walked += step;
    }
  }

  /** Idle life: wait a bit, walk somewhere, wait, come home. Stops as soon as a job starts. */
  async live() {
    const task = this.task, busy = () => task !== this.task;
    while (!busy()) {
      if (this.name === "market") this.behindCounter = true;
      await wait(5 + Math.random() * 12); if (busy()) return;
      this.behindCounter = false;
      if (!await this.goTo(pick(this.strollTo), STROLL_SPEED)) return;
      await wait(2 + Math.random() * 4); if (busy()) return;
      if (!await this.goTo(this.home, STROLL_SPEED)) return;
    }
  }
}

const FIGURES = {
  jarvis:   new Figure("jarvis", "hall", ["plaza", "north", "ringL", "ringR", "plot"]),
  market:   new Figure("market", "marketDoor", ["westPath", "ringL", "marketRight"]),
  research: new Figure("research", "libraryDoor", ["eastPath", "ringR", "plotRight", "libraryLeft"]),
  mail:     new Figure("mail", "postDoor", ["southWest", "postSide", "plotCorner", "plaza"]),
};

// --- 4. EVENTS --------------------------------------------------------------------------------
const WORKING = {                           // what the speech bubble says, per tool or agent
  agenda: "Checking the calendar...", mail: "Sorting the mail...", memory: "Let me write that down...",
  market: "Reading the charts...", research: "Looking it up...",
  calculator: "Doing the maths...", get_time: "Checking the clock...", weather: "Looking at the sky...",
  open_app: "Opening it...", open_item: "Opening it...", quit_app: "Closing it...",
  search_files: "Searching your files...", spotify: "To the jukebox...", volume: "Turning the knob...",
};
const MAX_QUEUE = 3;                        // Jarvis is faster than his legs: drop the oldest jobs when it piles up
const queue = [];
const working = {};                         // house name -> true while somebody works there
let running = false;
let stay = false;

/**
 * Act out one line of the session log:
 * { role: "user" }       sir asked something: Jarvis thinks
 * { role: "tool", tool, agent, success, declined, duration_s }   somebody has to work
 * { role: "assistant" }  the answer is there
 */
function playEvent(event) {
  const jarvis = FIGURES.jarvis;
  if (event.role === "tool") {
    queue.push(event);
    if (queue.length > MAX_QUEUE) queue.shift();
    if (!running) runQueue();
  } else if (!running && event.role === "user") {
    jarvis.say("Hmm, let me think...", 12, HOUSES.town_hall.accent);
  } else if (!running && event.role === "assistant" && jarvis.bubble) {
    jarvis.say("There you are, sir.", 2, HOUSES.town_hall.accent);
  }
}

async function runQueue() {
  running = true;
  const jarvis = FIGURES.jarvis;
  jarvis.interrupt();
  while (queue.length || stay) {            // stay: the HUD keeps him at the house while he speaks
    if (queue.length) await actOut(queue.shift(), jarvis);
    else await wait(0.2);
  }
  running = false;
  if (await jarvis.goTo("hall", WALK_SPEED)) jarvis.live();
}

async function actOut(event, jarvis) {
  const known = AGENTS[event.agent] || AGENTS.jarvis;
  const house = HOUSES[known.house], agent = FIGURES[known.figure], alone = agent === jarvis;
  const seconds = Math.min(MAX_WORK_S, Math.max(MIN_WORK_S, event.duration_s || 0));
  setStatus(`${house.label}: working`);
  jarvis.say("Right away, sir.", 1.8, HOUSES.town_hall.accent);

  if (alone) {
    if (!await jarvis.goTo("plaza", WALK_SPEED)) return;
  } else {
    agent.interrupt();
    const agentReady = agent.goTo(agent.home, WALK_SPEED).then(() => { agent.behindCounter = agent.name === "market"; });
    const visit = { market: "marketRight", library: "libraryLeft", post_office: "postRight" }[known.house];
    await Promise.all([jarvis.goTo(visit, WALK_SPEED), agentReady]);
  }

  working[known.house] = true;
  agent.working = true;
  agent.say(WORKING[event.tool] || WORKING[event.agent] || "On it...", seconds, house.accent);
  await wait(seconds);
  working[known.house] = false;
  agent.working = false;
  const ok = event.success !== false;
  if (event.declined) agent.say("As you wish, sir.", 1.5, house.accent);
  else agent.say(ok ? "Done!" : "That did not work...", 1.5, ok ? house.accent : "#ff6b6b");
  await wait(1.2);
  if (!alone) agent.live();
  setStatus(`${house.label}: ${event.declined ? "cancelled" : ok ? "done" : "failed"}`);
}

// Demo lines: same fields as a real line in logs/session_*.jsonl (numbers made up).
const DEMO = [
  { button: "Agenda",   role: "tool", tool: "agenda",   agent: "agenda",   success: true,  duration_s: 0.06 },
  { button: "Market",   role: "tool", tool: "market",   agent: "market",   success: true,  duration_s: 1.4 },
  { button: "Research", role: "tool", tool: "research", agent: "research", success: true,  duration_s: 4.2 },
  { button: "Memory",   role: "tool", tool: "memory",   agent: "memory",   success: true,  duration_s: 0.01 },
  { button: "Mail (fails)", role: "tool", tool: "mail", agent: "mail",     success: false, duration_s: 10 },
];

/** Live mode: ask the server (jarvis/village.py) for new log lines, twice per second. */
async function followJarvis() {
  let next = "";                            // empty = "start from now": old lines are not played again
  let connected = null;
  for (;;) {
    try {
      const answer = await (await fetch(`/events?after=${next}`)).json();
      next = answer.next;
      if (connected !== true) setStatus("Live: ask Jarvis something");
      connected = true;
      answer.events.forEach(playEvent);
    } catch {
      if (connected !== false) setStatus("Live server stopped: run python -m jarvis.village");
      connected = false;
    }
    await new Promise(done => setTimeout(done, 500));
  }
}

// --- 5. DRAWING -------------------------------------------------------------------------------
const $ = id => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d"), village = $("village");
const images = {};
const setStatus = text => { $("status").textContent = text; };

function loadImages() {
  const names = ["scene", "scene_glow"];
  for (const house in HOUSES) names.push(house, house + "_glow");
  for (const figure in FIGURES) {
    names.push(figure + "_walk");
    if (SPRITES[figure + "_work"]) names.push(figure + "_work");     // optional: no work pose -> the standing cell
  }
  return Promise.all(names.map(name => new Promise((done, fail) => {
    const image = new Image();
    image.onload = () => { images[name] = image; done(); };
    image.onerror = () => fail(new Error(`Cannot load the picture "${name}"`));
    image.src = SPRITES[name] || "data:,";
  })));
}

const STARS = Array.from({ length: 80 }, () => ({ x: Math.random() * WIDTH, y: Math.random() * 120, size: pick([3, 3, 4, 5]), phase: Math.random() * 6 }));
const FIREFLIES = Array.from({ length: 16 }, () => ({ x: 60 + Math.random() * 1416, y: 380 + Math.random() * 820, phase: Math.random() * 60 }));

function drawHouse(name) {
  const house = HOUSES[name], image = images[name], busy = working[name];
  const x = Math.round(house.x - image.width / 2), y = house.y - image.height;
  ctx.drawImage(image, x, y);
  const wave = CALM ? 0.5 : 0.5 + 0.5 * Math.sin(now * (busy ? 7 : 1.6) + house.x);
  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = busy ? 0.35 + 0.65 * wave : 0.05 + 0.25 * wave;
  ctx.drawImage(images[name + "_glow"], x, y);
  if (busy) {                               // soft light around a house where somebody works
    const light = ctx.createRadialGradient(house.x, house.y - 120, 20, house.x, house.y - 120, 270);
    light.addColorStop(0, house.accent + "3c"); light.addColorStop(1, house.accent + "00");
    ctx.fillStyle = light; ctx.globalAlpha = 0.5 + 0.5 * wave;
    ctx.fillRect(house.x - 280, house.y - 400, 560, 560);
  }
  ctx.globalAlpha = 1; ctx.globalCompositeOperation = "source-over";
}

/** Where a figure is drawn: on its spot, or behind the counter of the market stall. */
const spot = figure => figure.behindCounter ? { x: 190, y: 747 } : { x: figure.x, y: figure.y };

function drawFigure(figure) {
  const { x, y } = spot(figure), size = CELL;
  const work = figure.working && !figure.target && images[figure.name + "_work"];
  const frame = work ? (CALM ? 0 : Math.floor(now * WORK_FPS) % 4) : figure.target ? Math.floor(figure.walked / 16) % 4 : 1;
  ctx.save();
  if (figure.behindCounter) {               // the counter hides everything below this line
    ctx.beginPath(); ctx.rect(0, 0, WIDTH, HOUSES.market.y - 73); ctx.clip();
  } else {
    ctx.fillStyle = "rgba(10,14,38,.35)";   // small shadow under the feet
    ctx.beginPath(); ctx.ellipse(x, y, work ? 36 : 22, 7, 0, 0, 7); ctx.fill();
  }
  if (work) ctx.drawImage(work, (frame % 2) * CELL, Math.floor(frame / 2) * CELL, CELL, CELL,
    Math.round(x - size / 2), Math.round(y - FEET), size, size);
  else ctx.drawImage(images[figure.name + "_walk"], frame * CELL, figure.direction * CELL, CELL, CELL,
    Math.round(x - size / 2), Math.round(y - FEET), size, size);
  ctx.restore();
}

function draw() {
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(images.scene, 0, 0);
  for (const star of STARS) {
    ctx.globalAlpha = CALM ? 0.6 : 0.35 + 0.5 * Math.abs(Math.sin(now * 0.5 + star.phase));
    ctx.fillStyle = "#c3cdec"; ctx.fillRect(star.x, star.y, star.size, star.size);
  }
  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = working.town_hall ? 0.9 : CALM ? 0.2 : 0.15 + 0.15 * Math.sin(now * 1.3);
  ctx.drawImage(images.scene_glow, 0, 0);
  ctx.globalAlpha = 1; ctx.globalCompositeOperation = "source-over";

  const layers = Object.keys(HOUSES).map(name => ({ y: HOUSES[name].y, draw: () => drawHouse(name) }));
  for (const figure of Object.values(FIGURES)) {
    layers.push({ y: figure.behindCounter ? HOUSES.market.y + 0.5 : figure.y, draw: () => drawFigure(figure) });
  }
  layers.sort((a, b) => a.y - b.y).forEach(layer => layer.draw());

  if (!CALM) for (const fly of FIREFLIES) {
    const t = now * 0.25 + fly.phase;
    ctx.globalAlpha = Math.max(0, Math.sin(now * 1.1 + fly.phase)) * 0.8; ctx.fillStyle = "#facc6b";
    ctx.fillRect(fly.x + Math.sin(t) * 46, fly.y + Math.cos(t * 1.3) * 30, 4, 4);
  }
  ctx.globalAlpha = 1;
  if (HUD) fadeEdges();
}

/** HUD: the sides of the picture melt into the blurred forest behind it (#backdrop). */
function fadeEdges() {
  const side = 170;
  ctx.globalCompositeOperation = "destination-out";
  for (const [from, to] of [[0, side], [WIDTH, WIDTH - side]]) {
    const fade = ctx.createLinearGradient(from, 0, to, 0);
    fade.addColorStop(0, "#000"); fade.addColorStop(0.3, "rgba(0,0,0,.72)"); fade.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = fade; ctx.fillRect(Math.min(from, to), 0, side, HEIGHT);
  }
  ctx.globalCompositeOperation = "source-over";
}

function drawBubbles() {
  for (const figure of Object.values(FIGURES)) {
    if (figure.bubble && now > figure.bubbleUntil) figure.bubble = null;
    let box = figure.box;
    if (!box) { box = figure.box = document.createElement("div"); box.className = "bubble"; village.append(box); }
    box.hidden = !figure.bubble;
    if (!figure.bubble) continue;
    const { x, y } = spot(figure);
    if (box.textContent !== figure.bubble.text) box.textContent = figure.bubble.text;
    box.style.setProperty("--accent", figure.bubble.accent);
    const half = box.offsetWidth / 2 / village.clientWidth * 100 + 0.5;       // keep it inside the picture
    box.style.left = Math.min(100 - half, Math.max(half, x / WIDTH * 100)) + "%";
    box.style.top = (y - FEET - 10) / HEIGHT * 100 + "%";
  }
}

let lastTime = 0;
function tick(time) {
  requestAnimationFrame(tick);
  const dt = (time - lastTime) / 1000;
  if (dt < pace) return;                    // 30 frames per second is enough, easy on the battery
  lastTime = time;
  now += Math.min(dt, 0.1);
  for (const figure of Object.values(FIGURES)) figure.move(Math.min(dt, 0.1));
  const ready = waiting.filter(w => w.at <= now);
  waiting = waiting.filter(w => w.at > now);
  ready.forEach(w => w.done());
  draw();
  drawBubbles();
}

// --- 6. CAMERA (only in the HUD) ---------------------------------------------------------------
// What the camera looks at (a point in the village), how close, and where on the screen that point must be
// (0-1; the ring is at the top, the text at the bottom, the systems on the left).
const SHOTS = {
  rest:        { x: 768,  y: 637, fit: 1.0,   left: 0.56, top: 0.5 },       // fit 1 = the whole village, whatever the screen
  awake:       { x: 768,  y: 625, fit: 1.12,  left: 0.55, top: 0.5 },
  town_hall:   { x: 768,  y: 750,  zoom: 1.45, left: 0.52, top: 0.63 },     // y = where they stand: above the text
  library:     { x: 1320, y: 815,  zoom: 1.48, left: 0.67, top: 0.65 },
  market:      { x: 215,  y: 815,  zoom: 1.48, left: 0.4,  top: 0.65 },
  post_office: { x: 360,  y: 1160, zoom: 1.45, left: 0.42, top: 0.65 },
};
const GLIDE_S = 0.55;                       // how lazy the camera is: larger = slower, more filmic
const camera = { x: 768, y: 637, zoom: 0.7, left: 0.56, top: 0.5 };
const speed = { x: 0, y: 0, zoom: 0, left: 0, top: 0 };
let shot = "rest", pace = 1 / 31, cameraTime = 0;

/** Where the camera wants to be now. While Jarvis is still walking to the house it keeps him in the picture. */
function wanted() {
  const goal = SHOTS[shot], jarvis = FIGURES.jarvis, stage = $("stage");
  if (goal.fit) {
    const wide = stage.clientWidth / WIDTH, high = stage.clientHeight / HEIGHT;
    return { ...goal, zoom: goal.fit * Math.min(wide, high) / Math.max(wide, high) };
  }
  if (!HOUSES[shot] || working[shot] || !jarvis.target || !running) return goal;
  const between = (a, b) => a + (b - a) * 0.4;
  return { ...goal, x: between(jarvis.x, goal.x), y: between(jarvis.y - 60, goal.y), zoom: goal.zoom * 0.92 };
}

function moveCamera(dt) {                   // a spring without bouncing: starts softly, stops softly
  const goal = wanted(), stiff = 2 / GLIDE_S;
  for (const key in camera) {
    if (CALM) { camera[key] = goal[key]; continue; }
    const away = camera[key] - goal[key], push = (speed[key] + stiff * away) * dt, fade = 1 / (1 + stiff * dt + 0.48 * (stiff * dt) ** 2);
    speed[key] = (speed[key] - stiff * push) * fade;
    camera[key] = goal[key] + (away + push) * fade;
  }
  const stage = $("stage"), scale = Math.max(stage.clientWidth / WIDTH, stage.clientHeight / HEIGHT) * camera.zoom;
  let top = camera.top * stage.clientHeight - camera.y * scale;
  top = Math.min(0, Math.max(stage.clientHeight * 0.8 - HEIGHT * scale, top));   // never above the village; below it a
                                                                                 // little: that part is dark for the text
  village.style.transform = `translate(${camera.left * stage.clientWidth - camera.x * scale}px,${top}px) scale(${scale})`;
}

function cameraTick(time) {                 // every screen refresh: the picture itself changes 30 times per second at most
  requestAnimationFrame(cameraTick);
  const dt = Math.min((time - cameraTime) / 1000, 0.05);
  cameraTime = time;
  moveCamera(dt);
}

if (HUD) window.villageApi = {
  ready: false,
  play: playEvent,                          // one line of the session log
  look(name) { shot = SHOTS[name] ? name : (AGENTS[name] || AGENTS.jarvis).house; },      // a shot, or an agent
  pace(framesPerSecond) { pace = 1 / (framesPerSecond + 1); },
  stay(yes) { stay = yes; },
  busy: () => Object.values(working).some(Boolean) || queue.length > 0,
};

function fitVillage() {                     // as large as possible without cutting anything off
  if (HUD) { village.style.width = WIDTH + "px"; return; }      // the camera does the rest
  const stage = $("stage");
  village.style.width = Math.floor(Math.min(stage.clientWidth, stage.clientHeight * WIDTH / HEIGHT)) + "px";
}

function buildControls() {
  for (const { button, ...line } of DEMO) {
    const b = document.createElement("button");
    b.textContent = button; b.onclick = () => playEvent(line);
    $("buttons").append(b);
  }
  const houseLine = { town_hall: 3, market: 1, library: 2, post_office: 0 };
  for (const [name, house] of Object.entries(HOUSES)) {                       // the houses are clickable too
    const b = document.createElement("button"), { width, height } = images[name], { button, ...line } = DEMO[houseLine[name]];
    b.className = "house"; b.title = house.label; b.setAttribute("aria-label", house.label);
    b.style.cssText = `left:${(house.x - width / 2) / WIDTH * 100}%;top:${(house.y - height) / HEIGHT * 100}%;width:${width / WIDTH * 100}%;height:${height / HEIGHT * 100}%`;
    b.onclick = () => playEvent(line);
    village.append(b);
  }
  let auto = false;
  $("auto").onclick = async () => {
    auto = !auto; $("auto").setAttribute("aria-pressed", auto);
    if (!auto || $("auto").dataset.on) return;
    $("auto").dataset.on = "1";
    while (auto) { if (!running) { const { button, ...line } = pick(DEMO); playEvent(line); } await wait(6); }
    delete $("auto").dataset.on;
  };
}

loadImages().then(() => {
  buildControls();
  fitVillage();
  addEventListener("resize", fitVillage);
  Object.values(FIGURES).forEach(figure => figure.live());
  requestAnimationFrame(tick);
  if (HUD) {
    const backdrop = document.createElement("div");
    backdrop.id = "backdrop"; backdrop.style.backgroundImage = `url(${SPRITES.scene})`;
    $("stage").prepend(backdrop);
    requestAnimationFrame(cameraTick); window.villageApi.ready = true; parent.postMessage("village ready", location.origin);
  } else if (["127.0.0.1", "localhost"].includes(location.hostname)) followJarvis();
}).catch(error => {
  $("stage").innerHTML = '<p id="error"></p>';
  $("error").textContent = `${error.message}. Run "python build_village.py" in the Jarvis folder, then reload this page.`;
});
