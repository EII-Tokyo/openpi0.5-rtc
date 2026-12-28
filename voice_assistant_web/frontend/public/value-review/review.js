const find = (id) => document.getElementById(id);
const picker = find("recordings");
const chart = find("chart");
const plot = find("plot");
const cursor = find("cursor");
const cameraButtons = [...document.querySelectorAll("[data-camera]")];
const layouts = [...document.querySelectorAll(".layouts a")];
const params = new URLSearchParams(location.search);
const cameraLayout = layouts.find((link) => link.dataset.layout === params.get("layout")) ?? layouts[0];
document.documentElement.dataset.layout = cameraLayout.dataset.layout;
cameraLayout.setAttribute("aria-current", "page");
const api = "/api/value-monitor";
const date = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Tokyo", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit",
  hourCycle: "h23",
});
const clock = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Tokyo", hour: "2-digit", minute: "2-digit", second: "2-digit", fractionalSecondDigits: 3,
});
const count = new Intl.NumberFormat("zh-CN");

let recordings = [];
let current;
let points = [];
let selected = 0;
let chartBounds;
let viewport;
let loadedPhoto;
let photoRequest;
let photoTimer;
let playTimer;
let playing = false;
let generation = 0;

async function get(path, signal) {
  const response = await fetch(api + path, { signal, cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function elapsed(seconds, precise = false) {
  const ms = Math.max(0, Math.round(seconds * 1000));
  const base = [Math.floor(ms / 60000), Math.floor(ms / 1000) % 60].map((v) => String(v).padStart(2, "0")).join(":");
  return precise ? `${base}.${String(ms % 1000).padStart(3, "0")}` : base;
}

function chosenTime() {
  return points[selected]?.observed_unix - current.recording.started_unix;
}

function addNode(parent, tag, attributes, label) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (label !== undefined) node.textContent = label;
  parent.append(node);
}

function draw() {
  plot.replaceChildren();
  if (!current || !points.length) {
    chartBounds = undefined;
    cursor.replaceChildren();
    return;
  }
  const duration = current.recording.ended_unix - current.recording.started_unix;
  const width = Math.max(chart.clientWidth, 1);
  const height = Math.max(chart.clientHeight, 1);
  const box = { left: 44, right: width - 13, top: 13, bottom: height - 29 };
  const [from, until] = viewport ?? [0, Math.max(1, duration)];
  const visible = points.filter((point) => point.time >= from && point.time <= until);
  const values = visible.flatMap((point) => [point.value, point.q]).filter(Number.isFinite);
  const low = values.length ? Math.min(...values) : -1;
  const high = values.length ? Math.max(...values) : 0;
  const margin = Math.max((high - low) * 0.10, 0.025);
  const min = low - margin;
  const max = high + margin;
  const x = (time) => box.left + (box.right - box.left) * (time - from) / (until - from);
  const y = (score) => box.bottom - (box.bottom - box.top) * (score - min) / (max - min);
  chartBounds = { ...box, from, until, x, y };
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = min + (max - min) * tick / 4;
    const at = y(value);
    addNode(plot, "line", { x1: box.left, x2: box.right, y1: at, y2: at, class: "gridline" });
    addNode(plot, "text", { x: box.left - 7, y: at + 4, "text-anchor": "end" }, value.toFixed(2));
  }
  const ticks = width < 550 ? 4 : 7;
  for (let tick = 0; tick <= ticks; tick += 1) {
    const time = from + (until - from) * tick / ticks;
    const at = x(time);
    addNode(plot, "line", { x1: at, x2: at, y1: box.top, y2: box.bottom, class: "gridline" });
    addNode(plot, "text", { x: at, y: height - 8, "text-anchor": tick === ticks ? "end" : "middle" }, elapsed(time));
  }
  for (const [field, name] of [["value", "v"], ["q", "q"]]) {
    let path = "";
    let lastTime = -Infinity;
    for (const point of visible) {
      if (!Number.isFinite(point[field])) {
        lastTime = -Infinity;
        continue;
      }
      const px = x(point.time);
      const py = y(point[field]);
      if (point.time - lastTime > 0.65) {
        path += `M${px.toFixed(2)},${py.toFixed(2)}`;
        addNode(plot, "circle", { cx: px, cy: py, r: 1.3, class: `${name}-dot` });
      } else {
        path += `L${px.toFixed(2)},${py.toFixed(2)}`;
      }
      lastTime = point.time;
    }
    addNode(plot, "path", { d: path, class: `trace ${name}-trace` });
  }
  drawCursor();
}

function drawCursor() {
  cursor.replaceChildren();
  const point = points[selected];
  if (!chartBounds || !point || point.time < chartBounds.from || point.time > chartBounds.until) return;
  const { x, y, top, bottom } = chartBounds;
  const at = x(point.time);
  addNode(cursor, "line", { x1: at, x2: at, y1: top, y2: bottom, class: "locator" });
  for (const [field, name] of [["value", "v"], ["q", "q"]]) {
    if (Number.isFinite(point[field])) {
      addNode(cursor, "circle", { cx: at, cy: y(point[field]), r: 4, class: `${name}-dot` });
    }
  }
}

function resetPhotos() {
  photoRequest?.abort();
  clearTimeout(photoTimer);
  loadedPhoto = undefined;
  for (const camera of cameraButtons) {
    const image = camera.querySelector("img");
    image.hidden = true;
    image.removeAttribute("src");
  }
}

function showPhoto(id) {
  if (loadedPhoto === id || !id) return;
  resetPhotos();
  find("photo-caption").textContent = "正在读取该帧…";
  const request = new AbortController();
  photoRequest = request;
  photoTimer = setTimeout(async () => {
    try {
      const frame = await get(`/frame?id=${id}`, request.signal);
      if (request.signal.aborted || points[selected]?.id !== id) return;
      for (const camera of cameraButtons) {
        const image = camera.querySelector("img");
        const photo = frame.photos[camera.dataset.camera];
        if (photo) {
          image.src = `data:image/png;base64,${photo}`;
          image.hidden = false;
        }
      }
      loadedPhoto = id;
      find("photo-caption").textContent = `${clock.format(frame.observed_unix * 1000)} JST`;
    } catch (error) {
      if (!request.signal.aborted) find("photo-caption").textContent = "画面读取失败，可切换帧后重试。";
    }
  }, 25);
}

function stop() {
  playing = false;
  clearTimeout(playTimer);
  find("play").textContent = "播放";
  find("play").setAttribute("aria-pressed", "false");
}

function move(index, photo = true) {
  selected = Math.min(Math.max(index, 0), Math.max(0, points.length - 1));
  const point = points[selected];
  find("value").textContent = Number.isFinite(point?.value) ? point.value.toFixed(5) : "—";
  find("q").textContent = Number.isFinite(point?.q) ? point.q.toFixed(5) : "—";
  const delta = Number.isFinite(point?.q) ? point.q - point.value : null;
  find("delta").textContent = delta === null ? "—" : `${delta > 0 ? "+" : ""}${delta.toFixed(5)}`;
  find("clock").textContent = point ? elapsed(point.time, true) : "00:00.000";
  find("frame-number").textContent = point ? `${count.format(selected + 1)} / ${count.format(points.length)}` : "—";
  find("scrub").max = Math.max(0, points.length - 1);
  find("scrub").value = selected;
  find("scrub").disabled = points.length < 2;
  find("prev").disabled = !point || selected === 0;
  find("next").disabled = !point || selected >= points.length - 1;
  find("play").disabled = points.length < 2;
  find("zoom").disabled = points.length < 2;
  find("alignment").textContent = Number.isFinite(point?.q)
    ? `动作 #${point.first_step}–${point.last_step} · 对齐 ${point.alignment_ms.toFixed(1)} ms · 跨度 ${point.horizon_ms.toFixed(0)} ms`
    : "Q 使用对应画面之后连续 50 步实际下发的动作。";
  if (viewport && point && (point.time < viewport[0] || point.time > viewport[1])) zoomIn(point.time);
  else drawCursor();
  if (point && photo) showPhoto(point.id);
}

function schedule() {
  if (!playing || selected + 1 >= points.length) {
    stop();
    return;
  }
  const delay = (points[selected + 1].time - points[selected].time) * 1000;
  playTimer = setTimeout(() => {
    move(selected + 1);
    schedule();
  }, Math.min(600, Math.max(125, delay)));
}

function zoomIn(time) {
  const end = current.recording.ended_unix - current.recording.started_unix;
  const left = Math.max(0, Math.min(end - 30, time - 15));
  viewport = [left, Math.min(end, left + 30)];
  draw();
}

const statusNames = {
  complete: "Q 已评分", scoring: "正在补算 Q", queued: "Q 等待评分", paused_for_robot: "真机运行中，Q 已暂停",
  error: "Q 评分中断", not_scored: "Q 未计算",
};

async function selectRecording(id, refresh = false) {
  const ticket = refresh ? generation : ++generation;
  if (!refresh) {
    stop();
    resetPhotos();
    viewport = undefined;
    find("zoom").textContent = "查看局部";
    find("status").textContent = "正在加载曲线…";
    find("photo-caption").textContent = "选择曲线上的点查看画面";
    points = [];
    move(0);
    draw();
    for (const link of layouts) link.href = `?layout=${link.dataset.layout}&rollout=${encodeURIComponent(id)}`;
    history.replaceState(null, "", cameraLayout.href);
  }
  try {
    const payload = await get(`/recording?rollout=${encodeURIComponent(id)}`);
    if (ticket !== generation) return;
    const { recording, completed, eligible, status } = payload;
    current = payload;
    points = payload.points.map((point) => ({ ...point, time: point.observed_unix - recording.started_unix }));
    find("error").hidden = true;
    find("record-meta").textContent = [
      `${date.format(recording.started_unix * 1000)} JST`, elapsed(recording.ended_unix - recording.started_unix),
      `${count.format(recording.recorded_steps)} 步已录制`, recording.policy_step ? `策略 ${count.format(recording.policy_step)} 步` : null,
    ].filter(Boolean).join(" · ");
    find("status").textContent = points.length
      ? [`V ${count.format(points.length)} 帧`, `${statusNames[status] ?? status}${eligible ? ` ${count.format(completed)} / ${count.format(eligible)} 帧` : ""}`].join(" · ")
      : "无存档评分";
    find("empty").hidden = points.length > 0;
    draw();
    move(refresh ? selected : 0, !refresh);
  } catch (error) {
    if (ticket !== generation) return;
    find("error").hidden = false;
    find("error").textContent = `读取录像评分失败（${error.message}）。`;
  }
}

async function loadRecordings() {
  recordings = await get("/recordings");
  const selectedId = picker.value || params.get("rollout");
  picker.replaceChildren();
  for (const entry of recordings) {
    const label = `${date.format(entry.started_unix * 1000)} · ${elapsed(entry.ended_unix - entry.started_unix)}`;
    picker.add(new Option(label + (entry.value_count ? "" : " · 无评分"), entry.id));
  }
  if (!recordings.length) {
    picker.add(new Option("没有录像"));
    picker.disabled = true;
    return;
  }
  picker.disabled = false;
  picker.value = recordings.some((entry) => entry.id === selectedId) ? selectedId : recordings[0].id;
  if (!current) await selectRecording(picker.value);
}

picker.addEventListener("change", () => selectRecording(picker.value));
find("scrub").addEventListener("input", (event) => { stop(); move(Number(event.target.value)); });
find("prev").addEventListener("click", () => { stop(); move(selected - 1); });
find("next").addEventListener("click", () => { stop(); move(selected + 1); });
find("play").addEventListener("click", () => {
  if (playing) {
    stop();
    return;
  }
  if (selected === points.length - 1) move(0);
  playing = true;
  find("play").textContent = "暂停";
  find("play").setAttribute("aria-pressed", "true");
  schedule();
});
find("zoom").addEventListener("click", () => {
  if (viewport) {
    viewport = undefined;
    find("zoom").textContent = "查看局部";
    draw();
  } else {
    zoomIn(chosenTime());
    find("zoom").textContent = "查看全程";
  }
});
chart.addEventListener("click", (event) => {
  if (!chartBounds || !points.length) return;
  const { left, right, from, until } = chartBounds;
  const x = event.clientX - chart.getBoundingClientRect().left;
  const time = from + (until - from) * Math.max(0, Math.min(1, (x - left) / (right - left)));
  const index = points.reduce((best, point, i) => (
    Math.abs(point.time - time) < Math.abs(points[best].time - time) ? i : best
  ), 0);
  stop();
  move(index);
});
for (const button of cameraButtons) {
  if (cameraLayout.dataset.layout !== "cameras") button.tabIndex = -1;
  button.addEventListener("click", () => {
    if (cameraLayout.dataset.layout !== "cameras") return;
    for (const camera of cameraButtons) camera.setAttribute("aria-pressed", String(camera === button));
  });
}
new ResizeObserver(draw).observe(chart);
move(0);
loadRecordings().catch((error) => {
  find("error").hidden = false;
  find("error").textContent = `读取录像列表失败（${error.message}）。`;
});
setInterval(() => {
  if (current && current.recording.id === picker.value
      && ["scoring", "paused_for_robot", "queued"].includes(current.status)) {
    selectRecording(picker.value, true);
  }
}, 5000);
setInterval(() => loadRecordings().catch(() => {}), 30000);
