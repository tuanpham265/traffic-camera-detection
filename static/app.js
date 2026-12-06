// The page: a video source (camera, demo video or file) -> one frame at a time to the server -> boxes on the frame.
const COLORS = {"person": "#1f77b4", "bicycle": "#17becf", "car": "#2ca02c", "motorcycle": "#ff7f0e",
                "bus": "#9467bd", "truck": "#d62728", "traffic light": "#e377c2"};
const WIDTH = 640;                                   // each frame is scaled to 640 pixels wide before sending
const video = document.getElementById("video");
const view = document.getElementById("view");
const frame = document.createElement("canvas");      // the frame on its way to the server
let socket = null, running = false, connections = 0, sentAt = 0, times = [];

async function start(kind, file) {
  stop();
  if (kind === "camera") {
    video.srcObject = await navigator.mediaDevices.getUserMedia({video: {width: 1280, height: 720}});
  } else {
    video.src = kind === "demo" ? "/static/traffic.webm" : URL.createObjectURL(file);
    video.loop = true;
  }
  await video.play();
  running = true;
  connect();
}

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${scheme}://${location.host}/ws`);
  socket = ws;
  document.getElementById("connections").textContent = ++connections;
  ws.onopen = send;
  ws.onmessage = (event) => {
    const answer = JSON.parse(event.data);
    show(answer, performance.now() - sentAt);
    send();                                          // the next frame leaves when the answer has arrived
  };
  ws.onclose = () => {                               // closed by a time limit or a restart: open a new one
    if (running && socket === ws) setTimeout(connect, 1000);
  };
}

function send() {
  frame.width = WIDTH;
  frame.height = Math.round(WIDTH * video.videoHeight / video.videoWidth);
  frame.getContext("2d").drawImage(video, 0, 0, frame.width, frame.height);
  frame.toBlob((jpeg) => {
    sentAt = performance.now();
    if (socket && socket.readyState === WebSocket.OPEN) socket.send(jpeg);
  }, "image/jpeg", 0.8);
}

function show(answer, trip) {
  view.width = frame.width;
  view.height = frame.height;
  const ctx = view.getContext("2d");
  ctx.drawImage(frame, 0, 0);                        // the frame that the boxes belong to
  ctx.lineWidth = 2;
  ctx.font = "13px Segoe UI, Arial";
  for (const b of answer.boxes || []) {
    const [x1, y1, x2, y2] = b.box;
    ctx.strokeStyle = ctx.fillStyle = COLORS[b.label];
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const text = `${b.label} ${b.score.toFixed(2)}`;
    ctx.fillRect(x1, y1 - 16, ctx.measureText(text).width + 6, 16);
    ctx.fillStyle = "white";
    ctx.fillText(text, x1 + 3, y1 - 4);
  }
  const now = performance.now();
  times = times.filter((t) => now - t < 2000).concat(now);          // answers of the last two seconds
  document.getElementById("fps").textContent = (times.length / 2).toFixed(1);
  document.getElementById("server").textContent = `${answer.ms} ms`;
  document.getElementById("trip").textContent = `${trip.toFixed(0)} ms`;
  document.getElementById("counts").innerHTML = Object.keys(COLORS).map((name) =>
    `<tr><td><span class="swatch" style="background:${COLORS[name]}"></span>${name}</td>` +
    `<td class="n">${(answer.counts || {})[name] || 0}</td></tr>`).join("");
}

function stop() {
  running = false;
  if (socket) socket.close();
  socket = null;
  if (video.srcObject) video.srcObject.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  video.pause();
}

document.getElementById("camera").onclick = () => start("camera");
document.getElementById("demo").onclick = () => start("demo");
document.getElementById("file").onchange = (e) => start("file", e.target.files[0]);
document.getElementById("stop").onclick = stop;
