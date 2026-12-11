import { fit, predict } from "./softmax.js";

const map = document.getElementById("map");
const ctx = map.getContext("2d");
const digit = document.getElementById("digit").getContext("2d");
const readout = document.getElementById("readout");
const css = getComputedStyle(document.documentElement);
const color = (name) => css.getPropertyValue(name).trim();

const [data, t1] = await Promise.all(
  ["data/digits_map.json", "data/t1.json"].map(async (u) => (await fetch(u)).json()),
);
const X = data.pixels.map((row) => row.map((v) => v / 16)); // same scaling as ss.data.load
const n = X.length;
const labelled = new Set();
let guess = null; // predicted digit per picture, or null before any label
let focus = null; // picture shown in the side panel
let cursor = null; // keyboard cursor in canvas pixels
let size = { w: 0, h: 0 };
const models = document.getElementById("models");
const chosen = () => models.querySelector("input:checked").value; // softmax, selftrain, propagation or spreading
let worker = null;
let busy = false; // a worker job (self-training, propagation, spreading, suggestion) is running
function startWorker() {
  worker = new Worker("lab-worker.js", { type: "module" });
  worker.postMessage({ X });
}
startWorker();
let seq = 0; // the latest worker job; older answers are ignored
let pseudo = null; // { transduction, labeledIter } from the latest self-training, or null

// Map coordinates to canvas pixels, with a margin so edge dots are not clipped.
const xs = data.xy.map((p) => p[0]);
const ys = data.xy.map((p) => p[1]);
const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
const pos = (i) => {
  const m = 14;
  return [m + ((xs[i] - x0) / (x1 - x0)) * (size.w - 2 * m), m + ((y1 - ys[i]) / (y1 - y0)) * (size.h - 2 * m)];
};

function nearest(px, py, within = 14) {
  let best = null;
  let bd = within * within;
  for (let i = 0; i < n; i++) {
    const [x, y] = pos(i);
    const d = (x - px) ** 2 + (y - py) ** 2;
    if (d < bd) [best, bd] = [i, d];
  }
  return best;
}

function resize() {
  const dpr = window.devicePixelRatio || 1;
  const r = map.getBoundingClientRect();
  size = { w: r.width, h: r.height };
  map.width = Math.round(r.width * dpr);
  map.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

function draw() {
  ctx.clearRect(0, 0, size.w, size.h);
  const none = "#b9c4ce";
  for (let i = 0; i < n; i++) {
    if (labelled.has(i)) continue;
    const [x, y] = pos(i);
    ctx.fillStyle = guess === null ? none : guess[i] === data.y[i] ? color("--c0") : color("--c1");
    ctx.beginPath();
    ctx.arc(x, y, 2.6, 0, 2 * Math.PI);
    ctx.fill();
    if (pseudo && pseudo.labeledIter[i] > 0) {
      ctx.strokeStyle = pseudo.transduction[i] === data.y[i] ? color("--c0") : color("--c1");
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
  ctx.font = '600 10px "Instrument Sans", system-ui, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const i of labelled) {
    const [x, y] = pos(i);
    ctx.fillStyle = color("--ink");
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(String(data.y[i]), x, y + 0.5);
  }
  if (focus !== null) {
    const [x, y] = pos(focus);
    ctx.strokeStyle = color("--ink");
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, 2 * Math.PI);
    ctx.stroke();
  }
  if (cursor) {
    ctx.strokeStyle = color("--muted");
    ctx.lineWidth = 1;
    ctx.strokeRect(cursor[0] - 6, cursor[1] - 6, 12, 12);
  }
}

function show(i) {
  focus = i;
  const img = digit.createImageData(8, 8);
  data.pixels[i ?? 0].forEach((v, j) => {
    const g = i === null ? 255 : Math.round(255 - (v / 16) * (255 - 28)); // ink on white
    img.data.set([g, g, g, 255], j * 4);
  });
  digit.putImageData(img, 0, 0);
  document.getElementById("f-index").textContent = i === null ? "point at a dot" : `#${i}${labelled.has(i) ? " (labelled)" : ""}`;
  document.getElementById("f-true").textContent = i === null ? "–" : data.y[i];
  document.getElementById("f-guess").textContent = i === null || guess === null || labelled.has(i) ? "–" : guess[i];
  draw();
}

function refit() {
  const idx = [...labelled];
  pseudo = null;
  seq++;
  random1.disabled = idx.length === n;
  suggestBtn.disabled = idx.length === 0 || idx.length === n;
  if (idx.length === 0) {
    guess = null;
  } else {
    const model = fit(idx.map((i) => X[i]), idx.map((i) => data.y[i]), { alpha: 1 });
    guess = predict(model, X);
  }
  const rest = [...Array(n).keys()].filter((i) => !labelled.has(i));
  const pct = (v) => `${(100 * v).toFixed(1)}%`;
  const ref = `For comparison: 50 random labels give ${pct(t1.floor.mean)} on average (${pct(t1.floor.min)} to ${pct(t1.floor.max)} over 20 draws); all 1,797 labels give ${pct(t1.ceiling.mean)}.`;
  if (guess === null) {
    readout.textContent = `No labels yet. ${ref}`;
  } else {
    if (rest.length === 0) {
      readout.textContent = `All ${n.toLocaleString()} pictures labelled: nothing left to guess. ${ref}`;
      show(focus);
      return;
    }
    const right = rest.filter((i) => guess[i] === data.y[i]).length;
    const digits = new Set(idx.map((i) => data.y[i])).size;
    readout.textContent = `${idx.length} labelled (${digits} of 10 digits). Right on ${right.toLocaleString()} of the ${rest.length.toLocaleString()} others: ${pct(right / rest.length)}. ${ref}`;
    const plain = right / rest.length;
    if (chosen() !== "softmax") {
      const what = chosen() === "selftrain" ? "Self-training" : "Spreading labels along the graph";
      readout.textContent = `${what} from ${idx.length} labels… (a few seconds)`;
      busy = true;
      worker.postMessage({ seq, model: chosen(), y: data.y.map((v, i) => (labelled.has(i) ? v : -1)) });
      worker.onmessage = ({ data: r }) => {
        if (r.seq !== seq) return;
        busy = false;
        if (chosen() === "propagation" || chosen() === "spreading") {
          guess = r.transduction;
          const acc = rest.filter((i) => guess[i] === data.y[i]).length / rest.length;
          const when = r.converged ? `settled after ${r.nIter} round${r.nIter === 1 ? "" : "s"}` : `stopped at the ${r.nIter.toLocaleString()}-round limit`;
          const name = chosen() === "propagation" ? "Label propagation" : "Label spreading";
          const over = r.overruled ? ` It overruled ${r.overruled} of your labels.` : "";
          readout.textContent = `${idx.length} labelled. ${name} ${when}. Accuracy on the other ${rest.length.toLocaleString()}: ${pct(acc)} vs ${pct(plain)} with softmax alone.${over}`;
          show(focus);
          return;
        }
        pseudo = r;
        guess = predict(r.model, X);
        const added = r.labeledIter.filter((v) => v > 0).length;
        const wrong = r.labeledIter.filter((v, i) => v > 0 && r.transduction[i] !== data.y[i]).length;
        const acc = rest.filter((i) => guess[i] === data.y[i]).length / rest.length;
        readout.textContent = `${idx.length} labelled. Self-training added ${added.toLocaleString()} pseudo-labels in ${r.nIter} round${r.nIter === 1 ? "" : "s"}; ${wrong.toLocaleString()} of them wrong. Accuracy on the other ${rest.length.toLocaleString()}: ${pct(acc)} vs ${pct(plain)} without self-training.`;
        show(focus);
      };
    }
  }
  show(focus);
}

let pending = false; // one refit at a time: clicks during a fit are folded into the next one

function change(fn) {
  if (busy) {
    // a job for the old labels would still run its full few seconds: stop it instead of queueing
    worker.terminate();
    startWorker();
    busy = false;
  }
  fn();
  suggestBtn.disabled = labelled.size === 0 || labelled.size === n; // before the deferred refit
  draw();
  if (pending) return;
  pending = true;
  readout.textContent = "Fitting…";
  requestAnimationFrame(() =>
    setTimeout(() => {
      pending = false;
      refit();
    }),
  ); // let "Fitting…" paint before the work
}

function toggle(i) {
  if (i === null) return;
  change(() => (labelled.has(i) ? labelled.delete(i) : labelled.add(i)));
  focus = i;
}

function randomUnlabelled() {
  const rest = [...Array(n).keys()].filter((i) => !labelled.has(i));
  return rest.length ? rest[Math.floor(Math.random() * rest.length)] : null;
}

map.addEventListener("pointermove", (e) => {
  const r = map.getBoundingClientRect();
  const i = nearest(e.clientX - r.left, e.clientY - r.top);
  if (i !== null && i !== focus) show(i);
});
map.addEventListener("click", (e) => {
  const r = map.getBoundingClientRect();
  toggle(nearest(e.clientX - r.left, e.clientY - r.top));
});
map.addEventListener("keydown", (e) => {
  const steps = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, -8], ArrowDown: [0, 8] };
  if (steps[e.key]) {
    e.preventDefault();
    cursor ??= [size.w / 2, size.h / 2];
    cursor = [Math.min(size.w, Math.max(0, cursor[0] + steps[e.key][0])), Math.min(size.h, Math.max(0, cursor[1] + steps[e.key][1]))];
    show(nearest(cursor[0], cursor[1], 40) ?? focus);
  } else if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    toggle(focus);
  }
});
map.addEventListener("blur", () => {
  cursor = null;
  draw();
});

document.getElementById("random50").addEventListener("click", () =>
  change(() => {
    labelled.clear();
    while (labelled.size < 50) labelled.add(randomUnlabelled());
  }),
);
const random1 = document.getElementById("random1");
random1.addEventListener("click", () => {
  const i = randomUnlabelled();
  if (i !== null) change(() => labelled.add(i));
});
document.getElementById("clear").addEventListener("click", () => change(() => labelled.clear()));
const suggestBtn = document.getElementById("suggest");
suggestBtn.addEventListener("click", () => {
  if (busy) {
    worker.terminate(); // a job for the same labels would only delay the suggestion
    startWorker();
  }
  const mine = ++seq;
  busy = true;
  readout.textContent = "Finding the picture the model is least sure about…";
  worker.postMessage({ seq: mine, model: "suggest", y: data.y.map((v, i) => (labelled.has(i) ? v : -1)) });
  worker.onmessage = ({ data: r }) => {
    if (r.seq !== mine) return;
    busy = false;
    if (r.index < 0) {
      readout.textContent = "Nothing left to suggest: every picture is labelled.";
      return;
    }
    show(r.index);
    const pct = (p) => `${Math.round(100 * p)}%`;
    const why = r.blank
      ? `none of your ${labelled.size} labels has reached it yet through the 7-neighbour links`
      : `label spreading is torn between ${r.top[0][0]} (${pct(r.top[0][1])}) and ${r.top[1]?.[0] ?? "–"} (${pct(r.top[1]?.[1] ?? 0)})`;
    readout.textContent = `Least sure: picture #${r.index}, shown on the right and marked on the map; ${why}. Click it to label it.`;
  };
});
models.addEventListener("change", () => {
  for (const li of document.querySelectorAll(".key .ring")) li.hidden = chosen() !== "selftrain";
  change(() => {});
});

new ResizeObserver(resize).observe(map);
refit();
for (const b of document.querySelectorAll(".buttons button")) b.disabled = false; // data loaded
suggestBtn.disabled = labelled.size === 0;
models.disabled = false;
