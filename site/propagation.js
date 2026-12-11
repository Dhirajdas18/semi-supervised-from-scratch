// Label propagation on the k-nearest-neighbour graph, as in ss.propagation (scikit-learn's
// LabelPropagation with hard clamping). The lab uses the kNN graph, not RBF, for cost: 7 numbers
// per row instead of 1,797, so a round is fast in the browser. Not chosen by score.

// The k nearest pictures of each picture, itself first, ties broken by picture index.
// Squared distances are exact here: pixels are multiples of 1/16.
export function knnGraph(X, k) {
  const n = X.length;
  const out = new Int32Array(n * k);
  const d = new Float64Array(n);
  const order = [...Array(n).keys()];
  for (let i = 0; i < n; i++) {
    const xi = X[i];
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let p = 0; p < xi.length; p++) s += (xi[p] - X[j][p]) ** 2;
      d[j] = s;
    }
    d[i] = -1; // self first, even next to a duplicate picture
    order.sort((a, b) => d[a] - d[b] || a - b);
    for (let m = 0; m < k; m++) out[i * k + m] = order[m];
  }
  return out;
}

// y = -1 marks an unlabelled picture. Each round: every picture takes the mean of its k
// neighbours' rows, rows are rescaled to sum to 1, labelled pictures are reset to their label.
// Stops when the total change is below tol (checked before each round) or after maxIter rounds.
export function propagate(neighbours, k, y, { maxIter = 1000, tol = 1e-3 } = {}) {
  const n = y.length;
  const classes = [...new Set(y.filter((v) => v !== -1))].sort((a, b) => a - b);
  const C = classes.length;
  let F = new Float64Array(n * C);
  y.forEach((v, i) => {
    if (v !== -1) F[i * C + classes.indexOf(v)] = 1;
  });
  const fixed = F.slice();
  let prev = new Float64Array(n * C);
  let nIter = maxIter;
  let converged = false;
  for (let it = 0; it < maxIter; it++) {
    let diff = 0;
    for (let q = 0; q < F.length; q++) diff += Math.abs(F[q] - prev[q]);
    if (diff < tol) {
      nIter = it;
      converged = true;
      break;
    }
    prev = F;
    F = new Float64Array(n * C);
    for (let i = 0; i < n; i++) {
      if (y[i] !== -1) {
        for (let c = 0; c < C; c++) F[i * C + c] = fixed[i * C + c];
        continue;
      }
      let sum = 0;
      for (let c = 0; c < C; c++) {
        let s = 0;
        for (let m = 0; m < k; m++) s += prev[neighbours[i * k + m] * C + c] / k;
        F[i * C + c] = s;
        sum += s;
      }
      if (sum !== 0) for (let c = 0; c < C; c++) F[i * C + c] /= sum;
    }
  }
  const transduction = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let best = 0;
    for (let c = 1; c < C; c++) if (F[i * C + c] > F[i * C + best]) best = c;
    transduction[i] = classes[best]; // an all-zero row (no path to a label) gets classes[0]
  }
  return { transduction, nIter, converged };
}

// Label spreading on the same graph, as in ss.spreading (scikit-learn's LabelSpreading): links to
// self dropped, each link i -> j weighted 1 / sqrt(d_i d_j) where d counts how many other pictures
// list a picture (0 becomes 1). Each round: F = alpha * (weighted sum of neighbours' rows) +
// (1 - alpha) * given label. Labelled pictures are not reset, so the neighbours can overrule one.
export function spread(neighbours, k, y, { alpha = 0.2, maxIter = 30, tol = 1e-3 } = {}) {
  const n = y.length;
  const classes = [...new Set(y.filter((v) => v !== -1))].sort((a, b) => a - b);
  const C = classes.length;
  const deg = new Float64Array(n);
  for (let i = 0; i < n; i++) for (let m = 1; m < k; m++) deg[neighbours[i * k + m]] += 1;
  const s = deg.map((d) => 1 / Math.sqrt(d === 0 ? 1 : d));
  let F = new Float64Array(n * C);
  y.forEach((v, i) => {
    if (v !== -1) F[i * C + classes.indexOf(v)] = 1;
  });
  const given = F.map((v) => (1 - alpha) * v);
  let prev = new Float64Array(n * C);
  let nIter = maxIter;
  let converged = false;
  for (let it = 0; it < maxIter; it++) {
    let diff = 0;
    for (let q = 0; q < F.length; q++) diff += Math.abs(F[q] - prev[q]);
    if (diff < tol) {
      nIter = it;
      converged = true;
      break;
    }
    prev = F;
    F = given.slice();
    for (let i = 0; i < n; i++) {
      for (let m = 1; m < k; m++) { // m = 0 is the picture itself: no self-link
        const j = neighbours[i * k + m];
        const w = alpha * s[i] * s[j];
        for (let c = 0; c < C; c++) F[i * C + c] += w * prev[j * C + c];
      }
    }
  }
  const transduction = new Int32Array(n);
  let overruled = 0;
  for (let i = 0; i < n; i++) {
    let best = 0;
    let sum = 0;
    for (let c = 0; c < C; c++) {
      if (F[i * C + c] > F[i * C + best]) best = c;
      sum += F[i * C + c];
    }
    if (sum !== 0) for (let c = 0; c < C; c++) F[i * C + c] /= sum; // beliefs: rows sum to 1
    transduction[i] = classes[best];
    if (y[i] !== -1 && transduction[i] !== y[i]) overruled++;
  }
  return { transduction, nIter, converged, overruled, beliefs: F, classes };
}

// The unlabelled picture (y = -1) the model is least sure about, as ss.active.query with
// entropy: highest -sum p log p; a row nothing has reached (all zeros) comes first; ties go to
// the lower index. Returns -1 when every picture is labelled.
export function suggest(beliefs, C, y) {
  let best = -1;
  let bestU = -Infinity;
  for (let i = 0; i < y.length; i++) {
    if (y[i] !== -1) continue;
    let u = 0;
    let sum = 0;
    for (let c = 0; c < C; c++) {
      const p = beliefs[i * C + c];
      sum += p;
      if (p > 0) u -= p * Math.log(p);
    }
    if (sum === 0) u = Infinity;
    if (u > bestU) {
      best = i;
      bestU = u;
    }
  }
  return best;
}
