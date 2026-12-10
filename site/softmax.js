// Softmax regression for the browser lab: the same objective and Newton rules as ss/softmax.py.
// loss = -sum_i log p(true class) + alpha/2 * ||W||^2, intercepts unpenalised.
// Parameters are one flat array, per class c: [W_c0 .. W_c(d-1), b_c].

function probs(theta, k, d, x) {
  const z = new Float64Array(k);
  let max = -Infinity;
  for (let c = 0; c < k; c++) {
    let s = theta[c * (d + 1) + d];
    for (let j = 0; j < d; j++) s += theta[c * (d + 1) + j] * x[j];
    z[c] = s;
    if (s > max) max = s;
  }
  let sum = 0;
  for (let c = 0; c < k; c++) sum += (z[c] = Math.exp(z[c] - max));
  for (let c = 0; c < k; c++) z[c] /= sum;
  return z;
}

function loss(theta, k, d, X, t, alpha) {
  let f = 0;
  for (let i = 0; i < X.length; i++) {
    let max = -Infinity;
    const z = new Float64Array(k);
    for (let c = 0; c < k; c++) {
      let s = theta[c * (d + 1) + d];
      for (let j = 0; j < d; j++) s += theta[c * (d + 1) + j] * X[i][j];
      z[c] = s;
      if (s > max) max = s;
    }
    let sum = 0;
    for (let c = 0; c < k; c++) sum += Math.exp(z[c] - max);
    f -= z[t[i]] - max - Math.log(sum);
  }
  for (let c = 0; c < k; c++)
    for (let j = 0; j < d; j++) f += 0.5 * alpha * theta[c * (d + 1) + j] ** 2;
  return f;
}

// Gradient and Hessian together (one pass over the rows).
function derivatives(theta, k, d, X, t, alpha) {
  const p = k * (d + 1);
  const g = new Float64Array(p);
  const H = new Float64Array(p * p);
  const v = new Float64Array(p);
  for (let i = 0; i < X.length; i++) {
    const P = probs(theta, k, d, X[i]);
    const xa = [...X[i], 1];
    for (let c = 0; c < k; c++) {
      const r = P[c] - (t[i] === c ? 1 : 0);
      for (let a = 0; a <= d; a++) {
        g[c * (d + 1) + a] += r * xa[a];
        v[c * (d + 1) + a] = P[c] * xa[a];
      }
    }
    // Only nonzero pixels contribute (about half of each digit is blank); fill the upper triangle
    // here and mirror it below. 2.6x faster at 1,500 rows; probabilities move by ~1e-15.
    const nz = [];
    for (let a = 0; a <= d; a++) if (xa[a] !== 0) nz.push(a);
    const idx = [];
    for (let c = 0; c < k; c++) for (const a of nz) idx.push(c * (d + 1) + a);
    for (let u = 0; u < idx.length; u++) {
      const q = idx[u];
      const vq = v[q];
      if (vq === 0) continue;
      for (let w = u; w < idx.length; w++) H[q * p + idx[w]] -= vq * v[idx[w]];
    }
    for (let c = 0; c < k; c++) {
      const o = c * (d + 1);
      for (let u = 0; u < nz.length; u++) {
        const a = nz[u];
        const w = P[c] * xa[a];
        if (w === 0) continue;
        for (let z = u; z < nz.length; z++) H[(o + a) * p + o + nz[z]] += w * xa[nz[z]];
      }
    }
  }
  for (let q = 0; q < p; q++) for (let s = 0; s < q; s++) H[q * p + s] = H[s * p + q];
  for (let c = 0; c < k; c++)
    for (let j = 0; j < d; j++) {
      const q = c * (d + 1) + j;
      g[q] += alpha * theta[q];
      H[q * p + q] += alpha;
    }
  return { g, H };
}

// Solve A x = rhs for symmetric positive definite A (Cholesky, in place on a copy).
function solveSPD(A, rhs, p) {
  const L = Float64Array.from(A);
  for (let j = 0; j < p; j++) {
    let s = L[j * p + j];
    for (let m = 0; m < j; m++) s -= L[j * p + m] ** 2;
    const ljj = Math.sqrt(s);
    L[j * p + j] = ljj;
    for (let i = j + 1; i < p; i++) {
      let u = L[i * p + j];
      for (let m = 0; m < j; m++) u -= L[i * p + m] * L[j * p + m];
      L[i * p + j] = u / ljj;
    }
  }
  const x = Float64Array.from(rhs);
  for (let i = 0; i < p; i++) {
    for (let m = 0; m < i; m++) x[i] -= L[i * p + m] * x[m];
    x[i] /= L[i * p + i];
  }
  for (let i = p - 1; i >= 0; i--) {
    for (let m = i + 1; m < p; m++) x[i] -= L[m * p + i] * x[m];
    x[i] /= L[i * p + i];
  }
  return x;
}

export function fit(X, y, { alpha = 1, tol = 1e-10, maxIter = 100 } = {}) {
  const classes = [...new Set(y)].sort((a, b) => a - b);
  const k = classes.length;
  const d = X[0].length;
  const p = k * (d + 1);
  const t = y.map((v) => classes.indexOf(v));
  let theta = new Float64Array(p);
  let f = loss(theta, k, d, X, t, alpha);
  let nIter = 0;
  for (; nIter < maxIter; nIter++) {
    const { g, H } = derivatives(theta, k, d, X, t, alpha);
    let gmax = 0;
    for (const v of g) gmax = Math.max(gmax, Math.abs(v));
    if (gmax < tol) break;
    // H is singular along a common intercept shift u; adding u u^T leaves the step unchanged.
    for (let c = 0; c < k; c++)
      for (let e = 0; e < k; e++) H[(c * (d + 1) + d) * p + e * (d + 1) + d] += 1 / k;
    const step = solveSPD(H, g.map((v) => -v), p);
    let gs = 0;
    for (let q = 0; q < p; q++) gs += g[q] * step[q];
    const judge = -gs > 1e-12 * Math.abs(f); // below rounding the loss cannot judge the step
    let s = 1;
    let next;
    let f2;
    for (;;) {
      next = theta.map((v, q) => v + s * step[q]);
      f2 = loss(next, k, d, X, t, alpha);
      if (!judge || f2 <= f + 1e-4 * s * gs || s < 1e-10) break;
      s /= 2;
    }
    theta = next;
    f = f2;
  }
  const W = [];
  const b = [];
  for (let c = 0; c < k; c++) {
    W.push(Array.from(theta.subarray(c * (d + 1), c * (d + 1) + d)));
    b.push(theta[c * (d + 1) + d]);
  }
  const mean = b.reduce((u, v) => u + v, 0) / k;
  return { classes, W, b: b.map((v) => v - mean), nIter };
}

export function predictProba(model, X) {
  const k = model.classes.length;
  return X.map((x) => {
    const z = model.W.map((w, c) => w.reduce((s, v, j) => s + v * x[j], model.b[c]));
    const max = Math.max(...z);
    const e = z.map((v) => Math.exp(v - max));
    const sum = e.reduce((u, v) => u + v, 0);
    return e.slice(0, k).map((v) => v / sum);
  });
}

export function predict(model, X) {
  return predictProba(model, X).map((row) => model.classes[row.indexOf(Math.max(...row))]);
}
