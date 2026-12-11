// Self-training (a few seconds), label propagation and label spreading run off the main thread so the page stays
// responsive. The pixels arrive once; each job sends the model and the labels (-1 = unlabelled).
import { knnGraph, propagate, spread } from "./propagation.js";
import { selfTrain } from "./selftrain.js";

const K = 7;
let X = null;
let graph = null; // the 7-nearest-neighbour graph, built the first time a graph model is asked for
onmessage = ({ data }) => {
  if (data.X) {
    X = data.X;
  } else if (data.model === "propagation") {
    graph ??= knnGraph(X, K);
    postMessage({ seq: data.seq, ...propagate(graph, K, data.y, { maxIter: 1000, tol: 1e-3 }) });
  } else if (data.model === "spreading") {
    graph ??= knnGraph(X, K);
    postMessage({ seq: data.seq, ...spread(graph, K, data.y, { alpha: 0.2, maxIter: 30, tol: 1e-3 }) });
  } else {
    postMessage({ seq: data.seq, ...selfTrain(X, data.y, { alpha: 1, threshold: 0.75, maxIter: 10 }) });
  }
};
