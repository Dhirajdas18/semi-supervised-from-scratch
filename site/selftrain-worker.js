// Self-training takes a few seconds on 1,797 pictures: run it off the main thread so the page
// stays responsive. The pixels arrive once; each job sends the labels (-1 = unlabelled).
import { selfTrain } from "./selftrain.js";

let X = null;
onmessage = ({ data }) => {
  if (data.X) X = data.X;
  else postMessage({ seq: data.seq, ...selfTrain(X, data.y, { alpha: 1, threshold: 0.75, maxIter: 10 }) });
};
