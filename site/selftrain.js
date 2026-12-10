// Self-training with the threshold rule, as in ss.selftrain (scikit-learn's SelfTrainingClassifier):
// y = -1 marks an unlabelled picture; each round fits on everything labelled so far and gives every
// picture whose top probability is > threshold the model's guess. Pseudo-labels are never revised.
import { fit, predictProba } from "./softmax.js";

export function selfTrain(X, y, { alpha = 1, threshold = 0.75, maxIter = 10 } = {}) {
  const transduction = [...y];
  const labeledIter = y.map((v) => (v === -1 ? -1 : 0));
  const known = () => [...transduction.keys()].filter((i) => transduction[i] !== -1);
  let nIter = 0;
  let termination = null;
  while (known().length < y.length && nIter < maxIter) {
    nIter++;
    const idx = known();
    const model = fit(idx.map((i) => X[i]), idx.map((i) => transduction[i]), { alpha });
    const rest = [...transduction.keys()].filter((i) => transduction[i] === -1);
    const P = predictProba(model, rest.map((i) => X[i]));
    let added = 0;
    rest.forEach((i, r) => {
      const top = Math.max(...P[r]);
      if (top > threshold) {
        transduction[i] = model.classes[P[r].indexOf(top)];
        labeledIter[i] = nIter;
        added++;
      }
    });
    if (added === 0) {
      termination = "no_change";
      break;
    }
  }
  if (nIter === maxIter) termination = "max_iter";
  if (known().length === y.length) termination = "all_labeled";
  const idx = known();
  const model = fit(idx.map((i) => X[i]), idx.map((i) => transduction[i]), { alpha });
  return { model, transduction, labeledIter, nIter, termination };
}
