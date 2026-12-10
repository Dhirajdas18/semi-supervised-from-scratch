# Semi-supervised learning from scratch

How well can a model learn handwritten digits when only 50 of the 1,797 pictures have labels? This
repo builds the answer from first principles in NumPy: a softmax classifier, then ways to use the
1,747 unlabelled pictures and to choose which 50 to label. Every model is checked against
scikit-learn on the same data.

**Live lab:** [dhirajdas18.github.io/semi-supervised-from-scratch](https://dhirajdas18.github.io/semi-supervised-from-scratch/):
label digits on a map of all 1,797 and watch the model's guesses for the rest change, or switch on
self-training and see which pseudo-labels go wrong.

## Features

- [x] Softmax regression: log loss with an L2 penalty, gradient, Hessian, Newton's method; equal to scikit-learn's `LogisticRegression` to 1e-11
- [x] Self-training: pseudo-labels by confidence threshold or top-k, and the wrong ones that stick; same pseudo-labels as scikit-learn's `SelfTrainingClassifier` on 40 of 40 runs
- [ ] Label propagation: an affinity graph (RBF or nearest neighbours) with labels clamped
- [ ] Label spreading: a normalised graph with soft clamping
- [ ] Active learning: ask for the label the model is least sure about (least confidence, margin, entropy)
- [ ] Putting it together: accuracy against number of labels for every method

**Rules for every number here.** The 1,747 hidden labels are used only to score, never to choose a
setting. Each result is the mean and range over 20 random draws of the 50, never one lucky draw.

## Findings

### Softmax turns scores into probabilities, and log loss grades them

For each picture $x$ (64 pixel values scaled to 0–1), every digit $k$ gets a score
$z_k = w_k \cdot x + b_k$. Softmax turns the ten scores into probabilities, and the model is fitted
by making the true digits likely while keeping the weights small:

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}, \qquad
L(W, b) = -\sum_i \log p_{y_i}(x_i) + \frac{\alpha}{2}\lVert W \rVert^2$$

The intercepts $b$ are not penalised. This is the exact objective scikit-learn's
`LogisticRegression(alpha=α)` minimises.

### Newton's method reaches the minimum in 7 steps; gradient descent needs 844 to get within 0.1%

<a href="docs/img/t1_convergence.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t1_convergence.png"><img src="docs/img/t1_convergence.gif" alt="Loss above the minimum against iteration on a log scale: Newton drops to the rounding floor in 7 steps, gradient descent is still about 1e-5 above after 3,000"></picture></a>

The gradient says which way is downhill; the Hessian (second derivatives) also says how far.
Newton's step solves $H\,\Delta = -g$, and near the minimum each step roughly doubles the number of
correct digits.

- One subtlety: shifting all ten intercepts by the same amount changes no probability, so $H$ is
  singular in that direction. Adding that direction back to $H$ (it is orthogonal to the gradient)
  makes the system solvable without changing the step.
- Close to the minimum the loss can no longer tell a good step from a bad one (the drop is below
  rounding error), so there the full Newton step is taken without the usual step-halving check.

### It matches scikit-learn to 1e-11

Over the 20 draws, the largest gap to `LogisticRegression(solver="newton-cholesky")` is
1.3e-11 in a weight and 2.4e-11 in a probability, and the floor accuracy is identical on all 20 draws. (The default `lbfgs`
solver stops about 1e-6 short of the minimum, so it is not used as the answer key.)

### 50 labels: 78.5% on average, from 70.9% to 86.9% depending on which 50

<a href="docs/img/t1_floor.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t1_floor.png"><img src="docs/img/t1_floor.gif" alt="Accuracy on the 1,747 unlabelled pictures for 20 random draws of 50 labels, between 70.9% and 86.9% with a mean of 78.5%; with all labels, cross-validated accuracy is 96.8%"></picture></a>

- **Floor:** softmax fitted on 50 random labels, scored on the other 1,747: mean 78.5%, range
  70.9–86.9%. The draw alone moves accuracy by 16 points.
- **Ceiling:** with all 1,797 labels, 5-fold stratified cross-validation gives 96.8% (folds
  96.3–97.2%). Scoring the 1,747 after training on them would only measure memory.
- One draw in 20 missed a digit entirely; the model can never guess a digit it has not seen.
- The gap the later methods try to close: 18 points.

### Choosing α from the 50 labels alone gets within 1 point of cheating

<a href="docs/img/t1_alpha.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t1_alpha.png"><img src="docs/img/t1_alpha.gif" alt="Mean accuracy against penalty strength alpha: flat near 82% for alpha 0.01 to 0.1, 78.5% at 1, then falling to 18% at 100; choosing alpha by cross-validation on each draw's 50 gives 80.8%"></picture></a>

The penalty α (default 1) trades fit for simplicity. Picking it by accuracy on the 1,747 would use
the very labels being hidden, a common leak in semi-supervised results.

- Picked honestly, by 5-fold cross-validation on each draw's own 50, from the grid 0.01–100 fixed
  in advance: **80.8%**.
- Picked with the hidden labels (not allowed): 81.8% at α = 0.01. The leak would overstate by 1.0
  point.
- The default α = 1 penalises too hard for so few pictures: 78.5%. The floor above uses it because
  it was fixed in advance, before any result was seen.

### Self-training: the model labels its own most confident guesses

Fit on the labelled pictures, predict the rest, and give each picture the model is sure about its
guess as a label (a **pseudo-label**). Refit on real plus pseudo-labels and repeat. With the
threshold rule, picture $i$ is pseudo-labelled in a round when

$$\max_k p_k(x_i) > \tau, \qquad \text{pseudo-label} = \arg\max_k p_k(x_i)$$

with $\tau = 0.75$. The other rule, top-$k$, takes the 10 most confident pictures each round.
Both stop after 10 rounds, when nothing passes, or when everything is labelled, and a pseudo-label
is never taken back. All settings are scikit-learn's defaults, fixed before any result was seen.

### It is wrong more and more often, and the wrong labels stay

<a href="docs/img/t2_rounds.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t2_rounds.png"><img src="docs/img/t2_rounds.gif" alt="Pseudo-labels added per round, mean of 20 draws. Threshold 0.75: 287 in round 1 with 1% wrong, 424 in round 2 with 7% wrong, then fewer each round with the wrong share rising to 90% by round 10. Top 10: 10 per round, almost all right"></picture></a>

- **Threshold 0.75:** round 1 adds 287 pictures, 1% of them wrong. Each refit trusts the last
  round's mistakes, so the share wrong climbs to 25% in round 3 and 90% by round 10. In total
  1,499 pseudo-labels, 455 wrong (30%). This is **confirmation bias**: an early mistake becomes
  training data, and the model grows confident in more mistakes like it.
- **Top 10:** 100 pseudo-labels over 10 rounds and only about 1 wrong, yet see below.

### It loses to the 50-label floor on every draw

<a href="docs/img/t2_gain.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t2_gain.png"><img src="docs/img/t2_gain.gif" alt="Accuracy minus the floor on the same draw for 20 draws: threshold 0.75 between minus 30 and minus 1 points, mean minus 15.1; top 10 between minus 8 and minus 1 points, mean minus 3.8; no draw above zero"></picture></a>

Each dot compares self-training with plain softmax on the **same** 50 labels, so the luck of the
draw cancels out.

| Rule | Accuracy on the 1,747 | Change vs floor (same draw) | Draws better |
|---|---|---|---|
| none (floor) | 78.5% | | |
| threshold 0.75 | 63.4% (47.0–82.7%) | −15.1 points (−29.7 to −1.3) | 0 of 20 |
| top 10 | 74.7% (66.5–82.7%) | −3.8 points (−7.7 to −1.4) | 0 of 20 |

- **Why top 10 still hurts with 99% right labels:** the most confident pictures are almost all the
  same, easiest digit. On average 96.7% of a draw's 100 pseudo-labels go to one digit (draw 0:
  98 of 100 are 4s), so the model learns that digit is common and guesses it too often elsewhere.
  Right labels in the wrong mix still mislead.
- Here the model's confidence is not a good guide to being right, which is what self-training
  relies on.

### Other thresholds (shown only; not used to pick)

<a href="docs/img/t2_threshold.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t2_threshold.png"><img src="docs/img/t2_threshold.gif" alt="Mean accuracy against threshold: 79.9% at 0.5, falling to 55.1% at 0.8, then rising back to the 78.5% floor at 0.99 where nothing is pseudo-labelled"></picture></a>

From 79.9% at 0.5 down to 55.1% at 0.8, and back to the floor (78.5%) at 0.99, where no picture
passes. 0.5 is 1.3 points above the floor on average, but choosing it this way would use the
hidden labels, so the headline stays at the default 0.75.

### Same pseudo-labels as scikit-learn

On all 20 draws × both rules (40 runs), the pseudo-labels, the round each was added, the number
of rounds and the stop reason equal `SelfTrainingClassifier` wrapped around
`LogisticRegression(solver="newton-cholesky")`; final probabilities differ by at most 1.1e-11. No
run had two confidences tied within 1e-9 at the cut, where rounding could swap a picture in or out.

## Quick start

```bash
uv sync
uv run pytest -q     # includes the scikit-learn checks and the browser softmax.js check (needs node)
uv run ss report 1   # rebuilds docs/img and docs/data for topic 1
uv run ss report 2   # topic 2: self-training (about a minute)
```

```python
import numpy as np

from ss import data
from ss.softmax import Softmax

X, y = data.load()            # 1,797 pictures, pixels / 16
idx = data.draw(seed=0)       # which 50 have labels
model = Softmax(alpha=1.0).fit(X[idx], y[idx])
model.predict(X), model.predict_proba(X)

from ss.selftrain import SelfTraining
y_partial = np.full(len(y), -1)   # -1 = unlabelled
y_partial[idx] = y[idx]
st = SelfTraining(threshold=0.75).fit(X, y_partial)
st.transduction_, st.labeled_iter_, st.predict(X)
```

## Design

| Module | What it does |
|---|---|
| `ss/softmax.py` | Softmax, log loss, gradient, Hessian, and the `Softmax` classifier (Newton, or gradient descent for comparison) |
| `ss/data.py` | Loads the digits and draws the 50 labelled pictures for a seed |
| `ss/selftrain.py` | `SelfTraining`: threshold or top-k pseudo-labelling around `Softmax`, with scikit-learn's rules |
| `ss/evaluate.py` | Floor, ceiling, stratified folds, choosing α by cross-validation on the labelled pictures only, and self-training scored against the floor on the same draw |
| `ss/report.py`, `ss/cli.py` | `ss report <topic>`: charts and the numbers behind them in `docs/data/` |
| `site/softmax.js`, `site/selftrain.js` | The same Newton fit and self-training in JavaScript for the live lab (self-training runs in a Web Worker), tested against the Python models through Node |

- **NumPy only in model code.** scikit-learn is installed only to load the digits, and is used
  otherwise in answer-key tests and comparison dots in charts.
- **The lab's map is for display only.** It is a 2-D principal-component projection; every model
  works on the 64 pixels.
- **Clarity over speed.** Newton builds the full Hessian (650 × 650 for ten digits), fine at this size.

MIT licence.
