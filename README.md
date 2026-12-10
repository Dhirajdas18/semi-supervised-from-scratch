# Semi-supervised learning from scratch

How well can a model learn handwritten digits when only 50 of the 1,797 pictures have labels? This
repo builds the answer from first principles in NumPy: a softmax classifier, then ways to use the
1,747 unlabelled pictures and to choose which 50 to label. Every model is checked against
scikit-learn on the same data.

**Live lab:** [dhirajdas18.github.io/semi-supervised-from-scratch](https://dhirajdas18.github.io/semi-supervised-from-scratch/):
label digits on a map of all 1,797 and watch the model's guesses for the rest change.

## Features

- [x] Softmax regression: log loss with an L2 penalty, gradient, Hessian, Newton's method; equal to scikit-learn's `LogisticRegression` to 1e-11
- [ ] Self-training: pseudo-labels by confidence threshold or top-k, and the wrong ones that stick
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

## Quick start

```bash
uv sync
uv run pytest -q     # includes the scikit-learn checks and the browser softmax.js check (needs node)
uv run ss report 1   # rebuilds docs/img and docs/data for topic 1
```

```python
from ss import data
from ss.softmax import Softmax

X, y = data.load()            # 1,797 pictures, pixels / 16
idx = data.draw(seed=0)       # which 50 have labels
model = Softmax(alpha=1.0).fit(X[idx], y[idx])
model.predict(X), model.predict_proba(X)
```

## Design

| Module | What it does |
|---|---|
| `ss/softmax.py` | Softmax, log loss, gradient, Hessian, and the `Softmax` classifier (Newton, or gradient descent for comparison) |
| `ss/data.py` | Loads the digits and draws the 50 labelled pictures for a seed |
| `ss/evaluate.py` | Floor, ceiling, stratified folds, and choosing α by cross-validation on the labelled pictures only |
| `ss/report.py`, `ss/cli.py` | `ss report <topic>`: charts and the numbers behind them in `docs/data/` |
| `site/softmax.js` | The same Newton fit in JavaScript for the live lab, tested against the Python model through Node |

- **NumPy only in model code.** scikit-learn is installed only to load the digits, and is used
  otherwise in answer-key tests and comparison dots in charts.
- **The lab's map is for display only.** It is a 2-D principal-component projection; every model
  works on the 64 pixels.
- **Clarity over speed.** Newton builds the full Hessian (650 × 650 for ten digits), fine at this size.

MIT licence.
