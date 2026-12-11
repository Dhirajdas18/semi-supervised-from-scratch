# Semi-supervised learning from scratch

How well can a model learn handwritten digits when only 50 of the 1,797 pictures have labels? This
repo builds the answer from first principles in NumPy: a softmax classifier, then ways to use the
1,747 unlabelled pictures and to choose which 50 to label. Every model is checked against
scikit-learn on the same data.

**Live lab:** [dhirajdas18.github.io/semi-supervised-from-scratch](https://dhirajdas18.github.io/semi-supervised-from-scratch/):
label digits on a map of all 1,797 and watch the model's guesses for the rest change, or pick
self-training (see which pseudo-labels go wrong), label propagation or label spreading (see labels
spread to neighbouring pictures), or press "Suggest next" to be shown the picture the model is
least sure about.

## Features

- [x] Softmax regression: log loss with an L2 penalty, gradient, Hessian, Newton's method; equal to scikit-learn's `LogisticRegression` to 1e-11
- [x] Self-training: pseudo-labels by confidence threshold or top-k, and the wrong ones that stick; same pseudo-labels as scikit-learn's `SelfTrainingClassifier` on 40 of 40 runs
- [x] Label propagation: an affinity graph (RBF or nearest neighbours) with labels clamped; same answers as scikit-learn's `LabelPropagation` on 40 of 40 runs
- [x] Label spreading: a normalised graph with soft clamping; same answers as scikit-learn's `LabelSpreading` on 40 of 40 runs
- [x] Active learning: ask for the label the model is least sure about (least confidence, margin, entropy); same picks as scikit-learn's digits active-learning example
- [x] Putting it together: accuracy against number of labels (10 to 200) for every method, and how many random labels 50 asked-for labels are worth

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

### Label propagation: labels flow along a graph of similar pictures

Join every picture to the pictures that look like it, then let the 50 labels flow along those
links. Each picture holds ten numbers $F_i$ (how much it believes each digit). Two graphs, both
with scikit-learn's default settings, fixed in advance:

- **7 nearest neighbours:** $W_{ij} = 1$ if $j$ is one of the 7 pictures closest to $i$ (itself
  included), else 0.
- **RBF:** every pair is joined with weight $W_{ij} = e^{-\gamma \lVert x_i - x_j \rVert^2}$,
  $\gamma = 20$.

Each row is divided by its sum, $T = W / \sum_j W_{ij}$, so one round is a weighted average of
what the neighbours believe. Every round:

$$F \leftarrow T F, \qquad \text{each row rescaled to sum to 1}, \qquad F_L \leftarrow Y_L$$

The last step (**hard clamping**) puts the 50 labelled rows back to their true one-hot rows, so
the real labels never fade. It stops when the total change in $F$ drops below 0.001, or after 1,000
rounds, and each picture takes the digit it believes most. The rounds head
for a fixed point that can also be solved in one go (with $U$ the unlabelled pictures, $L$ the
labelled):

$$F_U = (I - T_{UU})^{-1}\, T_{UL}\, Y_L$$

### The nearest-neighbour graph gains 12 points on 19 of 20 draws

<a href="docs/img/t3_gain.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t3_gain.png"><img src="docs/img/t3_gain.gif" alt="Accuracy minus the floor on the same draw for 20 draws: 7 nearest neighbours between minus 0.7 and plus 26.3 points, mean plus 12.0, 19 of 20 above zero; RBF gamma 20 between minus 0.1 and plus 9.9 points, mean plus 4.5, 19 of 20 above zero"></picture></a>

| Graph | Accuracy on the 1,747 | Change vs floor (same draw) | Draws better | Settled before 1,000 rounds |
|---|---|---|---|---|
| none (floor) | 78.5% | | | |
| 7 nearest neighbours | 90.5% (81.4–97.1%) | +12.0 points (−0.7 to +26.3) | 19 of 20 | 2 of 20 |
| RBF, γ = 20 | 83.0% (78.4–88.5%) | +4.5 points (−0.1 to +9.9) | 19 of 20 | 13 of 20 |

- Unlike self-training, the method never trusts the model's confidence: a picture's label comes
  from the pictures that look like it. Handwritten digits of the same kind sit close together, so
  that works here.
- The nearest-neighbour graph is directed (picture $i$ listening to $j$ does not mean $j$ listens
  to $i$). On average 14.9 pictures per draw have no path to any labelled picture: they keep an
  all-zero row and get the first digit by default.
- The closed form reaches 90.3% on the nearest-neighbour graph, close to the 90.5% after 1,000
  rounds.

### Round by round

<a href="docs/img/t3_iterations.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t3_iterations.png"><img src="docs/img/t3_iterations.gif" alt="Left: mean accuracy against round on a log scale. 7 nearest neighbours climbs from 23.5% after round 1 to a peak of 94.3% at round 14, then drifts down to 90.5% at round 1,000; RBF gamma 20 sits at 83.0% from round 1. Right: total change per round for each draw; RBF lines drop below the 0.001 stop line on 13 draws, nearest-neighbour lines mostly stay above it until round 1,000"></picture></a>

- **7 nearest neighbours:** after round 1 only pictures linked straight to a labelled one have
  any belief; the rest hold zeros and default to the first digit, hence 23.5%. Accuracy reaches
  89.7% by round 5, peaks at 94.3% at round 14, then drifts down to 90.5% by round 1,000. Stopping
  at the peak would add about 4 points, but that round can only be found with the hidden labels, so
  the headline keeps scikit-learn's stop rule. Only 2 of 20 draws get under the stop line before
  the 1,000-round limit.
- **RBF, γ = 20:** 83.0% after the first round, and it stays there (next section).

### RBF with γ = 20 copies the nearest labelled picture

With γ = 20 a picture's weight on itself is almost everything: the median self-weight in $T$ is
0.999999998. One round then gives each unlabelled picture a row that is tiny, and the rescaling
blows it back up to sum to 1. What is left is the label of whichever labelled picture is closest,
because that weight dwarfs all others. On every draw, at least 99.8% of the 1,747 get the same
label as their single nearest labelled picture. The next rounds change almost nothing, so the stop
rule ends the run early (after 2 rounds on 4 draws) or creeps along to 1,000 rounds. Where the
rounds would end up if left to run is unknown: with $T$ this close to the identity,
$I - T_{UU}$ is singular to 64-bit floating point, the closed-form solve returns huge negative
"beliefs", and the code refuses to report it.

### Other graph settings (shown only; not used to pick)

<a href="docs/img/t3_sweep.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t3_sweep.png"><img src="docs/img/t3_sweep.gif" alt="Mean accuracy against RBF gamma: 12.7% at 0.25, 57.6% at 1, 88.0% at 5, 83.0% at 20 and 50; against nearest neighbours k: 38.2% at 3, 91.9% at 5, 90.5% at 7, 90.2% at 10, 87.9% at 15"></picture></a>

γ = 5 (88.0%) and k = 5 (91.9%) score higher than the defaults, but choosing them this way would
use the hidden labels, so the headline stays at γ = 20 and k = 7. Small γ and small k both
collapse: at γ = 0.25 accuracy is 12.7%, at k = 3 it is 38.2%.

### Same answers as scikit-learn

On all 20 draws × both graphs (40 runs), the number of rounds and every picture's label equal
`LabelPropagation`; the belief rows are identical to the last bit. No run stopped within 1e-9 of
the tolerance, where rounding could shift the stop by a round. One detail: 46 of the 1,797
pictures have their 7th and 8th nearest neighbours at exactly the same distance. We break such ties
by picture index; scikit-learn's search breaks them its own way, so its nearest-neighbour graph
differs on some of those 46 rows. The exact check therefore feeds our graph to scikit-learn;
scikit-learn's own `kernel="knn"` scores within 0.28 points of ours on average.

### Label spreading: soft clamping on a normalised graph

Same two graphs as label propagation, with two changes taken from scikit-learn's
`LabelSpreading`, settings fixed in advance at its defaults (α = 0.2, at most 30 rounds):

- **Normalised on both sides.** Links to self are dropped ($W_{ii} = 0$), $d_j = \sum_i W_{ij}$
  is the total weight of links into $j$ (for nearest neighbours: how many pictures list $j$), and
  $S_{ij} = W_{ij} / \sqrt{d_i d_j}$.
- **Soft clamping.** Labelled pictures are not reset. Every picture, labelled or not, keeps a
  share α of what flows in from its neighbours and gets $1 - \alpha$ of its given label back:

$$F \leftarrow \alpha\, S F + (1 - \alpha)\, Y$$

$Y$ holds the one-hot rows of the 50 labels and zero rows for the rest. A given label can now be
overruled if its neighbours all disagree. The rounds head for

$$F^\ast = (1 - \alpha)(I - \alpha S)^{-1} Y$$

which is always solvable here: $S$ has no eigenvalue above 1 in size, and α < 1.

### Spreading beats the floor on all 20 draws, and RBF propagation on all 20

<a href="docs/img/t4_gain.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t4_gain.png"><img src="docs/img/t4_gain.gif" alt="Accuracy differences on the same draw for 20 draws. Spreading minus the floor: 7 nearest neighbours mean plus 11.5 points, 20 of 20 above zero; RBF gamma 20 mean plus 14.3, 20 of 20. Spreading minus propagation: 7 nearest neighbours mean minus 0.5, 12 of 20 above zero, from minus 8.6 to plus 8.1; RBF gamma 20 mean plus 9.8, 20 of 20, from plus 5.0 to plus 14.5"></picture></a>

| Graph | Spreading on the 1,747 | vs floor (same draw) | vs propagation (same draw) | Settled before 30 rounds |
|---|---|---|---|---|
| none (floor) | 78.5% | | | |
| 7 nearest neighbours | 90.0% (82.5–93.5%) | +11.5 points (+5.4 to +19.5), 20 of 20 | −0.5 points (−8.6 to +8.1), 12 of 20 | 20 of 20, in 6 rounds |
| RBF, γ = 20 | 92.8% (84.8–96.2%) | +14.3 points (+8.2 to +24.4), 20 of 20 | +9.8 points (+5.0 to +14.5), 20 of 20 | 20 of 20, in 7 rounds |

- **RBF:** propagation's γ = 20 graph put almost all weight on each picture itself (median
  self-weight 0.999999998). Spreading's graph has no self-links at all, and the same γ now gives
  the best 50-label result in this repo so far.
- **Nearest neighbours:** a tie with propagation on average (−0.5 points, ahead on 12 of 20).
  Spreading stops after 6 rounds; propagation runs to its 1,000-round limit on 18 of 20 draws.
- **Overruled labels:** none. At α = 0.2 a labelled picture keeps 80% of its own label each
  round, and on no draw did the neighbours outvote it.
- **Closed form:** 91.4% on the nearest-neighbour graph and 92.9% on RBF, against 90.0% and
  92.8% after the stop rule.
- **Why the nearest-neighbour rounds trail their closed form:** when they stop after 6 rounds,
  51.8 hidden pictures per draw still have all-zero beliefs and get the first digit by default.
  14.9 of them have no path to any label (as with label propagation); the rest are reachable but
  more than 6 links from the nearest label, so no belief has reached them yet. On RBF every
  picture is linked to every other, and no row is left at zero.

### Round by round

<a href="docs/img/t4_rounds.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t4_rounds.png"><img src="docs/img/t4_rounds.gif" alt="Mean accuracy against round on a log scale. Spreading on RBF gamma 20 rises from 82.5% at round 1 to 92.8% by round 7; spreading on 7 nearest neighbours rises from 23.5% to 90.0% by round 6. Dotted: propagation on 7 nearest neighbours peaks at 94.3% near round 14 and ends at 90.5%; propagation on RBF stays at 83.0%"></picture></a>

Spreading settles within 7 rounds on every draw. On the nearest-neighbour graph it climbs like
propagation (23.5% after round 1, 83.0% after round 4) and stops at 90.0%, below propagation's
94.3% peak at round 14. As with label propagation, that peak can only be found with the hidden labels.

### Other values of α (shown only; not used to pick)

<a href="docs/img/t4_alpha.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t4_alpha.png"><img src="docs/img/t4_alpha.gif" alt="Mean accuracy against alpha. 7 nearest neighbours: 70.9% at 0.01, 87.9% at 0.1, 90.0% at 0.2, 91.4% at 0.5, 91.7% at 0.8, 91.6% at 0.9, 90.2% at 0.99. RBF gamma 20: 90.2%, 92.2%, 92.8%, 93.4%, 93.8%, 94.1%, 94.3%"></picture></a>

Larger α (more trust in the neighbours) scores higher on both graphs: up to 91.7% at α = 0.8 for
nearest neighbours and 94.3% at α = 0.99 for RBF. Picking α this way would use the hidden labels,
so the headline stays at 0.2. Very small α makes each round's change tiny, so the stop rule fires
early: at α = 0.01 on the nearest-neighbour graph 480 hidden pictures per draw are still at zero
when it stops, and accuracy (70.9%) falls below the floor.

### Same answers as scikit-learn

On all 40 runs (20 draws × both graphs) the number of rounds and every picture's label equal
`LabelSpreading`, and the belief rows agree to 3.3e-16. As with label propagation, the nearest-neighbour check
feeds our graph to scikit-learn because of the 46 tie rows.

### Active learning: ask for the labels the model is least sure about

So far the 50 labelled pictures were random. Here the model chooses them. Start from 10 random
labels, fit, ask for the true labels of the 5 pictures the model is least sure about, refit,
and repeat until 50 labels are used. "Least sure" has three standard readings of a picture's
beliefs $p$ (one number per digit, summing to 1):

$$\text{least confidence} = 1 - \max_c p_c, \qquad \text{margin} = -(p_{(1)} - p_{(2)}), \qquad \text{entropy} = -\sum_c p_c \log p_c$$

where $p_{(1)}, p_{(2)}$ are the two largest beliefs. Higher means less sure in all three. A
picture no label has reached yet (all beliefs zero) is asked about first.

The model that chooses and is scored is label spreading with scikit-learn's default settings
(RBF graph, γ = 20, α = 0.2); softmax on the labelled pictures alone is shown as a second
chooser. Start size 10 and batch size 5 are fixed in advance, following the description of
scikit-learn's digits active-learning example (its code starts from 40 of 330 pictures).

**A fixed scoring set.** Active learning picks the hardest pictures, so scoring on "whatever is
still unlabelled" would score each method on a different, easier or harder, set. Each draw
therefore sets aside 497 pictures (stratified by digit) that no method may ask about; labels come
from the other 1,300, and every number in this section is accuracy on those 497. The random
baseline uses the same draw, the same 10 starting labels and the same scoring set.

### With label spreading, asking beats random labels on 18–19 of 20 draws

<a href="docs/img/t5_curve.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t5_curve.png"><img src="docs/img/t5_curve.gif" alt="Mean accuracy on the 497 against labels used, 10 to 50. Label spreading: all three asked-for strategies rise from 56.9% at 10 labels to 95.5 to 96.2% at 50, random rises to 91.4%. Softmax: margin reaches 86.4%, least confidence 81.6%, random 77.0%, entropy 75.7%"></picture></a>

| Chooser and scorer | Strategy | Accuracy at 50 labels | Asked − random (same draw) | Draws better |
|---|---|---|---|---|
| label spreading | random | 91.4% (84.1–95.0%) | | |
| label spreading | least confidence | 96.2% (93.2–97.8%) | +4.7 points (−0.4 to +9.5) | 19 of 20 |
| label spreading | margin | 95.7% (92.6–98.8%) | +4.3 points (−2.4 to +10.5) | 18 of 20 |
| label spreading | entropy | 95.5% (93.0–98.4%) | +4.1 points (0.0 to +8.9) | 19 of 20 |
| softmax | random | 77.0% (65.6–86.1%) | | |
| softmax | least confidence | 81.6% (74.0–86.1%) | +4.6 points (−3.8 to +17.1) | 17 of 20 |
| softmax | margin | 86.4% (83.1–90.1%) | +9.4 points (−0.6 to +20.5) | 19 of 20 |
| softmax | entropy | 75.7% (68.8–82.7%) | −1.3 points (−15.7 to +14.5) | 8 of 20 |

<a href="docs/img/t5_gain.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t5_gain.png"><img src="docs/img/t5_gain.gif" alt="Accuracy at 50 labels, asked for minus random on the same draw, 20 dots per strategy. Spreading: least confidence plus 4.7 (19 of 20), margin plus 4.3 (18 of 20), entropy plus 4.1 (19 of 20). Softmax: least confidence plus 4.6 (17 of 20), margin plus 9.4 (19 of 20), entropy minus 1.3 (8 of 20)"></picture></a>

- **With label spreading all three strategies work**, and they end within a point of each other.
  Entropy reaches 91.3% with 30 labels, about what 50 random labels give (91.4%).
- **With softmax the strategy matters:** margin gains 9.4 points, entropy loses 1.3 on average
  and is worse than random on 12 of 20 draws. Why entropy fails here was not tested.
- **Digits seen.** 10 random labels cover 6.6 of the 10 digits on average, and every one of the
  20 draws starts with at least one digit missing. At 50 labels, random labels still miss a digit
  on 1 draw, entropy-chosen labels on none.
- The 497-picture scoring set is not the 1,747 of the sections above, so these numbers are not
  directly comparable with them.

### Start size and batch size (shown only; not used to pick)

<a href="docs/img/t5_sweep.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t5_sweep.png"><img src="docs/img/t5_sweep.gif" alt="Entropy minus random at 50 labels, mean of 20 draws, against start size 5, 10, 20, 30. One at a time: plus 3.9, 5.1, 4.0, 3.7 points. Five at a time: plus 2.6, 4.1, 3.4, 3.1. Ten at a time: plus 2.0, 3.3, 2.7, 2.3"></picture></a>

Asking one picture at a time gains most (+5.1 points with a start of 10) and ten at a time least
(+3.3); with smaller batches each answer updates the model before the next question, though
that reason was not tested separately. Every combination tried
beats random on average. The headline stays at start 10, 5 at a time, fixed before these runs.

### Same picks as scikit-learn's example

scikit-learn's digits active-learning example (330 pictures, 40 labelled, label spreading with
γ = 0.25 on the raw 0–16 pixels, the 5 highest-entropy pictures per round, 5 rounds) re-run with
scikit-learn picks the same pictures as our code in 5 of 5 rounds.

### Putting it together: every method from 10 to 200 labels

Every method runs at a setting fixed in advance, none picked from the scores above: softmax
alone (α = 1, as for the floor), and scikit-learn's defaults for the rest: self-training
(threshold 0.75), label propagation and label spreading (RBF graph, γ = 20; spreading α = 0.2);
active learning as in the section above (entropy, label spreading, 10 random then 5 at a time).
Each draw uses the 497-picture scoring set of the active-learning section. The random
labels at 20 are the random labels at 10 plus 10 more, and so on up to 200, so each curve shows
one set of labels growing. The 50-label point equals the random baseline of the section above.

<a href="docs/img/t6_curve.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t6_curve.png"><img src="docs/img/t6_curve.gif" alt="Mean accuracy on the 497 against labels used, 10 to 200, log scale. At 50 labels: asked for plus spreading 95.5%, label spreading 91.4%, label propagation 81.9%, softmax only 77.0%, self-training 64.2%. At 200: 98.4%, 97.6%, 94.9%, 92.3%, 93.5%. Dotted line: all 1,797 labels, 96.8% by 5-fold cross-validation"></picture></a>

| Method | 10 labels | 50 labels | 200 labels | Minus softmax at 50 (same draw) | Draws better at 50 |
|---|---|---|---|---|---|
| softmax only | 41.9% | 77.0% (65.6–86.1%) | 92.3% (88.7–94.0%) | | |
| self-training | 21.9% | 64.2% (49.7–78.3%) | 93.5% (91.5–96.0%) | −12.8 points (−28.6 to +1.8) | 1 of 20 |
| label propagation | 47.5% | 81.9% (73.2–87.7%) | 94.9% (92.8–97.0%) | +4.9 points (−0.2 to +11.5) | 19 of 20 |
| label spreading | 56.9% | 91.4% (84.1–95.0%) | 97.6% (96.0–98.6%) | +14.4 points (+7.6 to +25.6) | 20 of 20 |
| asked for + spreading | 56.9% | 95.5% (93.0–98.4%) | 98.4% (97.2–99.4%) | +18.5 points (+12.3 to +32.4) | 20 of 20 |

<a href="docs/img/t6_gain.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t6_gain.png"><img src="docs/img/t6_gain.gif" alt="Accuracy at 50 labels minus softmax only on the same draw, 20 dots per method: self-training minus 12.8 points (1 of 20 better), label propagation plus 4.9 (19 of 20), label spreading plus 14.4 (20 of 20), asked for plus spreading plus 18.5 (20 of 20)"></picture></a>

- **The order holds at every label count from 10 to 200:** label spreading beats softmax alone
  on all 20 draws at every count, and so does asked for + spreading.
- **Self-training hurts until about 100 labels.** It is ahead of softmax alone on no draw up to
  30 labels and on 1 of 20 at 50; from 100 labels it is ahead on 17–20 of 20 draws, by 1.2 to
  1.9 points on average. With few labels its early wrong guesses become training labels; with
  more labels its guesses are right often enough to help.
- **The gains shrink after 20 labels.** Spreading is 20.2 points above softmax at 20 labels and
  5.3 at 200; asking adds 7.9 points over random labels at 20 and 0.8 at 200.
- **The ceiling line is softmax's.** Softmax with all 1,797 labels scores 96.8% by 5-fold
  cross-validation on a different scoring set; label spreading reaches 96.9% at 150 labels and
  98.4% with asked-for labels at 200, though these are means on the 497, not a tested crossing.

### 50 asked-for labels are worth about 100 random ones

<a href="docs/img/t6_equal.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/t6_equal.png"><img src="docs/img/t6_equal.gif" alt="Left: label spreading accuracy against labels for asked-for and random labels; asked for reaches 95.5% at 50, random labels reach it at about 108 on the mean curves. Right: random labels needed to match 50 asked-for labels on each of the 20 draws, from 50 to 200, median 103, one draw not matched by 200"></picture></a>

For each draw: the accuracy that 50 asked-for labels reach with label spreading, and the number
of random labels (same draw, same scoring set) at which label spreading first reaches it,
read off the curve with a straight line between the label counts measured.

- **Median 103 random labels** (from 50 to 200 over the draws; on one draw 200 random labels
  were not enough). On the average curves: about 108.
- So asking roughly halves the labelling needed for the same accuracy here.

## Quick start

```bash
uv sync
uv run pytest -q     # includes the scikit-learn checks and the browser softmax.js check (needs node)
uv run ss report 1   # rebuilds docs/img and docs/data for topic 1
uv run ss report 2   # topic 2: self-training (about a minute)
uv run ss report 3   # topic 3: label propagation (about 3 minutes)
uv run ss report 4   # topic 4: label spreading (about a minute)
uv run ss report 5   # topic 5: active learning (about a minute)
uv run ss report 6   # topic 6: every method from 10 to 200 labels (about 2 minutes)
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

from ss.propagation import LabelPropagation
lp = LabelPropagation(kernel="knn", n_neighbors=7).fit(X, y_partial)
lp.transduction_, lp.label_distributions_, lp.n_iter_, lp.converged_

from ss.spreading import LabelSpreading
ls = LabelSpreading(kernel="rbf", alpha=0.2).fit(X, y_partial)
ls.transduction_, ls.overruled_

from ss import active
r = active.run(seed=0, strategy="entropy", picker="spreading", start=10, batch=5, budget=50)
r["n_labels"], r["acc"], r["picked"]   # accuracy on the seed's 497-picture scoring set
```

## Design

| Module | What it does |
|---|---|
| `ss/softmax.py` | Softmax, log loss, gradient, Hessian, and the `Softmax` classifier (Newton, or gradient descent for comparison) |
| `ss/data.py` | Loads the digits, draws the 50 labelled pictures for a seed, and splits off the 497-picture scoring set |
| `ss/selftrain.py` | `SelfTraining`: threshold or top-k pseudo-labelling around `Softmax`, with scikit-learn's rules |
| `ss/graph.py` | RBF and nearest-neighbour graphs, the row-normalised transition matrix, the symmetrically normalised graph for spreading, and which pictures have no path to a label |
| `ss/propagation.py` | `LabelPropagation` with hard clamping (scikit-learn's rules) and its closed form |
| `ss/spreading.py` | `LabelSpreading` with soft clamping (scikit-learn's rules) and its closed form |
| `ss/active.py` | Uncertainty scores (least confidence, margin, entropy), picking the least certain pictures, and one active-learning run against its random twin, which shares the seeded random label order |
| `ss/evaluate.py` | Floor, ceiling, stratified folds, choosing α by cross-validation on the labelled pictures only, self-training, label propagation and label spreading scored against the floor on the same draw, every method's guesses from one label set, and where a learning curve reaches a target |
| `ss/report.py`, `ss/cli.py` | `ss report <topic>`: charts and the numbers behind them in `docs/data/` |
| `site/softmax.js`, `site/selftrain.js`, `site/propagation.js` | The same Newton fit, self-training, label propagation and label spreading in JavaScript for the live lab (the last three run in a Web Worker, as does "Suggest next", which picks by entropy like `ss.active`), tested against the Python models through Node |

- **NumPy only in model code.** scikit-learn is installed only to load the digits, and is used
  otherwise in answer-key tests and comparison dots in charts.
- **The lab propagates and spreads on the nearest-neighbour graph only.** 7 links per picture instead of
  1,797 keeps each round fast in the browser; the choice is about cost, not score.
- **The lab's map is for display only.** It is a 2-D principal-component projection; every model
  works on the 64 pixels.
- **Clarity over speed.** Newton builds the full Hessian (650 × 650 for ten digits), fine at this size.

MIT licence.
