"""Charts and numbers for the README and the browser lab, one function per topic."""

import json
import warnings
from pathlib import Path

import numpy as np

from ss import data, evaluate, plots
from ss.softmax import Softmax, loss


def _sk(X, y, alpha):
    from sklearn.linear_model import LogisticRegression  # comparison dots only

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LogisticRegression(
            alpha=alpha, solver="newton-cholesky", tol=1e-12, max_iter=10_000
        ).fit(X, y)


def _sklearn_match(X, y) -> dict:
    """Largest gaps to scikit-learn over the 20 draws at alpha = 1, plus its floor accuracies."""
    coef = proba = 0.0
    accs = []
    for seed in data.SEEDS:
        idx = data.draw(seed)
        rest = np.setdiff1d(np.arange(len(y)), idx)
        ours, sk = Softmax().fit(X[idx], y[idx]), _sk(X[idx], y[idx], 1.0)
        coef = max(coef, float(np.abs(ours.coef_ - sk.coef_).max()))
        proba = max(proba, float(np.abs(ours.predict_proba(X) - sk.predict_proba(X)).max()))
        accs.append(float((sk.predict(X[rest]) == y[rest]).mean()))
    return {"max_coef_diff": coef, "max_proba_diff": proba, "sklearn_floor_per_seed": accs}


def _convergence(X, y, fig_dir, animate) -> dict:
    import matplotlib.pyplot as plt

    idx = data.draw(0)
    Xs, ys = X[idx], y[idx]
    newton = Softmax().fit(Xs, ys)
    gd = Softmax(solver="gd", max_iter=3000, tol=0).fit(Xs, ys)
    Y = (ys[:, None] == newton.classes_).astype(float)
    best = loss(newton.coef_, newton.intercept_, Xs, Y, 1.0)
    start = loss(np.zeros_like(newton.coef_), np.zeros(len(newton.classes_)), Xs, Y, 1.0)

    def gaps(h):
        return np.maximum((np.r_[start, h] - best) / best, 1e-16)

    g_gd, g_nt = gaps(gd.history_), gaps(newton.history_)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(np.arange(len(g_gd)), g_gd, color=plots.SERIES[1])
    ax.plot(np.arange(len(g_nt)), g_nt, color=plots.SERIES[0], marker="o", ms=4)
    ax.set_yscale("log")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, len(g_gd) * 1.05)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss above the minimum (relative)")
    ax.set_title("Newton reaches the minimum in a few steps; gradient descent crawls")
    plots.label_line_end(ax, len(g_gd) - 1, g_gd[-1], "gradient descent", plots.SERIES[1])
    plots.label_line_end(ax, len(g_nt) - 1, g_nt[-1], f"Newton ({newton.n_iter_} steps)",
                         plots.SERIES[0])
    plots.save(fig, fig_dir, "t1_convergence", animate)
    return {"newton_iters": newton.n_iter_,
            "gd_iters_to_1e-3": int(np.argmax(g_gd < 1e-3))}


def _floor_chart(floor, sk_accs, ceil, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    seeds = np.arange(len(floor))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    lo, hi = min(ceil["fold_accs"]), max(ceil["fold_accs"])
    ax.axhspan(lo, hi, color=plots.SERIES[2], alpha=0.15, lw=0)
    ax.axhline(ceil["mean"], color=plots.SERIES[2])
    ax.axhline(np.mean(floor), color=plots.SERIES[0], ls="--", lw=1.2)
    ax.scatter(seeds, sk_accs, s=90, facecolors="none", edgecolors=plots.MUTED, lw=1.2,
               label="scikit-learn (same fit)")
    ax.scatter(seeds, floor, s=28, color=plots.SERIES[0], label="ours", zorder=3)
    ax.set_xticks(seeds)
    ax.set_ylim(0.6, 1.0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("random draw of the 50 labelled pictures (seed)")
    ax.set_ylabel("accuracy on the other 1,747")
    ax.set_title(f"50 labels: {np.mean(floor):.0%} on average, depending a lot on which 50")
    ax.text(19.4, ceil["mean"] + 0.008, f"all labels: {ceil['mean']:.1%}", ha="right",
            color=plots.TEXT, fontsize=9)
    ax.text(19.4, np.mean(floor) - 0.006, f"50 labels, mean: {np.mean(floor):.1%}", ha="right",
            va="top", color=plots.TEXT, fontsize=9)
    ax.legend(loc="lower left")
    plots.save(fig, fig_dir, "t1_floor", animate)


def _alpha(X, y, fig_dir, animate) -> dict:
    import matplotlib.pyplot as plt

    grid = {a: [evaluate.floor(s, a, X, y)["acc"] for s in data.SEEDS] for a in evaluate.ALPHAS}
    means = [float(np.mean(grid[a])) for a in evaluate.ALPHAS]
    picks, at_pick = [], []
    for i, s in enumerate(data.SEEDS):
        idx = data.draw(s)
        a = evaluate.cv_alpha(X[idx], y[idx], evaluate.ALPHAS)
        picks.append(a)
        at_pick.append(grid[a][i])
    hidden = evaluate.ALPHAS[int(np.argmax(means))]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(evaluate.ALPHAS, means, color=plots.SERIES[0], marker="o", ms=5)
    ax.axhline(np.mean(at_pick), color=plots.SERIES[1], ls="--", lw=1.2)
    ax.scatter([hidden], [max(means)], s=140, facecolors="none", edgecolors=plots.MUTED, lw=1.5)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("penalty strength α (log scale)")
    ax.set_ylabel("mean accuracy on the 1,747 (20 draws)")
    ax.set_title("Choosing α from the 50 labels alone")
    ax.annotate("picked with hidden labels (not allowed)", (hidden, max(means)), xytext=(12, 4),
                textcoords="offset points", fontsize=9, color=plots.TEXT_2)
    ax.text(evaluate.ALPHAS[0], np.mean(at_pick) - 0.03,
            f"α chosen per draw by 5-fold CV on its 50: {np.mean(at_pick):.1%}", fontsize=9,
            va="top", color=plots.TEXT)
    ax.set_ylim(top=0.95)
    plots.save(fig, fig_dir, "t1_alpha", animate)
    return {"grid": dict(zip(map(str, evaluate.ALPHAS), means, strict=True)), "cv_picks": picks,
            "floor_at_cv_pick": float(np.mean(at_pick)), "hidden_pick": hidden,
            "floor_at_hidden_pick": max(means)}


def _digits_map(X, y) -> dict:
    """2-D principal-component layout for display only; all maths uses the 64 pixels."""
    Xc = X - X.mean(axis=0)
    xy = Xc @ np.linalg.svd(Xc, full_matrices=False)[2][:2].T
    return {"xy": np.round(xy, 3).tolist(), "y": y.tolist(),
            "pixels": np.rint(X * 16).astype(int).tolist()}


def topic1(out: Path = Path("docs"), animate: bool = True) -> dict:
    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load()
    floors = [evaluate.floor(s, 1.0, X, y) for s in data.SEEDS]
    accs = [f["acc"] for f in floors]
    ceil = evaluate.ceiling()
    match = _sklearn_match(X, y)
    _floor_chart(accs, match["sklearn_floor_per_seed"], ceil, fig_dir, animate)
    result = {
        "sklearn_match": match,
        "floor": {"mean": float(np.mean(accs)), "min": min(accs), "max": max(accs),
                  "per_seed": accs},
        "ceiling": ceil,
        "missing_class_draws": sum(f["missing_classes"] > 0 for f in floors),
        "alpha": _alpha(X, y, fig_dir, animate),
        **_convergence(X, y, fig_dir, animate),
    }
    (data_dir / "t1.json").write_text(json.dumps(result, indent=1))
    (data_dir / "digits_map.json").write_text(json.dumps(_digits_map(X, y)))
    return result
