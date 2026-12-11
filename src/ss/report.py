"""Charts and numbers for the README and the browser lab, one function per topic."""

import json
import warnings
from pathlib import Path

import numpy as np

from ss import active, data, evaluate, plots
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


DEFAULTS = {"threshold": {"criterion": "threshold"}, "k_best": {"criterion": "k_best"}}
SWEEP = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)  # shown only; never used to pick


def _sk_self_training(X, partial, criterion):
    from sklearn.linear_model import LogisticRegression  # answer key only
    from sklearn.semi_supervised import SelfTrainingClassifier

    lr = LogisticRegression(alpha=1.0, solver="newton-cholesky", tol=1e-12, max_iter=10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SelfTrainingClassifier(lr, criterion=criterion).fit(X, partial)


def _self_training_match(runs, X) -> dict:
    """Same pseudo-labels, rounds and stop reason as scikit-learn, per draw and criterion."""
    exact = ties = 0
    proba = 0.0
    for r in runs:
        st = r["model"]
        sk = _sk_self_training(X, np.where(st.labeled_iter_ == 0, st.transduction_, -1),
                               st.criterion)
        ties += any(m < 1e-9 for m in st.margins_)
        exact += bool((st.transduction_ == sk.transduction_).all()
                      and (st.labeled_iter_ == sk.labeled_iter_).all()
                      and st.termination_condition_ == sk.termination_condition_)
        proba = max(proba, float(np.abs(st.predict_proba(X) - sk.predict_proba(X)).max()))
    return {"draws": len(runs), "exact": exact, "tie_stops": ties, "max_proba_diff": proba}


def _summary(runs) -> dict:
    accs = [r["acc"] for r in runs]
    gains = [r["acc"] - r["floor_acc"] for r in runs]
    rounds = max(r["n_iter"] for r in runs)
    pseudo = []
    for i in range(rounds):  # a draw that stopped early adds 0 in the later rounds
        added = [r["pseudo_acc_by_iter"][i][0] if i < r["n_iter"] else 0 for r in runs]
        wrong = [r["pseudo_acc_by_iter"][i][1] if i < r["n_iter"] else 0 for r in runs]
        pseudo.append({"round": i + 1, "added": float(np.mean(added)),
                       "wrong": float(np.mean(wrong))})
    return {
        "acc": {"mean": float(np.mean(accs)), "min": min(accs), "max": max(accs),
                "per_seed": accs},
        "floor": {"mean": float(np.mean([r["floor_acc"] for r in runs]))},
        "gain": {"mean": float(np.mean(gains)), "min": min(gains), "max": max(gains),
                 "per_seed": gains},
        "wins": int(sum(g > 0 for g in gains)),
        # confidence piles onto the easiest digit: share of pseudo-labels given to the top one
        "top_class_share": float(np.mean([
            np.bincount(st.transduction_[st.labeled_iter_ > 0], minlength=10).max()
            / max((st.labeled_iter_ > 0).sum(), 1) for st in (r["model"] for r in runs)])),
        "pseudo": pseudo,
        "n_iter": [r["n_iter"] for r in runs],
        "termination": [r["termination"] for r in runs],
        "pseudo_total": {"added": float(np.mean([sum(a for a, _ in r["pseudo_acc_by_iter"])
                                                  for r in runs])),
                         "wrong": float(np.mean([sum(w for _, w in r["pseudo_acc_by_iter"])
                                                  for r in runs]))},
    }


def _rounds_chart(summ, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (name, title) in zip(axes, [("threshold", "threshold > 0.75"),
                                        ("k_best", "10 most confident")], strict=True):
        p = summ[name]["pseudo"]
        r = np.array([q["round"] for q in p])
        wrong = np.array([q["wrong"] for q in p])
        right = np.array([q["added"] for q in p]) - wrong
        ax.bar(r, right, color=plots.SERIES[0], width=0.7, label="right")
        ax.bar(r, wrong, bottom=right, color=plots.SERIES[1], width=0.7, label="wrong",
               edgecolor=plots.SURFACE, lw=1)
        for x, a, w in zip(r, right + wrong, wrong, strict=True):
            if a > 0:
                ax.text(x, a, f"{w / a:.0%}", ha="center", va="bottom", fontsize=8,
                        color=plots.TEXT_2)
        ax.set_xticks(r)
        ax.set_xlabel("round")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("pseudo-labels added (mean of 20 draws)")
    axes[0].legend(loc="upper right", title="share wrong above each bar", title_fontsize=8)
    fig.suptitle("Pseudo-labels added per round, and how many are wrong", x=0.06, ha="left",
                 fontsize=13, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t2_rounds", animate)


def _gain_chart(summ, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axhline(0, color=plots.MUTED, lw=1)
    for x, name in enumerate(("threshold", "k_best")):
        g = np.array(summ[name]["gain"]["per_seed"])
        jitter = np.linspace(-0.15, 0.15, len(g))
        ax.scatter(x + jitter, g, s=28, color=plots.SERIES[6], zorder=3)
        m = summ[name]["gain"]["mean"]
        ax.plot([x - 0.25, x + 0.25], [m, m], color=plots.TEXT, lw=2)
        ax.text(x + 0.28, m, f"mean {m:+.1%}\n{summ[name]['wins']} of {len(g)} draws better",
                va="center", fontsize=9, color=plots.TEXT)
    ax.set_xticks([0, 1], ["threshold > 0.75", "10 most confident"])
    ax.set_xlim(-0.5, 1.9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
    ax.set_ylabel("accuracy minus the 50-label floor\n(same draw)")
    ax.set_title("Self-training vs the floor, draw by draw")
    plots.save(fig, fig_dir, "t2_gain", animate)


def _sweep_chart(sweep, floor_mean, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axhline(floor_mean, color=plots.SERIES[0], ls="--", lw=1.2)
    ax.plot(sweep["thresholds"], sweep["acc"], color=plots.MUTED, marker="o", ms=5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("threshold")
    ax.set_ylabel("mean accuracy on the 1,747 (20 draws)")
    ax.set_title("Accuracy by threshold (shown only; not used to pick)")
    ax.text(0.86, floor_mean + 0.003, f"50 labels alone: {floor_mean:.1%}", ha="center",
            va="bottom", fontsize=9, color=plots.TEXT)  # x where the curve is far below
    if 0.75 in sweep["thresholds"]:
        i = sweep["thresholds"].index(0.75)
        ax.annotate("default 0.75 (fixed in advance)", (0.75, sweep["acc"][i]), xytext=(8, -16),
                    textcoords="offset points", fontsize=9, color=plots.TEXT_2)
    plots.save(fig, fig_dir, "t2_threshold", animate)


def topic2(out: Path = Path("docs"), animate: bool = True, seeds=data.SEEDS,
           sweep=SWEEP) -> dict:
    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load()
    runs = {name: [evaluate.self_training(s, X=X, y=y, **kw) for s in seeds]
            for name, kw in DEFAULTS.items()}
    result = {name: _summary(r) for name, r in runs.items()}
    result["sweep"] = {
        "thresholds": list(sweep),
        "acc": [float(np.mean([evaluate.self_training(s, X=X, y=y, threshold=t)["acc"]
                               for s in seeds])) for t in sweep],
        "note": "shown only; the threshold stays at the default 0.75",
    }
    result["sklearn_match"] = _self_training_match(runs["threshold"] + runs["k_best"], X)
    _rounds_chart(result, fig_dir, animate)
    _gain_chart(result, fig_dir, animate)
    _sweep_chart(result["sweep"], result["threshold"]["floor"]["mean"], fig_dir, animate)
    (data_dir / "t2.json").write_text(json.dumps(result, indent=1))
    return result


GAMMAS = (0.25, 1, 5, 20, 50)  # shown only; gamma stays at scikit-learn's default 20
KS = (3, 5, 7, 10, 15)  # shown only; k stays at scikit-learn's default 7
KERNELS = {"knn": "7 nearest neighbours", "rbf": "RBF, gamma = 20"}


def _sk_propagation(X, partial, kernel):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.semi_supervised import LabelPropagation  # answer key only

    from ss import graph

    # kNN: our graph goes in through a callable kernel, because scikit-learn breaks distance
    # ties differently (46 tie rows); kernel="knn" itself is compared by accuracy only
    k = {"rbf": "rbf", "knn": lambda A, B: graph.knn(A, 7), "sk_knn": "knn"}[kernel]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return LabelPropagation(kernel=k).fit(X, partial)


def _propagation_match(runs, X, y) -> dict:
    from ss import graph

    exact = ties = 0
    dist = sk_knn = 0.0
    n = 0
    for kernel, rs in runs.items():
        for r in rs:
            lp, partial = r["model"], r["partial"]
            if lp.stop_margin_ <= 1e-9:  # stop rule within float noise of tol
                ties += 1
            else:
                sk = _sk_propagation(X, partial, kernel)
                exact += bool(lp.n_iter_ == sk.n_iter_
                              and (lp.transduction_ == sk.transduction_).all())
                dist = max(dist, float(np.abs(lp.label_distributions_
                                              - sk.label_distributions_).max()))
            if kernel == "knn":
                sk = _sk_propagation(X, partial, "sk_knn")
                hidden = partial == -1
                sk_knn += abs(r["acc"] - float((sk.transduction_[hidden] == y[hidden]).mean()))
                n += 1
    d = np.sort(graph.sq_dists(X), axis=1)
    return {"draws": sum(len(rs) for rs in runs.values()), "exact": exact, "stop_ties": ties,
            "max_dist_diff": dist, "knn_tie_rows": int((d[:, 6] == d[:, 7]).sum()),
            "sklearn_knn_acc_diff": sk_knn / max(n, 1)}


def _prop_summary(rs) -> dict:
    accs = [r["acc"] for r in rs]
    gains = [r["acc"] - r["floor_acc"] for r in rs]
    return {
        "acc": {"mean": float(np.mean(accs)), "min": min(accs), "max": max(accs),
                "per_seed": accs},
        "floor": {"mean": float(np.mean([r["floor_acc"] for r in rs]))},
        "gain": {"mean": float(np.mean(gains)), "min": min(gains), "max": max(gains),
                 "per_seed": gains},
        "wins": int(sum(g > 0 for g in gains)),
        "n_iter": [r["n_iter"] for r in rs],
        "converged": int(sum(r["converged"] for r in rs)),
        "unreachable": float(np.mean([r["unreachable"] for r in rs])),
        # None when the closed form is ill-conditioned on any draw (RBF, gamma 20)
        "closed_acc": (None if any(r["closed_acc"] is None for r in rs)
                       else float(np.mean([r["closed_acc"] for r in rs]))),
    }


def _iterations_chart(curves, diffs, floor_mean, max_iter, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.axhline(floor_mean, color=plots.MUTED, ls="--", lw=1.2)
    a1.text(1.2, floor_mean - 0.01, f"50 labels alone: {floor_mean:.1%}", va="top", fontsize=9,
            color=plots.TEXT_2)
    for i, (kernel, label) in enumerate(KERNELS.items()):
        c = curves[kernel]
        a1.plot(np.arange(1, len(c) + 1), c, color=plots.SERIES[i])
        plots.label_line_end(a1, len(c), c[-1], label, plots.SERIES[i])
        for d in diffs[kernel]:  # one thin line per draw: shows which draws stop and which don't
            a2.plot(np.arange(len(d)), d, color=plots.SERIES[i], lw=0.8, alpha=0.5)
    a2.axhline(1e-3, color=plots.TEXT, lw=1, ls="--")
    a2.text(1.2, 1.3e-3, "stop when below tol = 0.001", fontsize=9, color=plots.TEXT)
    a1.set_xscale("log")
    a1.set_xlim(1, max_iter * 6)  # room for the line-end labels
    a1.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    a1.set_xlabel("round")
    a1.set_ylabel("mean accuracy on the 1,747 (20 draws)")
    a1.set_title("Accuracy as the labels spread", fontsize=11)
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlim(1, max_iter)
    a2.set_xlabel("round")
    a2.set_ylabel("total change in F this round")
    a2.set_title("Stop rule, one line per draw", fontsize=11)
    fig.suptitle("Label propagation round by round", x=0.06, ha="left", fontsize=13,
                 fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t3_iterations", animate)


def _prop_gain_chart(summ, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axhline(0, color=plots.MUTED, lw=1)
    for x, kernel in enumerate(KERNELS):
        g = np.array(summ[kernel]["gain"]["per_seed"])
        jitter = np.linspace(-0.15, 0.15, len(g))
        ax.scatter(x + jitter, g, s=28, color=plots.SERIES[6], zorder=3)
        m = summ[kernel]["gain"]["mean"]
        ax.plot([x - 0.25, x + 0.25], [m, m], color=plots.TEXT, lw=2)
        ax.text(x + 0.28, m, f"mean {m:+.1%}\n{summ[kernel]['wins']} of {len(g)} draws better",
                va="center", fontsize=9, color=plots.TEXT)
    ax.set_xticks([0, 1], list(KERNELS.values()))
    ax.set_xlim(-0.5, 1.9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
    ax.set_ylabel("accuracy minus the 50-label floor\n(same draw)")
    ax.set_title("Label propagation vs the floor, draw by draw")
    plots.save(fig, fig_dir, "t3_gain", animate)


def _prop_sweep_chart(sweep, floor_mean, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, key, default, xlabel in ((a1, "gamma", 20, "RBF gamma"),
                                     (a2, "k", 7, "nearest neighbours k")):
        v, acc = sweep[key]["values"], sweep[key]["acc"]
        ax.axhline(floor_mean, color=plots.MUTED, ls="--", lw=1.2)
        ax.plot(v, acc, color=plots.MUTED, marker="o", ms=5)
        if default in v:
            i = v.index(default)
            ax.plot(v[i], acc[i], marker="o", ms=8, color=plots.TEXT, zorder=3)
            ax.annotate(f"default {default}\n(fixed in advance)", (v[i], acc[i]),
                        xytext=(6, 8), textcoords="offset points", va="bottom", fontsize=9,
                        color=plots.TEXT_2)
        ax.set_xlabel(xlabel)
        ax.set_xticks(v, [f"{x:g}" for x in v])
    a1.set_xscale("log")
    a1.set_xticks(sweep["gamma"]["values"], [f"{x:g}" for x in sweep["gamma"]["values"]])
    a1.minorticks_off()
    a1.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    a1.set_ylabel("mean accuracy on the 1,747 (20 draws)")
    a2.text(0.98, floor_mean - 0.01, f"50 labels alone: {floor_mean:.1%}", ha="right", va="top",
            fontsize=9, color=plots.TEXT_2, transform=a2.get_yaxis_transform())
    fig.suptitle("Accuracy by graph setting (shown only; not used to pick)", x=0.06, ha="left",
                 fontsize=13, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t3_sweep", animate)


def topic3(out: Path = Path("docs"), animate: bool = True, seeds=data.SEEDS, gammas=GAMMAS,
           ks=KS) -> dict:
    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load()
    max_iter = 1000
    runs, curves, diffs = {}, {}, {}
    from ss import graph

    d2 = graph.sq_dists(X)
    agree = []  # RBF: share of the 1,747 given the label of their single nearest labelled picture
    for kernel in KERNELS:
        runs[kernel], acc_by_round, diffs[kernel] = [], [], []
        for s in seeds:
            r = evaluate.propagation(s, kernel, X=X, y=y, keep_history=True)
            lp = r["model"]
            hidden = np.ones(len(y), bool)
            hidden[data.draw(s)] = False
            r["partial"] = np.where(hidden, -1, y)
            a = [float((h[hidden] == y[hidden]).mean()) for h in lp.history_]
            acc_by_round.append(a + [a[-1]] * (max_iter - len(a)))  # settled: answer stays put
            diffs[kernel].append(lp.diffs_)
            if kernel == "rbf":
                idx = data.draw(s)
                nearest = y[idx][d2[:, idx].argmin(axis=1)]
                agree.append(float((lp.transduction_[hidden] == nearest[hidden]).mean()))
            lp.history_ = None  # 1,000 x 1,797 labels per run; not needed past here
            runs[kernel].append(r)
        curves[kernel] = np.mean(acc_by_round, axis=0)
    result = {kernel: _prop_summary(rs) for kernel, rs in runs.items()}
    for kernel in KERNELS:
        result[kernel]["acc_by_round"] = [float(v) for v in curves[kernel]]
    result["rbf"]["nearest_label_agree"] = {"min": min(agree), "mean": float(np.mean(agree))}
    result["rbf"]["self_weight_median"] = float(np.median(np.diag(
        graph.transition(graph.rbf(X, 20)))))

    def mean_acc(kernel, **kw):
        return float(np.mean([evaluate.propagation(s, kernel, X=X, y=y, **kw)["acc"]
                              for s in seeds]))

    result["sweep"] = {
        "gamma": {"values": list(gammas), "acc": [mean_acc("rbf", gamma=g) for g in gammas]},
        "k": {"values": list(ks), "acc": [mean_acc("knn", n_neighbors=k) for k in ks]},
        "note": "shown only; both kernels stay at scikit-learn's defaults (gamma 20, k 7)",
    }
    result["sklearn_match"] = _propagation_match(runs, X, y)
    floor_mean = result["knn"]["floor"]["mean"]
    _iterations_chart(curves, diffs, floor_mean, max_iter, fig_dir, animate)
    _prop_gain_chart(result, fig_dir, animate)
    _prop_sweep_chart(result["sweep"], floor_mean, fig_dir, animate)
    (data_dir / "t3.json").write_text(json.dumps(result, indent=1))
    return result


ALPHAS_SPREAD = (0.01, 0.1, 0.2, 0.5, 0.8, 0.9, 0.99)  # shown only; alpha stays at 0.2


def _sk_spreading(X, partial, kernel):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.semi_supervised import LabelSpreading  # answer key only

    from ss import graph

    k = {"rbf": "rbf", "knn": lambda A, B: graph.knn(A, 7)}[kernel]  # our graph: tie rows
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return LabelSpreading(kernel=k).fit(X, partial)


def _spreading_match(runs, X) -> dict:
    exact = ties = 0
    dist = 0.0
    for kernel, rs in runs.items():
        for r in rs:
            ls = r["model"]
            if ls.stop_margin_ <= 1e-9:  # stop rule within float noise of tol
                ties += 1
                continue
            sk = _sk_spreading(X, r["partial"], kernel)
            exact += bool(ls.n_iter_ == sk.n_iter_ and (ls.transduction_ == sk.transduction_).all())
            dist = max(dist, float(np.abs(ls.label_distributions_
                                          - sk.label_distributions_).max()))
    return {"draws": sum(len(rs) for rs in runs.values()), "exact": exact, "stop_ties": ties,
            "max_dist_diff": dist}


def _rounds_chart_t4(result, floor_mean, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axhline(floor_mean, color=plots.MUTED, ls="--", lw=1.2)
    ax.text(1.2, floor_mean - 0.01, f"50 labels alone: {floor_mean:.1%}", va="top", fontsize=9,
            color=plots.TEXT_2)
    for i, (kernel, label) in enumerate(KERNELS.items()):
        s, p = result[kernel]["acc_by_round"], result[kernel]["prop_acc_by_round"]
        ax.plot(np.arange(1, len(p) + 1), p, color=plots.SERIES[i], lw=1, ls=":")
        ax.plot(np.arange(1, len(s) + 1), s, color=plots.SERIES[i], lw=2)
        # spreading ends inside propagation's curve: label it in the empty space below, arrowed
        ax.annotate(f"spreading, {label}", (len(s), s[-1]), xytext=(60, 0.69 + 0.05 * i),
                    fontsize=9, color=plots.SERIES[i], va="center",
                    arrowprops={"arrowstyle": "-", "color": plots.SERIES[i], "lw": 0.8,
                                "relpos": (0, 0.5)})
        plots.label_line_end(ax, len(p), p[-1], f"propagation, {label}", plots.SERIES[i])
    ax.set_xscale("log")
    ax.set_xlim(1, 1000 * 8)  # room for the line-end labels
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("round (spreading stops by 30, propagation runs up to 1,000)")
    ax.set_ylabel("mean accuracy on the 1,747 (20 draws)")
    ax.set_title("Label spreading (solid) vs propagation (dotted), round by round")
    plots.save(fig, fig_dir, "t4_rounds", animate)


def _spread_gain_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axhline(0, color=plots.MUTED, lw=1)
    groups = [(k, "gain", "vs floor") for k in KERNELS] + [(k, "vs_prop", "vs propagation")
                                                          for k in KERNELS]
    for x, (kernel, key, _) in enumerate(groups):
        g = np.array(result[kernel][key]["per_seed"])
        ax.scatter(x + np.linspace(-0.15, 0.15, len(g)), g, s=24, color=plots.SERIES[6],
                   zorder=3)
        m = result[kernel][key]["mean"]
        ax.plot([x - 0.25, x + 0.25], [m, m], color=plots.TEXT, lw=2)
        wins = result[kernel]["wins"] if key == "gain" else result[kernel][key]["wins"]
        ax.text(x + 0.27, m, f"{m:+.1%}\n{wins} of {len(g)}", va="center", fontsize=9,
                color=plots.TEXT)
    ax.set_xticks(range(4), [f"{KERNELS[k]}\n{w}" for k, _, w in groups], fontsize=9)
    ax.set_xlim(-0.5, 3.8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
    ax.set_ylabel("accuracy difference, same draw")
    ax.set_title("Label spreading vs the floor and vs propagation, draw by draw")
    plots.save(fig, fig_dir, "t4_gain", animate)


def _alpha_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    sweep = result["sweep"]["alpha"]
    v = sweep["values"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (i, (kernel, label)) in zip(axes, enumerate(KERNELS.items()), strict=True):
        prop = result[kernel]["prop_acc"]
        ax.axhline(prop, color=plots.SERIES[i], ls=":", lw=1.2)
        ax.text(0.02, prop + 0.004, f"propagation: {prop:.1%}", fontsize=9, color=plots.TEXT_2,
                transform=ax.get_yaxis_transform())
        ax.plot(v, sweep[kernel], color=plots.MUTED, marker="o", ms=5)
        if 0.2 in v:
            j = v.index(0.2)
            ax.plot(0.2, sweep[kernel][j], marker="o", ms=8, color=plots.TEXT, zorder=3)
            ax.annotate("default 0.2\n(fixed in advance)", (0.2, sweep[kernel][j]),
                        xytext=(6, -10), textcoords="offset points", va="top", fontsize=9,
                        color=plots.TEXT_2)
        ax.set_xlabel("alpha (share kept from the neighbours each round)")
        ax.set_title(label, fontsize=11)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_ylabel("mean accuracy on the 1,747 (20 draws)")
    fig.suptitle("Accuracy by alpha (shown only; not used to pick)", x=0.06, ha="left",
                 fontsize=13, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t4_alpha", animate)


def topic4(out: Path = Path("docs"), animate: bool = True, seeds=data.SEEDS,
           alphas=ALPHAS_SPREAD) -> dict:
    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load()
    runs, result = {}, {}

    def by_round(history, hidden, n):
        a = [float((h[hidden] == y[hidden]).mean()) for h in history]
        return a + [a[-1]] * (n - len(a))  # settled: the answer stays put

    for kernel in KERNELS:
        runs[kernel], curve, prop_curve, vs_prop, prop_accs = [], [], [], [], []
        for s in seeds:
            hidden = np.ones(len(y), bool)
            hidden[data.draw(s)] = False
            r = evaluate.spreading(s, kernel, X=X, y=y, keep_history=True)
            r["partial"] = np.where(hidden, -1, y)
            curve.append(by_round(r["model"].history_, hidden, 30))
            p = evaluate.propagation(s, kernel, X=X, y=y, keep_history=True)
            prop_curve.append(by_round(p["model"].history_, hidden, 1000))
            prop_accs.append(p["acc"])
            vs_prop.append(r["acc"] - p["acc"])
            r["model"].history_ = None
            runs[kernel].append(r)
        summ = _prop_summary(runs[kernel])
        summ["overruled"] = float(np.mean([r["overruled"] for r in runs[kernel]]))
        summ["zero_rows"] = float(np.mean([r["zero_rows"] for r in runs[kernel]]))
        summ["vs_prop"] = {"mean": float(np.mean(vs_prop)), "min": min(vs_prop),
                           "max": max(vs_prop), "wins": int(sum(d > 0 for d in vs_prop)),
                           "per_seed": vs_prop}
        summ["prop_acc"] = float(np.mean(prop_accs))
        summ["acc_by_round"] = [float(v) for v in np.mean(curve, axis=0)]
        summ["prop_acc_by_round"] = [float(v) for v in np.mean(prop_curve, axis=0)]
        result[kernel] = summ

    sweep = {"values": list(alphas)}
    for k in KERNELS:
        rs = [[evaluate.spreading(s, k, X=X, y=y, alpha=a) for s in seeds] for a in alphas]
        sweep[k] = [float(np.mean([r["acc"] for r in row])) for row in rs]
        sweep[f"{k}_zero_rows"] = [float(np.mean([r["zero_rows"] for r in row])) for row in rs]
    result["sweep"] = {"alpha": sweep,
                       "note": "shown only; alpha stays at scikit-learn's default 0.2"}
    result["sklearn_match"] = _spreading_match(runs, X)
    _rounds_chart_t4(result, result["knn"]["floor"]["mean"], fig_dir, animate)
    _spread_gain_chart(result, fig_dir, animate)
    _alpha_chart(result, fig_dir, animate)
    (data_dir / "t4.json").write_text(json.dumps(result, indent=1))
    return result


STARTS = (5, 10, 20, 30)  # shown only; start stays at 10
BATCHES = (1, 5, 10)  # shown only; batch stays at 5
ACTIVE = {"least_confidence": "least confidence", "margin": "margin", "entropy": "entropy"}
PICKERS = {"spreading": "label spreading (RBF)", "softmax": "softmax"}


def _sklearn_example() -> dict:
    """Re-run scikit-learn's digits active-learning example and ours side by side."""
    from scipy import stats
    from sklearn import datasets
    from sklearn.semi_supervised import LabelSpreading as SkLS  # answer key only

    from ss.spreading import LabelSpreading

    d = datasets.load_digits()
    idx = np.arange(len(d.data))
    np.random.RandomState(0).shuffle(idx)
    Xe, ye = d.data[idx[:330]], d.target[idx[:330]]
    unl, equal = np.arange(330)[40:], 0
    for _ in range(5):
        yt = ye.copy()
        yt[unl] = -1
        ent = stats.distributions.entropy(SkLS(gamma=0.25, max_iter=20).fit(Xe, yt)
                                          .label_distributions_.T)
        order = np.argsort(ent)[::-1]
        theirs = order[np.isin(order, unl)][:5]
        ours = active.query(LabelSpreading(gamma=0.25, max_iter=20).fit(Xe, yt)
                            .label_distributions_, unl, "entropy", 5)
        equal += sorted(theirs.tolist()) == sorted(ours.tolist())
        unl = np.setdiff1d(unl, theirs)
    return {"rounds": 5, "equal": equal}


def _curve_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (picker, title) in zip(axes, PICKERS.items(), strict=True):
        r = result[picker]
        n = r["random"]["by_labels"]["n"]
        # a legend, not line-end labels: the asked-for lines end within a point of each other
        for i, (s, label) in enumerate(ACTIVE.items()):
            ax.plot(n, r[s]["by_labels"]["acc"], color=plots.SERIES[i], lw=2, label=label)
        ax.plot(n, r["random"]["by_labels"]["acc"], color=plots.MUTED, ls="--", lw=1.5,
                label="random")
        ax.legend(loc="lower right", frameon=False, fontsize=9)
        ax.set_xticks(n)
        ax.set_xlabel("labels used (10 random, then 5 asked for at a time)")
        ax.set_title(title, fontsize=11)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_ylabel("mean accuracy on the 497 (20 draws)")
    fig.suptitle("Asking for the least certain pictures vs random labels", x=0.06, ha="left",
                 fontsize=13, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t5_curve", animate)


def _active_gain_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axhline(0, color=plots.MUTED, lw=1)
    groups = [(p, s) for p in PICKERS for s in ACTIVE]
    for x, (p, s) in enumerate(groups):
        g = np.array(result[p][s]["gain"]["per_seed"])
        ax.scatter(x + np.linspace(-0.15, 0.15, len(g)), g, s=20, color=plots.SERIES[6],
                   zorder=3)
        m = result[p][s]["gain"]["mean"]
        ax.plot([x - 0.25, x + 0.25], [m, m], color=plots.TEXT, lw=2)
        ax.text(x + 0.27, m, f"{m:+.1%}\n{result[p][s]['wins']} of {len(g)}", va="center",
                fontsize=8.5, color=plots.TEXT)
    ax.set_xticks(range(len(groups)),
                  [f"{ACTIVE[s]}\n{'spreading' if p == 'spreading' else 'softmax'}"
                   for p, s in groups], fontsize=9)
    ax.set_xlim(-0.5, len(groups) - 0.2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
    ax.set_ylabel("accuracy at 50 labels:\nasked for minus random (same draw)")
    ax.set_title("Asked-for labels vs random labels, draw by draw")
    plots.save(fig, fig_dir, "t5_gain", animate)


def _active_sweep_chart(sweep, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axhline(0, color=plots.MUTED, lw=1)
    starts = sweep["starts"]
    for i, b in enumerate(sweep["batches"]):
        g = sweep["gain"][str(b)]
        ax.plot(starts, g, color=plots.MUTED, marker="o", ms=5, lw=1.5, alpha=0.5 + 0.25 * i)
        plots.label_line_end(ax, starts[-1], g[-1], f"{b} at a time", plots.MUTED)
    if 10 in starts and "5" in sweep["gain"]:
        v = sweep["gain"]["5"][starts.index(10)]
        ax.plot(10, v, marker="o", ms=8, color=plots.TEXT, zorder=3)
        ax.annotate("start 10, 5 at a time\n(fixed in advance)", (10, v), xytext=(8, -95),
                    textcoords="offset points", va="top", fontsize=9, color=plots.TEXT_2,
                    arrowprops={"arrowstyle": "-", "color": plots.TEXT_2, "lw": 0.8})
    ax.set_xticks(starts)
    ax.set_xlim(starts[0] - 2, starts[-1] + 12)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.1%}")
    ax.set_xlabel("random labels before asking starts")
    ax.set_ylabel("entropy minus random at 50 labels\n(mean of 20 draws)")
    ax.set_title("Start size and batch size (shown only; not used to pick)")
    plots.save(fig, fig_dir, "t5_sweep", animate)


def topic5(out: Path = Path("docs"), animate: bool = True, seeds=data.SEEDS, starts=STARTS,
           batches=BATCHES) -> dict:
    from ss import graph

    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load()
    S = graph.normalised(graph.rbf(X, 20.0))  # same graph for every draw: labels don't change it
    splits = {s: data.split(s, y) for s in seeds}

    def go(s, strategy, picker="spreading", **kw):
        return active.run(s, strategy, picker, X=X, y=y, S=S, split=splits[s], **kw)

    result, runs = {}, {}
    for picker in PICKERS:
        runs[picker] = {st: [go(s, st, picker) for s in seeds] for st in ("random", *ACTIVE)}
        rand = [r["acc"][-1] for r in runs[picker]["random"]]
        res = {}
        for st, rs in runs[picker].items():
            acc = [r["acc"][-1] for r in rs]
            res[st] = {"acc": {"mean": float(np.mean(acc)), "min": min(acc), "max": max(acc),
                               "per_seed": acc},
                       "by_labels": {"n": rs[0]["n_labels"],
                                     "acc": [float(v) for v in np.mean([r["acc"] for r in rs],
                                                                       axis=0)]}}
            if st != "random":
                g = [a - b for a, b in zip(acc, rand, strict=True)]
                res[st]["gain"] = {"mean": float(np.mean(g)), "min": min(g), "max": max(g),
                                   "per_seed": g}
                res[st]["wins"] = int(sum(v > 0 for v in g))
        result[picker] = res
    sp = runs["spreading"]
    result["digits_seen"] = {
        "start": float(np.mean([r["digits_seen"][0] for r in sp["random"]])),
        "random_50": float(np.mean([r["digits_seen"][-1] for r in sp["random"]])),
        "entropy_50": float(np.mean([r["digits_seen"][-1] for r in sp["entropy"]])),
        "missing_draws": {  # draws whose labels still miss at least one digit
            "start": int(sum(r["digits_seen"][0] < 10 for r in sp["random"])),
            "random_50": int(sum(r["digits_seen"][-1] < 10 for r in sp["random"])),
            "entropy_50": int(sum(r["digits_seen"][-1] < 10 for r in sp["entropy"])),
        },
    }
    gain = {}
    for b in batches:
        gain[str(b)] = []
        for st in starts:
            e = [go(s, "entropy", start=st, batch=b)["acc"][-1] for s in seeds]
            r = [go(s, "random", start=st, batch=b)["acc"][-1] for s in seeds]
            gain[str(b)].append(float(np.mean(e) - np.mean(r)))
    result["sweep"] = {"starts": list(starts), "batches": list(batches), "gain": gain,
                       "note": "shown only; start 10 and batch 5 are fixed in advance"}
    result["sklearn_example"] = _sklearn_example()
    _curve_chart(result, fig_dir, animate)
    _active_gain_chart(result, fig_dir, animate)
    _active_sweep_chart(result["sweep"], fig_dir, animate)
    (data_dir / "t5.json").write_text(json.dumps(result, indent=1))
    return result


LABELS = (10, 20, 30, 50, 75, 100, 150, 200)  # fixed before any topic 6 run
METHODS = {"softmax": "softmax only", "self_training": "self-training",
           "propagation": "label propagation", "spreading": "label spreading",
           "active": "asked for + spreading"}


def _stats(v) -> dict:
    return {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}


def _all_curve_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ns = result["labels"]
    ceil = result["ceiling"]
    ax.axhline(ceil, color=plots.MUTED, ls=":", lw=1.2)
    ax.text(ns[0], ceil + 0.005,
            f"all 1,797 labels: {ceil:.1%} (5-fold CV, a different scoring set)",
            fontsize=8.5, color=plots.TEXT_2, va="bottom")
    for i, (m, label) in enumerate(METHODS.items()):
        acc = result["methods"][m]["by_labels"]["mean"]
        ls = "--" if m == "softmax" else "-"
        ax.plot(ns, acc, color=plots.SERIES[i], lw=2, ls=ls, marker="o", ms=4, label=label)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("labels used (log scale)")
    ax.set_ylabel("mean accuracy on the 497 (20 draws)")
    ax.set_title("Accuracy against number of labels, every method")
    plots.save(fig, fig_dir, "t6_curve", animate)


def _all_gain_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axhline(0, color=plots.MUTED, lw=1)
    groups = [m for m in METHODS if m != "softmax"]
    for x, m in enumerate(groups):
        d = result["methods"][m]["gain_at_50"]
        g = np.array(d["per_seed"])
        ax.scatter(x + np.linspace(-0.15, 0.15, len(g)), g, s=20, color=plots.SERIES[6],
                   zorder=3)
        ax.plot([x - 0.25, x + 0.25], [d["mean"], d["mean"]], color=plots.TEXT, lw=2)
        ax.text(x + 0.27, d["mean"], f"{d['mean']:+.1%}\n{d['wins']} of {len(g)}",
                va="center", fontsize=8.5, color=plots.TEXT)
    ax.set_xticks(range(len(groups)), [METHODS[m] for m in groups], fontsize=9)
    ax.set_xlim(-0.5, len(groups) - 0.2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
    ax.set_ylabel("accuracy at 50 labels:\nmethod minus softmax only (same draw)")
    ax.set_title("What each method adds to 50 labels, draw by draw")
    plots.save(fig, fig_dir, "t6_gain", animate)


def _equal_chart(result, fig_dir, animate) -> None:
    import matplotlib.pyplot as plt

    e = result["equal"]
    ns = result["labels"]
    rand = result["methods"]["spreading"]["by_labels"]["mean"]
    act = result["methods"]["active"]["by_labels"]["mean"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[1.6, 1])
    # a legend, not line-end labels: the two lines end within a point of each other
    ax.plot(ns, act, color=plots.SERIES[4], lw=2, marker="o", ms=4, label="asked for (entropy)")
    ax.plot(ns, rand, color=plots.MUTED, ls="--", lw=1.8, marker="o", ms=4, label="random labels")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    t, n_eq = e["mean_curve"]["target"], e["mean_curve"]["n"]
    if n_eq is not None:
        ax.plot([50, n_eq], [t, t], color=plots.TEXT, lw=1, ls=":")
        ax.plot([n_eq, n_eq], [ax.get_ylim()[0], t], color=plots.TEXT, lw=1, ls=":")
        ax.annotate(f"50 asked for ≈ {n_eq:.0f} random", (n_eq, t), xytext=(-8, -80),
                    textcoords="offset points", ha="right", fontsize=9, color=plots.TEXT)
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlim(ns[0] * 0.9, ns[-1] * 1.1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("labels used (log scale)")
    ax.set_ylabel("mean accuracy on the 497 (20 draws)")
    ax.set_title("Label spreading: asked-for vs random labels", fontsize=11)
    per = e["per_seed"]
    cap = ns[-1] * 1.15  # where draws that never get there are drawn
    vals = np.array([cap if v is None else v for v in per])
    ax2.scatter(vals, np.random.default_rng(0).uniform(-0.3, 0.3, len(vals)),
                color=[plots.MUTED if v is None else plots.SERIES[6] for v in per], s=24)
    if e["median"] is not None:
        ax2.axvline(e["median"], color=plots.TEXT, lw=1.5)
        ax2.text(e["median"], 0.42, f"median {e['median']:.0f}", ha="center", fontsize=9,
                 color=plots.TEXT)
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_yticks([])
    ax2.set_xlim(40, cap * 1.1)
    ticks = [n for n in (50, 100, 150, 200) if n <= ns[-1]]
    ax2.set_xticks([*ticks, cap], [*map(str, ticks), f">{ns[-1]}"])
    if e["never"]:
        ax2.text(cap, -0.5, f"{e['never']} never", ha="center", fontsize=8.5,
                 color=plots.TEXT_2)
    ax2.set_xlabel("random labels needed to match 50 asked for")
    ax2.set_title("Each of the 20 draws", fontsize=11)
    fig.tight_layout()
    plots.save(fig, fig_dir, "t6_equal", animate)


def _median_or_none(eq):
    """Median with never-reached draws (None) above every reached one; None if that is where
    the median falls (more than half never reached)."""
    m = float(np.median([v if v is not None else np.inf for v in eq]))
    return None if np.isinf(m) else m


def topic6(out: Path = Path("docs"), animate: bool = True, seeds=data.SEEDS,
           labels=LABELS) -> dict:
    from ss import graph

    labels = list(labels)
    if 50 not in labels:
        raise ValueError("labels must include 50")
    i50 = labels.index(50)
    plots.style()
    fig_dir, data_dir = out / "img", out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X, y = data.load()
    W = graph.rbf(X, 20.0)  # one graph for all draws: labels don't change it
    T, S = graph.transition(W), graph.normalised(W)
    per = {m: [] for m in METHODS}  # per draw: accuracy at each label count
    for s in seeds:
        score, pool = data.split(s, y)
        seq = active.order(s, pool)
        rows = {m: [] for m in METHODS if m != "active"}
        for n in labels:
            for m, guess in evaluate.methods(seq[:n], X, y, T, S).items():
                rows[m].append(float((guess[score] == y[score]).mean()))
        a = active.run(s, "entropy", X=X, y=y, S=S, split=(score, pool), budget=labels[-1])
        rows["active"] = [a["acc"][a["n_labels"].index(n)] for n in labels]
        for m, v in rows.items():
            per[m].append(v)
    result = {"labels": labels, "seeds": len(per["softmax"]), "methods": {}}
    for m, rs in per.items():
        arr = np.array(rs)
        d = {"by_labels": {k: [float(f(arr[:, j])) for j in range(len(labels))]
                           for k, f in (("mean", np.mean), ("min", np.min), ("max", np.max))},
             "per_seed": rs}
        if m != "softmax":
            g = arr - np.array(per["softmax"])
            d["gain_by_labels"] = [float(v) for v in g.mean(axis=0)]
            d["wins_by_labels"] = [int(v) for v in (g > 0).sum(axis=0)]
            d["gain_at_50"] = {**_stats(g[:, i50]), "per_seed": g[:, i50].tolist(),
                               "wins": int((g[:, i50] > 0).sum())}
        result["methods"][m] = d
    g = np.array(per["active"]) - np.array(per["spreading"])  # same draw, same start labels
    result["active_vs_random"] = {"gain_by_labels": [float(v) for v in g.mean(axis=0)],
                                  "wins_by_labels": [int(v) for v in (g > 0).sum(axis=0)]}
    targets = [r[i50] for r in per["active"]]
    eq = [evaluate.equal_labels(labels, r, t) for r, t in zip(per["spreading"], targets,
                                                                strict=True)]
    reached = [v for v in eq if v is not None]
    mean_t = float(np.mean(targets))
    result["equal"] = {
        "per_seed": eq, "never": len(eq) - len(reached),
        # draws that never get there count as above every reached value for the median
        "median": _median_or_none(eq),
        "min": min(reached) if reached else None, "max": max(reached) if reached else None,
        "mean_curve": {"target": mean_t, "n": evaluate.equal_labels(
            labels, result["methods"]["spreading"]["by_labels"]["mean"], mean_t)},
    }
    result["ceiling"] = evaluate.ceiling()["mean"]
    _all_curve_chart(result, fig_dir, animate)
    _all_gain_chart(result, fig_dir, animate)
    _equal_chart(result, fig_dir, animate)
    (data_dir / "t6.json").write_text(json.dumps(result, indent=1))
    return result
