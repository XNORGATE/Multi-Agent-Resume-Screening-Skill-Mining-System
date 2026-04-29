"""
figures.py - Generate publication-ready figures for the final report.
Outputs are written to config.FIGURES_DIR.
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_all_figures(config, df, screen_results, miner_results, metrics, cluster_results=None):
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    _classifier_comparison(config, screen_results)
    _grid_search_curve(config, screen_results)
    _per_category_f1(config)
    _category_distribution(config, df)
    _top_skills_bar(config, miner_results.get("top_per_category", {}))
    _cooccurrence_heatmap(config)
    _skill_overlap_bar(config, metrics["skill_overlap_at_k"])
    _confusable_pairs_bar(config, metrics["confusable_pairs"])
    _apriori_top_rules(config, miner_results.get("apriori", {}))
    if cluster_results:
        _cluster_sweep(config, cluster_results)
        _cluster_alignment(config, cluster_results)


def _classifier_comparison(config, results):
    keys = ["logistic_regression", "linear_svm", "random_forest", "keyword_baseline"]
    if "skill_augmented_lr" in results:
        keys.insert(1, "skill_augmented_lr")
    names, f1s, accs = [], [], []
    for key in keys:
        m = results[key]
        names.append(key.replace("_", "\n"))
        f1s.append(m["macro_f1"])
        accs.append(m["accuracy"])

    x = np.arange(len(names))
    w = 0.4
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(names)), 4))
    ax.bar(x - w / 2, f1s, w, label="macro-F1", color="#3b6ea5")
    ax.bar(x + w / 2, accs, w, label="accuracy", color="#a5713b")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Classifier comparison on the held-out test set")
    ax.legend()
    for i, (f, a) in enumerate(zip(f1s, accs)):
        ax.text(i - w / 2, f + 0.02, f"{f:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "classifier_comparison.png"), dpi=150)
    plt.close(fig)


def _grid_search_curve(config, results):
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, key in [("Logistic Regression", "lr_grid"), ("Linear SVM", "svm_grid")]:
        history = results[key]
        Cs = [h["C"] for h in history]
        f1 = [h["val_macro_f1"] for h in history]
        ax.plot(Cs, f1, marker="o", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Regularization C (log scale)")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Hyper-parameter grid search")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "grid_search.png"), dpi=150)
    plt.close(fig)


def _per_category_f1(config):
    cands = [f for f in os.listdir(config.RESULTS_DIR) if f.startswith("per_category_") and f.endswith(".csv")]
    if not cands:
        return
    path = os.path.join(config.RESULTS_DIR, sorted(cands)[0])
    df = pd.read_csv(path).sort_values("f1", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(6, 0.3 * len(df))))
    ax.barh(df["category"], df["f1"], color="#3b6ea5")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score")
    ax.set_title("Per-category F1 (winning model)")
    for i, v in enumerate(df["f1"].values):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "per_category_f1.png"), dpi=150)
    plt.close(fig)


def _category_distribution(config, df):
    counts = df["category"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, max(6, 0.3 * len(counts))))
    ax.barh(counts.index, counts.values, color="#5e8d6f")
    ax.set_xlabel("Number of resumes")
    ax.set_title("Resume count per category")
    for i, v in enumerate(counts.values):
        ax.text(v + 1, i, str(int(v)), va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "category_distribution.png"), dpi=150)
    plt.close(fig)


def _top_skills_bar(config, top_per_cat):
    if not top_per_cat:
        return
    # Show top 5 skills for up to 6 categories (2x3 grid)
    cats = sorted(top_per_cat.keys())[:6]
    if not cats:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes = axes.flatten()
    for ax, cat in zip(axes, cats):
        skills = top_per_cat[cat][:5]
        if not skills:
            ax.set_visible(False)
            continue
        ax.barh(range(len(skills)), [len(skills) - i for i in range(len(skills))],
                color="#a5713b")
        ax.set_yticks(range(len(skills)))
        ax.set_yticklabels(skills, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(cat, fontsize=9)
        ax.set_xticks([])
    for ax in axes[len(cats):]:
        ax.set_visible(False)
    plt.suptitle("Top-5 skills per category (sample)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "top_skills_per_category.png"), dpi=150)
    plt.close(fig)


def _cooccurrence_heatmap(config):
    path = os.path.join(config.RESULTS_DIR, "cooccurrence.csv")
    if not os.path.exists(path):
        return
    co = pd.read_csv(path)
    if co.empty:
        return
    # Build small heatmap from top pairs
    skills = pd.unique(co[["skill_a", "skill_b"]].values.ravel())[:15]
    matrix = pd.DataFrame(0, index=skills, columns=skills)
    for _, r in co.iterrows():
        if r["skill_a"] in skills and r["skill_b"] in skills:
            matrix.loc[r["skill_a"], r["skill_b"]] = r["count"]
            matrix.loc[r["skill_b"], r["skill_a"]] = r["count"]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix.values, cmap="Blues")
    ax.set_xticks(range(len(skills)))
    ax.set_yticks(range(len(skills)))
    ax.set_xticklabels(skills, rotation=70, ha="right", fontsize=7)
    ax.set_yticklabels(skills, fontsize=7)
    ax.set_title("Skill co-occurrence (top pairs)")
    plt.colorbar(im, ax=ax, fraction=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "cooccurrence_heatmap.png"), dpi=150)
    plt.close(fig)


def _skill_overlap_bar(config, overlap):
    per_cat = overlap.get("per_category", {})
    if not per_cat:
        return
    items = sorted(per_cat.items(), key=lambda kv: kv[1], reverse=True)
    cats = [c for c, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, max(5, 0.3 * len(cats))))
    ax.barh(cats, vals, color="#7a5e8d")
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Skill-overlap @ k={overlap['k']}")
    ax.set_title("Per-category skill-overlap @ k (higher = better)")
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "skill_overlap_at_k.png"), dpi=150)
    plt.close(fig)


def _apriori_top_rules(config, apriori_meta):
    rules = apriori_meta.get("top_rules", [])[:12]
    if not rules:
        return
    labels = [
        f"{', '.join(r['antecedent'])} → {', '.join(r['consequent'])}"
        for r in rules
    ]
    lifts = [r["lift"] for r in rules]
    confs = [r["confidence"] for r in rules]
    fig, ax = plt.subplots(figsize=(8, max(5, 0.4 * len(rules))))
    y = np.arange(len(rules))
    ax.barh(y, lifts, color="#3b6ea5", height=0.6, label="lift")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Lift")
    ax.set_title(f"Apriori top rules (min_sup={apriori_meta.get('min_support', '')}, min_conf={apriori_meta.get('min_confidence', '')})")
    for i, (l, c) in enumerate(zip(lifts, confs)):
        ax.text(l + 0.05, i, f"lift={l:.2f}, conf={c:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, max(lifts) * 1.6)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "apriori_rules.png"), dpi=150)
    plt.close(fig)


def _cluster_sweep(config, cluster_results):
    sweep = cluster_results.get("sweep", [])
    if not sweep:
        return
    ks = [s["k"] for s in sweep]
    sil = [s["silhouette"] for s in sweep]
    pur = [s["purity"] for s in sweep]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ks, sil, marker="o", color="#3b6ea5", label="Silhouette")
    ax1.set_xlabel("K (number of clusters)")
    ax1.set_ylabel("Silhouette", color="#3b6ea5")
    ax1.tick_params(axis="y", labelcolor="#3b6ea5")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(ks, pur, marker="s", color="#a5713b", label="Purity")
    ax2.set_ylabel("Purity vs. categories", color="#a5713b")
    ax2.tick_params(axis="y", labelcolor="#a5713b")
    ax1.set_title(f"K-means sweep (n={cluster_results.get('n_used', '')} resumes)")
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "cluster_sweep.png"), dpi=150)
    plt.close(fig)


def _cluster_alignment(config, cluster_results):
    rows = cluster_results.get("top_per_cluster", [])
    if not rows:
        return
    rows = sorted(rows, key=lambda r: r["dominant_share"], reverse=True)
    labels = [f"C{r['cluster']:02d}: {r['dominant_category']} (n={r['size']})" for r in rows]
    shares = [r["dominant_share"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, max(5, 0.32 * len(rows))))
    ax.barh(labels, shares, color="#5e8d6f")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of dominant category in cluster (purity)")
    ax.set_title(f"Cluster -> category alignment (k={cluster_results['best_k']})")
    for i, v in enumerate(shares):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "cluster_alignment.png"), dpi=150)
    plt.close(fig)


def _confusable_pairs_bar(config, pairs):
    if not pairs:
        return
    pairs = pairs[:10]
    labels = [f"{p['category_a']}\n<>\n{p['category_b']}" for p in pairs]
    counts = [p["errors"] for p in pairs]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(pairs)), counts, color="#b8453d")
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels(labels, fontsize=7, rotation=0)
    ax.set_ylabel("Errors (test set)")
    ax.set_title("Most confusable category pairs")
    for i, v in enumerate(counts):
        ax.text(i, v + 0.1, str(v), ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "confusable_pairs.png"), dpi=150)
    plt.close(fig)
