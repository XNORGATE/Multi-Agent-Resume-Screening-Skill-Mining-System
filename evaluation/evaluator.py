"""
evaluator.py - Aggregates all evaluation signals from the pipeline:
    * Multi-classifier macro-F1 / accuracy / top-3 accuracy
    * Skill extraction precision & recall (against manual annotations)
    * Skill-overlap @ k - a domain-specific metric measuring how well
      a predicted category's top skills cover the resume's own skills
    * Confusable category-pair error analysis
Owner: Member 1 (Cheng-hsiu Tsai)
"""

import os
import json
import numpy as np
import pandas as pd
from collections import Counter


class Evaluator:
    def __init__(self, config):
        self.config = config

    # ------------------------------------------------------------------
    # Top-level report
    # ------------------------------------------------------------------

    def report(self, screening_results: dict, df: pd.DataFrame,
               miner_results: dict, cluster_results: dict | None = None) -> dict:
        os.makedirs(self.config.RESULTS_DIR, exist_ok=True)

        skill_p, skill_r = self.skill_extraction_pr(df)
        overlap = self.skill_overlap_at_k(df, miner_results.get("top_per_category", {}))
        confusable = self.confusable_pairs()

        models_block = {
            "logistic_regression": self._scrub(screening_results["logistic_regression"]),
            "linear_svm": self._scrub(screening_results["linear_svm"]),
            "random_forest": self._scrub(screening_results["random_forest"]),
            "keyword_baseline": screening_results["keyword_baseline"],
        }
        if "skill_augmented_lr" in screening_results:
            models_block["skill_augmented_lr"] = self._scrub(screening_results["skill_augmented_lr"])

        metrics = {
            "models": models_block,
            "winner": screening_results["winner"],
            "lr_grid_search": screening_results["lr_grid"],
            "svm_grid_search": screening_results["svm_grid"],
            "skill_extraction": {
                "precision": skill_p,
                "recall": skill_r,
                "f1": self._f1(skill_p, skill_r),
            },
            "skill_overlap_at_k": overlap,
            "dataset": {
                "train_size": screening_results["train_size"],
                "val_size": screening_results["val_size"],
                "test_size": screening_results["test_size"],
                "n_categories": len(screening_results["label_classes"]),
            },
            "skill_mining": {
                "top_skills_rows": miner_results["top_skills_rows"],
                "cooccurrence_rows": miner_results["cooccurrence_rows"],
                "gap_examples": miner_results["gap_examples"],
                "apriori": miner_results.get("apriori", {}),
            },
            "clustering": cluster_results if cluster_results else None,
            "confusable_pairs": confusable,
        }

        out = os.path.join(self.config.RESULTS_DIR, "metrics.json")
        with open(out, "w") as f:
            json.dump(metrics, f, indent=2, default=float)

        self._print_summary(metrics)
        return metrics

    # ------------------------------------------------------------------
    # Skill extraction precision / recall against manual annotations
    # ------------------------------------------------------------------

    def skill_extraction_pr(self, df: pd.DataFrame):
        path = self.config.MANUAL_ANNOTATIONS_PATH
        if not os.path.exists(path):
            return None, None

        ann = pd.read_csv(path)
        if "csv_row" not in df.columns:
            return None, None
        lookup = df.set_index("csv_row")["skills"]

        precisions, recalls = [], []
        for _, row in ann.iterrows():
            csv_row = int(row["resume_index"])
            if csv_row not in lookup.index:
                continue
            extracted = set(s.strip().lower() for s in lookup.loc[csv_row] if s and s.strip())
            expected = set(s.strip().lower() for s in str(row["expected_skills"]).split(",") if s.strip())
            if extracted:
                precisions.append(len(expected & extracted) / len(extracted))
            if expected:
                recalls.append(len(expected & extracted) / len(expected))

        precision = float(np.mean(precisions)) if precisions else 0.0
        recall = float(np.mean(recalls)) if recalls else 0.0
        return precision, recall

    # ------------------------------------------------------------------
    # Skill-overlap @ k - domain-specific metric
    # ------------------------------------------------------------------

    def skill_overlap_at_k(self, df: pd.DataFrame, top_per_cat: dict) -> dict:
        k = self.config.SKILL_OVERLAP_K
        per_cat = {}
        for cat, cat_top in top_per_cat.items():
            cat_top_k = set(cat_top[:k])
            sub = df[df["category"] == cat]
            if sub.empty or not cat_top_k:
                per_cat[cat] = 0.0
                continue
            scores = []
            for skills in sub["skills"]:
                owned = set(skills)
                if not owned:
                    continue
                # Recall-style overlap: fraction of category's top-k present in resume
                scores.append(len(cat_top_k & owned) / len(cat_top_k))
            per_cat[cat] = float(np.mean(scores)) if scores else 0.0

        macro = float(np.mean(list(per_cat.values()))) if per_cat else 0.0
        return {"k": k, "macro": macro, "per_category": per_cat}

    # ------------------------------------------------------------------
    # Confusable category pairs from saved predictions
    # ------------------------------------------------------------------

    def confusable_pairs(self, top_n: int = 10) -> list:
        path = os.path.join(self.config.RESULTS_DIR, "predictions.csv")
        if not os.path.exists(path):
            return []
        df = pd.read_csv(path)
        pred_col = [c for c in df.columns if c.startswith("pred_") and c != "pred_keyword_baseline"]
        if not pred_col:
            return []
        pred_col = pred_col[0]
        bad = df[df["category"] != df[pred_col]]
        bag = Counter()
        for _, r in bad.iterrows():
            key = tuple(sorted([r["category"], r[pred_col]]))
            bag[key] += 1
        return [
            {"category_a": a, "category_b": b, "errors": int(c)}
            for (a, b), c in bag.most_common(top_n)
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _scrub(d: dict) -> dict:
        # remove non-serializable numpy arrays before saving JSON
        return {k: v for k, v in d.items() if k not in ("y_pred",)}

    @staticmethod
    def _f1(p, r):
        if p is None or r is None:
            return None
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)

    def _print_summary(self, m: dict):
        print("\n" + "=" * 60)
        print("Evaluation Summary")
        print("=" * 60)
        for name, vals in m["models"].items():
            f1 = vals.get("macro_f1", float("nan"))
            acc = vals.get("accuracy", float("nan"))
            top3 = vals.get("top3_accuracy")
            top3s = f"{top3:.4f}" if top3 is not None else "n/a"
            print(f"  {name:<22s}  macro-F1={f1:.4f}  acc={acc:.4f}  top3={top3s}")
        print(f"  Winner:  {m['winner']}")
        print(f"\n  Skill extraction:")
        sx = m["skill_extraction"]
        if sx["precision"] is None:
            print("    (manual_annotations.csv missing - skipped)")
        else:
            print(f"    precision={sx['precision']:.4f}  recall={sx['recall']:.4f}  f1={sx['f1']:.4f}")
        print(f"\n  Skill-overlap@{m['skill_overlap_at_k']['k']} (macro): "
              f"{m['skill_overlap_at_k']['macro']:.4f}")
        print(f"\n  Top confusable category pairs:")
        for row in m["confusable_pairs"][:5]:
            print(f"    {row['category_a']:<25s} <-> {row['category_b']:<25s} {row['errors']}")

        ap = m.get("skill_mining", {}).get("apriori", {}) or {}
        if ap:
            print(f"\n  Apriori: {ap.get('n_frequent_itemsets', 0)} freq itemsets, "
                  f"{ap.get('n_rules', 0)} rules (min_sup={ap.get('min_support')}, "
                  f"min_conf={ap.get('min_confidence')})")
        cl = m.get("clustering")
        if cl:
            print(f"\n  K-means: best k={cl['best_k']}, silhouette={cl['silhouette']:.4f}, "
                  f"purity={cl['purity']:.4f} (n={cl['n_used']})")
        print()
