"""
skill_miner.py - Aggregates extracted skills for downstream data-mining
analyses: top-N skills per category, skill co-occurrence, Apriori
frequent-itemset mining + association rules, and per-resume skill-gap
recommendations.
Owner: Member 4 (Faisal Barkat Khorasi)
"""

import os
import itertools
import pandas as pd
from collections import Counter, defaultdict

from mining.apriori import apriori, association_rules


class SkillMiner:
    def __init__(self, config):
        self.config = config

    def run(self, df: pd.DataFrame) -> dict:
        os.makedirs(self.config.RESULTS_DIR, exist_ok=True)
        top_per_cat = self._top_skills(df)
        cooc = self._cooccurrence(df)
        gaps = self._skill_gaps(df, top_per_cat)
        rules_meta = self._apriori_rules(df)
        return {
            "top_skills_rows": len(top_per_cat),
            "cooccurrence_rows": len(cooc),
            "gap_examples": len(gaps),
            "top_per_category": top_per_cat,
            "apriori": rules_meta,
        }

    # ------------------------------------------------------------------

    def _top_skills(self, df: pd.DataFrame) -> dict:
        rows = []
        top_per_cat = {}
        for cat in sorted(df["category"].unique()):
            sub = df[df["category"] == cat]
            bag = Counter()
            for skills in sub["skills"]:
                bag.update(skills)
            top = bag.most_common(self.config.TOP_N_SKILLS)
            top_per_cat[cat] = [s for s, _ in top]
            for skill, count in top:
                rows.append({"category": cat, "skill": skill, "count": count})
        out = os.path.join(self.config.RESULTS_DIR, "top_skills_per_category.csv")
        pd.DataFrame(rows).to_csv(out, index=False)
        return top_per_cat

    def _cooccurrence(self, df: pd.DataFrame) -> list:
        pair_counts = Counter()
        for skills in df["skills"]:
            unique = sorted(set(skills))
            for a, b in itertools.combinations(unique, 2):
                pair_counts[(a, b)] += 1
        kept = [
            {"skill_a": a, "skill_b": b, "count": c}
            for (a, b), c in pair_counts.most_common(self.config.TOP_N_COOCCURRENCE)
            if c >= self.config.MIN_COOCCURRENCE
        ]
        out = os.path.join(self.config.RESULTS_DIR, "cooccurrence.csv")
        pd.DataFrame(kept).to_csv(out, index=False)
        return kept

    def _apriori_rules(self, df: pd.DataFrame) -> dict:
        """Run Apriori on extracted skill lists and persist rules CSV."""
        transactions = [s for s in df["skills"] if s]
        n, itemsets = apriori(
            transactions,
            min_support=self.config.APRIORI_MIN_SUPPORT,
            max_k=self.config.APRIORI_MAX_K,
        )
        rules = association_rules(itemsets, min_confidence=self.config.APRIORI_MIN_CONFIDENCE)
        # itemset summary
        summary = []
        for k in sorted(itemsets.keys()):
            for s, sup in sorted(itemsets[k], key=lambda x: x[1], reverse=True):
                summary.append({"k": k, "itemset": ", ".join(sorted(s)), "support": round(sup, 4)})
        pd.DataFrame(summary).to_csv(
            os.path.join(self.config.RESULTS_DIR, "frequent_itemsets.csv"), index=False
        )
        rules_df = pd.DataFrame([{
            "antecedent": ", ".join(r["antecedent"]),
            "consequent": ", ".join(r["consequent"]),
            "support": r["support"],
            "confidence": r["confidence"],
            "lift": r["lift"],
        } for r in rules])
        rules_df.to_csv(os.path.join(self.config.RESULTS_DIR, "association_rules.csv"), index=False)

        return {
            "n_transactions": n,
            "min_support": self.config.APRIORI_MIN_SUPPORT,
            "min_confidence": self.config.APRIORI_MIN_CONFIDENCE,
            "max_k": self.config.APRIORI_MAX_K,
            "n_frequent_itemsets": len(summary),
            "n_rules": len(rules),
            "n_itemsets_per_k": {k: len(v) for k, v in itemsets.items()},
            "top_rules": rules[:25],
        }

    def _skill_gaps(self, df: pd.DataFrame, top_per_cat: dict) -> list:
        rows = []
        cats = sorted(df["category"].unique())
        # Pick up to SKILL_GAP_EXAMPLES distinct categories
        sample_cats = cats[: self.config.SKILL_GAP_EXAMPLES]
        for cat in sample_cats:
            sub = df[df["category"] == cat]
            if sub.empty:
                continue
            sample = sub.iloc[0]
            owned = set(sample["skills"])
            cat_top = set(top_per_cat.get(cat, []))
            missing = sorted(cat_top - owned)
            rows.append({
                "category": cat,
                "resume_owned_skills_n": len(owned),
                "category_top_n_skills": len(cat_top),
                "missing_top_skills": ", ".join(missing[: self.config.TOP_N_SKILLS]),
                "owned_top_skills": ", ".join(sorted(owned & cat_top)),
            })
        out = os.path.join(self.config.RESULTS_DIR, "skill_gaps.csv")
        pd.DataFrame(rows).to_csv(out, index=False)
        return rows
