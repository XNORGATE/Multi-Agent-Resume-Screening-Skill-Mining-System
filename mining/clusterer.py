"""
clusterer.py - Unsupervised resume grouping.

Runs K-means on the TF-IDF representation of cleaned resume text,
then evaluates two complementary signals:

  * silhouette score (intrinsic cluster cohesion / separation)
  * cluster purity against the ground-truth job categories
    (extrinsic alignment with the labels learned by the screening agent)

The point of this analysis is to ask whether resume language alone
groups candidates into coherent occupational clusters without any
supervision, and how those clusters relate to the 24 hand-labelled
categories.
"""

import os
import json
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


class ResumeClusterer:
    def __init__(self, config, k_values=None, sample_size=1500):
        self.config = config
        self.k_values = k_values or [10, 16, 24, 32]
        self.sample_size = sample_size

    def run(self, df: pd.DataFrame) -> dict:
        # Subsample for silhouette tractability (silhouette is O(n^2))
        sub = df.sample(
            n=min(self.sample_size, len(df)),
            random_state=self.config.RANDOM_SEED,
        ).reset_index(drop=True)

        vec = TfidfVectorizer(
            max_features=4000,
            ngram_range=(1, 1),
            min_df=2,
            stop_words="english",
            sublinear_tf=True,
        )
        X = vec.fit_transform(sub["clean_text"])
        labels = sub["category"].astype("category")

        sweep = []
        best = None
        for k in self.k_values:
            km = KMeans(
                n_clusters=k,
                random_state=self.config.RANDOM_SEED,
                n_init=8,
            )
            assignment = km.fit_predict(X)
            sil = silhouette_score(X, assignment, sample_size=600,
                                   random_state=self.config.RANDOM_SEED)
            purity = self._cluster_purity(assignment, labels.cat.codes.values)
            sweep.append({"k": k, "silhouette": float(sil), "purity": float(purity)})
            if best is None or sil > best["silhouette"]:
                best = {"k": k, "silhouette": float(sil), "purity": float(purity),
                        "model": km, "assignment": assignment}

        # Inspect what the best clustering captured: top dominant category per cluster
        top_per_cluster = self._dominant_categories(best["assignment"], labels)

        out_dir = self.config.RESULTS_DIR
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame(sweep).to_csv(os.path.join(out_dir, "cluster_sweep.csv"), index=False)
        pd.DataFrame(top_per_cluster).to_csv(
            os.path.join(out_dir, "cluster_dominant_category.csv"), index=False
        )

        return {
            "sweep": sweep,
            "best_k": best["k"],
            "silhouette": best["silhouette"],
            "purity": best["purity"],
            "n_used": int(X.shape[0]),
            "top_per_cluster": top_per_cluster,
        }

    @staticmethod
    def _cluster_purity(assignment, labels) -> float:
        # standard purity = sum_k max_j |C_k cap L_j| / N
        n = len(assignment)
        clusters = {}
        for c, l in zip(assignment, labels):
            clusters.setdefault(c, Counter())[l] += 1
        total_max = sum(max(cnt.values()) for cnt in clusters.values())
        return total_max / n if n else 0.0

    @staticmethod
    def _dominant_categories(assignment, labels):
        cats = labels.values
        rows = []
        for c in sorted(set(assignment)):
            mask = assignment == c
            bag = Counter(cats[mask])
            top, top_n = bag.most_common(1)[0]
            rows.append({
                "cluster": int(c),
                "size": int(mask.sum()),
                "dominant_category": str(top),
                "dominant_share": round(top_n / mask.sum(), 3),
            })
        return rows
