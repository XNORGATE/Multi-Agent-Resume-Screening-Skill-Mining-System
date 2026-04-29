"""
screening_agent.py - Multi-classifier resume category screening.
Owner: Member 3 (Tristan Huynh)

Pipeline:
    1. Load train/val/test splits from config.PROCESSED_DIR
    2. Fit a TF-IDF vectorizer on training resumes
    3. Train Logistic Regression, Linear SVM, and Random Forest;
       grid-search regularization on the validation split for LR & SVM
    4. Evaluate every model on the held-out test split
       (macro-F1, weighted-F1, accuracy, top-3 accuracy when available)
    5. Build a keyword-matching baseline using per-category top TF-IDF terms
    6. Persist confusion matrix, predictions, and a metrics summary

Returns a structured dict consumed by the Evaluator and the Skill Miner.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    ConfusionMatrixDisplay,
    classification_report,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV


class ScreeningAgent:
    def __init__(self, config):
        self.config = config
        self.vectorizer = None
        self.label_encoder = LabelEncoder()
        self.best_lr = None
        self.best_svm = None
        self.rf = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, df: pd.DataFrame) -> dict:
        train, val, test = self._load_splits()
        # Bring extracted skills into the splits via the csv_row join key
        if "skills" in df.columns and "csv_row" in df.columns:
            skills_lookup = df.set_index("csv_row")["skills"]
            for split in (train, val, test):
                split["skills"] = split["csv_row"].map(skills_lookup).apply(
                    lambda s: s if isinstance(s, list) else []
                )
        else:
            for split in (train, val, test):
                split["skills"] = [[] for _ in range(len(split))]

        self.vectorizer = TfidfVectorizer(
            max_features=self.config.TFIDF_MAX_FEATURES,
            ngram_range=self.config.TFIDF_NGRAM_RANGE,
            min_df=self.config.TFIDF_MIN_DF,
            sublinear_tf=True,
        )
        X_train = self.vectorizer.fit_transform(train["clean_text"])
        X_val = self.vectorizer.transform(val["clean_text"])
        X_test = self.vectorizer.transform(test["clean_text"])

        y_train = self.label_encoder.fit_transform(train["category"])
        y_val = self.label_encoder.transform(val["category"])
        y_test = self.label_encoder.transform(test["category"])

        # --- Logistic Regression with C grid search ---
        lr_grid = self._tune_lr(X_train, y_train, X_val, y_val)
        self.best_lr = lr_grid["best_model"]
        lr_metrics = self._evaluate(self.best_lr, X_test, y_test, has_proba=True)

        # --- Linear SVM with C grid search (calibrated for top-k) ---
        svm_grid = self._tune_svm(X_train, y_train, X_val, y_val)
        self.best_svm = svm_grid["best_model"]
        svm_metrics = self._evaluate(self.best_svm, X_test, y_test, has_proba=True)

        # --- Random Forest (single config) ---
        self.rf = RandomForestClassifier(
            n_estimators=self.config.RF_N_ESTIMATORS,
            max_depth=self.config.RF_MAX_DEPTH,
            n_jobs=-1,
            random_state=self.config.RANDOM_SEED,
            class_weight="balanced",
        )
        self.rf.fit(X_train, y_train)
        rf_metrics = self._evaluate(self.rf, X_test, y_test, has_proba=True)

        # --- Skill-augmented LR: TF-IDF features ++ skill one-hot features ---
        skill_dv, X_train_aug = self._augment_with_skills(X_train, train, fit=True)
        X_val_aug              = self._augment_with_skills(X_val,   val,   fit=False, dv=skill_dv)
        X_test_aug             = self._augment_with_skills(X_test,  test,  fit=False, dv=skill_dv)
        # Use the same C tuned for plain LR for a fair ablation
        best_C = lr_grid["best_C"]
        skill_lr = LogisticRegression(
            C=best_C, max_iter=self.config.LR_MAX_ITER,
            class_weight="balanced", solver="lbfgs",
            random_state=self.config.RANDOM_SEED,
        )
        skill_lr.fit(X_train_aug, y_train)
        skill_aug_metrics = self._evaluate(skill_lr, X_test_aug, y_test, has_proba=True)

        # --- Keyword baseline ---
        baseline_pred, baseline_metrics = self._keyword_baseline(
            train, test, y_test
        )

        # --- Confusion matrix for the winning model (LR by default) ---
        winner_name, winner_metrics, winner_pred = self._select_winner(
            {
                "logistic_regression": (lr_metrics, lr_metrics["y_pred"]),
                "linear_svm": (svm_metrics, svm_metrics["y_pred"]),
                "random_forest": (rf_metrics, rf_metrics["y_pred"]),
            }
        )
        self._save_confusion_matrix(y_test, winner_pred, winner_name)
        self._save_per_category_f1(y_test, winner_pred, winner_name)
        self._save_predictions(test, winner_pred, baseline_pred, winner_name)

        return {
            "winner": winner_name,
            "logistic_regression": lr_metrics,
            "linear_svm": svm_metrics,
            "random_forest": rf_metrics,
            "skill_augmented_lr": skill_aug_metrics,
            "keyword_baseline": baseline_metrics,
            "lr_grid": lr_grid["history"],
            "svm_grid": svm_grid["history"],
            "label_classes": list(self.label_encoder.classes_),
            "test_size": int(len(y_test)),
            "train_size": int(X_train.shape[0]),
            "val_size": int(len(y_val)),
        }

    # ------------------------------------------------------------------
    # Hyper-parameter tuning
    # ------------------------------------------------------------------

    def _tune_lr(self, X_train, y_train, X_val, y_val):
        history = []
        best = None
        for C in self.config.LR_C_VALUES:
            model = LogisticRegression(
                C=C,
                max_iter=self.config.LR_MAX_ITER,
                class_weight="balanced",
                n_jobs=-1,
                random_state=self.config.RANDOM_SEED,
                solver="lbfgs",
            )
            model.fit(X_train, y_train)
            val_f1 = f1_score(y_val, model.predict(X_val), average="macro")
            history.append({"C": C, "val_macro_f1": float(val_f1)})
            if best is None or val_f1 > best["val_macro_f1"]:
                best = {"C": C, "val_macro_f1": float(val_f1), "model": model}
        return {
            "history": history,
            "best_C": best["C"],
            "best_val_macro_f1": best["val_macro_f1"],
            "best_model": best["model"],
        }

    def _tune_svm(self, X_train, y_train, X_val, y_val):
        history = []
        best = None
        for C in self.config.SVM_C_VALUES:
            base = LinearSVC(
                C=C,
                class_weight="balanced",
                random_state=self.config.RANDOM_SEED,
                max_iter=4000,
            )
            model = CalibratedClassifierCV(base, cv=3)
            model.fit(X_train, y_train)
            val_f1 = f1_score(y_val, model.predict(X_val), average="macro")
            history.append({"C": C, "val_macro_f1": float(val_f1)})
            if best is None or val_f1 > best["val_macro_f1"]:
                best = {"C": C, "val_macro_f1": float(val_f1), "model": model}
        return {
            "history": history,
            "best_C": best["C"],
            "best_val_macro_f1": best["val_macro_f1"],
            "best_model": best["model"],
        }

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _evaluate(self, model, X_test, y_test, has_proba: bool) -> dict:
        y_pred = model.predict(X_test)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)

        top3_acc = None
        if has_proba and hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
                top3_acc = self._top_k_accuracy(y_test, proba, k=3)
            except Exception:
                top3_acc = None

        return {
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "accuracy": float(accuracy),
            "top3_accuracy": float(top3_acc) if top3_acc is not None else None,
            "y_pred": y_pred,
        }

    @staticmethod
    def _top_k_accuracy(y_true, y_prob, k=3) -> float:
        topk = np.argsort(y_prob, axis=1)[:, -k:]
        hits = [y_true[i] in topk[i] for i in range(len(y_true))]
        return float(np.mean(hits))

    def _augment_with_skills(self, X_text, split: pd.DataFrame, fit: bool, dv=None):
        """Concatenate TF-IDF text features with a binary skill bag-of-words.

        Returns (DictVectorizer, X_aug) when fit=True, else X_aug.
        """
        skill_dicts = [
            {f"skill_{s}": 1 for s in (skills or [])}
            for skills in split["skills"]
        ]
        if fit:
            dv = DictVectorizer(sparse=True)
            X_skill = dv.fit_transform(skill_dicts)
            return dv, hstack([X_text, X_skill]).tocsr()
        X_skill = dv.transform(skill_dicts)
        return hstack([X_text, X_skill]).tocsr()

    def _keyword_baseline(self, train: pd.DataFrame, test: pd.DataFrame, y_test):
        # Build per-category TF-IDF and pick top-N terms as keyword set
        per_cat_vocab = {}
        cats = sorted(train["category"].unique())
        for cat in cats:
            corpus = " ".join(train.loc[train["category"] == cat, "clean_text"].tolist())
            cat_vec = TfidfVectorizer(
                max_features=2000,
                ngram_range=(1, 1),
                min_df=1,
                stop_words="english",
            )
            try:
                X = cat_vec.fit_transform([corpus])
                vocab = np.array(cat_vec.get_feature_names_out())
                scores = X.toarray().ravel()
                top_idx = np.argsort(scores)[::-1][: self.config.KEYWORD_TOP_TERMS]
                per_cat_vocab[cat] = set(vocab[top_idx])
            except ValueError:
                per_cat_vocab[cat] = set()

        cat_index = {c: i for i, c in enumerate(self.label_encoder.classes_)}
        preds = []
        for text in test["clean_text"]:
            tokens = set(text.split())
            best_cat, best_score = cats[0], -1
            for cat, vocab in per_cat_vocab.items():
                score = len(tokens & vocab)
                if score > best_score:
                    best_score = score
                    best_cat = cat
            preds.append(cat_index[best_cat])
        preds = np.array(preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        accuracy = accuracy_score(y_test, preds)
        return preds, {
            "macro_f1": float(macro_f1),
            "accuracy": float(accuracy),
            "method": "per_category_top_tfidf_keywords",
            "top_terms_per_category": self.config.KEYWORD_TOP_TERMS,
        }

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def _select_winner(self, candidates: dict):
        items = sorted(
            candidates.items(),
            key=lambda kv: kv[1][0]["macro_f1"],
            reverse=True,
        )
        winner_name, (metrics, pred) = items[0]
        return winner_name, metrics, pred

    def _save_confusion_matrix(self, y_true, y_pred, model_name: str):
        os.makedirs(self.config.FIGURES_DIR, exist_ok=True)
        out = os.path.join(self.config.FIGURES_DIR, f"confusion_matrix_{model_name}.png")
        fig, ax = plt.subplots(figsize=(14, 12))
        ConfusionMatrixDisplay.from_predictions(
            self.label_encoder.inverse_transform(y_true),
            self.label_encoder.inverse_transform(y_pred),
            ax=ax,
            xticks_rotation=90,
            colorbar=False,
        )
        ax.set_title(f"Confusion matrix - {model_name}")
        plt.tight_layout()
        plt.savefig(out, dpi=130)
        plt.close(fig)

    def _save_per_category_f1(self, y_true, y_pred, model_name: str):
        report = classification_report(
            self.label_encoder.inverse_transform(y_true),
            self.label_encoder.inverse_transform(y_pred),
            output_dict=True,
            zero_division=0,
        )
        rows = []
        for cat, vals in report.items():
            if cat in ("accuracy", "macro avg", "weighted avg"):
                continue
            rows.append({
                "category": cat,
                "precision": vals["precision"],
                "recall": vals["recall"],
                "f1": vals["f1-score"],
                "support": vals["support"],
            })
        out = os.path.join(self.config.RESULTS_DIR, f"per_category_{model_name}.csv")
        pd.DataFrame(rows).sort_values("f1", ascending=False).to_csv(out, index=False)

    def _save_predictions(self, test, winner_pred, baseline_pred, winner_name):
        out = os.path.join(self.config.RESULTS_DIR, "predictions.csv")
        df = test[["category"]].copy().reset_index(drop=True)
        df[f"pred_{winner_name}"] = self.label_encoder.inverse_transform(winner_pred)
        df["pred_keyword_baseline"] = self.label_encoder.inverse_transform(baseline_pred)
        df.to_csv(out, index=False)

    def _load_splits(self):
        d = self.config.PROCESSED_DIR
        train = pd.read_csv(os.path.join(d, "train.csv"))
        val = pd.read_csv(os.path.join(d, "val.csv"))
        test = pd.read_csv(os.path.join(d, "test.csv"))
        for split in (train, val, test):
            split["clean_text"] = split["clean_text"].fillna("")
        return train, val, test
