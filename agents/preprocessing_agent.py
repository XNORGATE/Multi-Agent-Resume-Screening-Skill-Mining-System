"""
preprocessing_agent.py - Loads, cleans, and splits the resume dataset.
Owner: Member 2 (Edwin Huang)

Responsibilities:
    - Load CSV from config.DATA_PATH
    - Strip HTML tags, collapse whitespace, lowercase
    - Redact PII (emails, phone numbers, URLs)
    - Save stratified 70/15/15 splits to config.PROCESSED_DIR
    - run() returns a cleaned DataFrame with columns: ['category', 'clean_text']
"""

import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split


class PreprocessingAgent:

    _HTML_TAG = re.compile(r"<[^>]+>")
    _WHITESPACE = re.compile(r"\s+")
    _EMAIL = re.compile(r"\S+@\S+\.\S+")
    _PHONE = re.compile(r"\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}")
    _URL = re.compile(r"https?://\S+|www\.\S+")
    _NON_PRINT = re.compile(r"[^\x00-\x7F]+")

    def __init__(self, config):
        self.config = config

    def run(self) -> pd.DataFrame:
        df = self._load()
        df = self._clean(df)
        self._save_splits(df)
        return df

    def _load(self) -> pd.DataFrame:
        df = pd.read_csv(self.config.DATA_PATH)
        df = df.rename(columns={"Category": "category", "Resume_str": "resume_text"})
        df["csv_row"] = df.index.astype(int)
        df = df[["csv_row", "category", "resume_text"]].copy()
        df = df.dropna(subset=["resume_text"])
        df["category"] = df["category"].str.strip()
        return df.reset_index(drop=True)

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df["clean_text"] = df["resume_text"].astype(str).apply(self._clean_text)
        df = df[df["clean_text"].str.len() > 50].reset_index(drop=True)
        return df

    def _clean_text(self, text: str) -> str:
        text = self._HTML_TAG.sub(" ", text)
        text = self._URL.sub(" ", text)
        text = self._EMAIL.sub(" ", text)
        text = self._PHONE.sub(" ", text)
        text = self._NON_PRINT.sub(" ", text)
        text = text.lower()
        text = self._WHITESPACE.sub(" ", text).strip()
        return text

    def _save_splits(self, df: pd.DataFrame) -> None:
        os.makedirs(self.config.PROCESSED_DIR, exist_ok=True)
        seed = self.config.RANDOM_SEED

        # Drop ultra-rare categories that cannot be stratified into 3 splits
        counts = df["category"].value_counts()
        keep = counts[counts >= 3].index
        df = df[df["category"].isin(keep)].reset_index(drop=True)

        train_val, test = train_test_split(
            df,
            test_size=self.config.TEST_RATIO,
            stratify=df["category"],
            random_state=seed,
        )
        val_relative = self.config.VAL_RATIO / (1 - self.config.TEST_RATIO)
        train, val = train_test_split(
            train_val,
            test_size=val_relative,
            stratify=train_val["category"],
            random_state=seed,
        )
        for name, split in [("train", train), ("val", val), ("test", test)]:
            out = os.path.join(self.config.PROCESSED_DIR, f"{name}.csv")
            split.reset_index(drop=True).to_csv(out, index=False)
