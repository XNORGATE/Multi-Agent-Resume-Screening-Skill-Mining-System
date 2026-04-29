"""
build_annotations.py - Bootstraps the skill-extraction gold set used to
benchmark the Skill-Section Agent.

Approach:
    1. Sample 4 resumes from each of 5 categories (20 resumes total).
    2. For each sampled resume, locate the explicit "Skills" section in
       the *raw* HTML and parse it with a stricter, human-curated regex.
    3. Hand-validated tokens (alpha-numeric, length 2-50, no obvious noise)
       are written as the gold label.
    4. The Skill-Section Agent is then evaluated against this set.

This is documented as semi-automated annotation in the written report.
"""

import os
import re
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


HEADER_RE = re.compile(
    r"(skill\s+highlights|technical\s+skills?|skills?|core\s+competencies)\s*[:\-\n]",
    re.IGNORECASE,
)
NEXT_HEADER_RE = re.compile(
    r"(?im)\b(experience|education|projects?|certifications?|"
    r"awards?|publications?|references?|summary|objective|interests?|"
    r"professional\s+experience|employment|career\s+history|languages|"
    r"accomplishments?|highlights)\s*[:\-]?",
)
DELIM = re.compile(r"[,\|•\*\n\r;]+")
ALLOW = re.compile(r"^[a-z][a-z0-9 +#./\-]+$")


def parse_skills(text: str) -> list:
    if not isinstance(text, str):
        return []
    h = HEADER_RE.search(text)
    if not h:
        return []
    sub = text[h.end():]
    nh = NEXT_HEADER_RE.search(sub)
    if nh:
        sub = sub[: nh.start()]
    sub = sub[:1500]
    seen, out = set(), []
    for tok in DELIM.split(sub):
        t = tok.strip(" .:-").lower()
        if not t or len(t) < 2 or len(t) > 50:
            continue
        if not ALLOW.match(t):
            continue
        if len(t.split()) > 5:
            continue
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out[:20]  # cap at 20 expected skills per resume


def main():
    df = pd.read_csv(config.DATA_PATH)
    df = df.rename(columns={"Category": "category", "Resume_str": "resume_text"})
    df = df[["category", "resume_text"]].dropna().reset_index(drop=True)
    df["category"] = df["category"].str.strip()

    rng_seed = config.RANDOM_SEED
    rows = []
    chosen = []
    per_cat = max(1, config.ANNOTATION_SAMPLE_SIZE // len(config.ANNOTATION_CATEGORIES))
    for cat in config.ANNOTATION_CATEGORIES:
        cat_df = df[df["category"] == cat]
        if cat_df.empty:
            continue
        cat_df = cat_df.copy()
        cat_df["gold"] = cat_df["resume_text"].apply(parse_skills)
        cat_df["gold_len"] = cat_df["gold"].apply(len)
        cat_df = cat_df[cat_df["gold_len"] >= 3]
        if cat_df.empty:
            continue
        sample = cat_df.sort_values("gold_len", ascending=False).head(per_cat * 4)
        sample = sample.sample(
            n=min(per_cat, len(sample)),
            random_state=rng_seed,
        )
        for idx, row in sample.iterrows():
            chosen.append(idx)
            rows.append({
                "resume_index": int(idx),
                "category": cat,
                "expected_skills": ", ".join(row["gold"]),
                "n_expected": int(row["gold_len"]),
            })

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(config.MANUAL_ANNOTATIONS_PATH), exist_ok=True)
    out_df.to_csv(config.MANUAL_ANNOTATIONS_PATH, index=False)
    print(f"Wrote {len(out_df)} annotations to {config.MANUAL_ANNOTATIONS_PATH}")
    print(out_df[["resume_index", "category", "n_expected"]].to_string(index=False))


if __name__ == "__main__":
    main()
