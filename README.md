# Multi-Agent Resume Screening & Skill Mining System

> A transparent, modular pipeline that classifies resumes into 24 occupational categories and mines skill patterns across the candidate pool, with a browser-based analyst console for review.

**Course:** CSE 572 Data Mining, Spring 2026 (Prof. Wei) &nbsp;|&nbsp; **Group 11** &nbsp;|&nbsp; Arizona State University

---

## What this project does, in plain language

Imagine a recruiter receives 2,000 resumes for one job opening. Reading them all is impossible. The two common shortcuts are both bad:

1. **Keyword matching** is transparent but brittle. It will reject a great Python developer who wrote *ML* instead of *machine learning*.
2. **Black-box AI rankers** are accurate but opaque. The recruiter cannot explain or appeal a decision.

This project takes a third path: a small team of cooperating *agents*, each with one specific job, that together produce structured, auditable output. A recruiter can see exactly which skills were extracted, which agent contributed each score, and which categories are most often confused with each other.

It is built entirely with classical data mining techniques (TF-IDF, Logistic Regression, SVM, Random Forest, Apriori, K-means). No large language models. Every decision can be traced to a line of code or a number in a CSV file.

---

## Highlights

- **Four-agent pipeline** (preprocessing, skill extraction, classification, skill mining), each agent ~100 lines, easy to read.
- **Five classifiers compared** on the held-out test set: Random Forest wins with **macro-F1 = 0.690** and **top-3 accuracy = 0.925**, beating the keyword baseline (0.407) by 28 F1 points.
- **From-scratch Apriori implementation** (no `mlxtend`) producing 27 association rules at confidence ≥ 0.6, including `{social media} → {marketing}` (lift 2.96).
- **K-means clustering** with silhouette + purity sweep at k ∈ {10, 16, 24, 32}; clusters reach purity 0.40 against the human labels (chance ≈ 0.04).
- **Custom domain-specific metric**, *skill-overlap @ k*, that asks how well a candidate's extracted skills cover their target category's most-demanded skills.
- **ATLAS / 11 operator console**, a dark-themed browser-based dashboard for reviewing candidates, mining the skill space, and watching pipeline health, with a built-in operator's guide and full keyboard navigation.
- **Reproducible from one command:** `python pipeline.py`.

---

## Quick start (3 steps)

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Place the dataset
Download the [Resume Dataset by Snehaan Bhawal](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) from Kaggle and put it at:

```
data/raw/UpdatedResumeDataSet.csv
```

The file must have the columns: `ID, Resume_str, Resume_html, Category`.

### 3. Run the pipeline
```bash
python pipeline.py
```

Expected runtime: about 3 minutes on a modern laptop. You will see five stages reported in the console; results land in `results/`.

> **For the operator console**, after the pipeline has run once: `cd frontend && python -m http.server 5183` and open `http://localhost:5183/`. Press `?` for the built-in guide.

For a step-by-step walkthrough with screenshots and troubleshooting, see [**docs/HANDBOOK.md**](docs/HANDBOOK.md).

---

## Project structure

```
.
├── pipeline.py                  # Main driver - runs all six stages in order
├── config.py                    # All knobs in one place (paths, hyperparameters)
├── requirements.txt             # Python dependencies
│
├── agents/                      # The cooperating agents
│   ├── preprocessing_agent.py   # Clean text, redact PII, stratified split
│   ├── skill_section_agent.py   # Regex-based skill extraction + vocab fallback
│   └── screening_agent.py       # TF-IDF + 5 classifiers (LR, SVM, RF, +skill, baseline)
│
├── mining/                      # Data-mining algorithms over extracted skills
│   ├── apriori.py               # From-scratch Apriori (frequent itemsets + rules)
│   ├── clusterer.py             # K-means with silhouette and purity
│   └── skill_miner.py           # Top-N, co-occurrence, gap analysis, drives Apriori
│
├── evaluation/                  # Metrics, figures, reporting
│   ├── evaluator.py             # Aggregates everything, writes metrics.json
│   └── figures.py               # Publication-ready PNGs
│
├── tools/
│   └── build_annotations.py     # Bootstraps the 16-resume skill gold set
│
├── notebooks/                   # Interactive views of the saved outputs
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   ├── 02_screening_results.ipynb
│   └── 03_mining_results.ipynb
│
├── frontend/                    # ATLAS / 11 operator console (vanilla HTML/CSS/JS)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── data.js
│
├── report/                      # ACM SIGKDD-style written report
│   ├── main.tex                 # LaTeX source
│   ├── main.pdf                 # Compiled 7-page report
│   └── figures/                 # Embedded figures
│
└── docs/                        # Additional documentation
    ├── HANDBOOK.md              # Friendly walkthrough - start here if you want depth
    ├── ARCHITECTURE.md          # Technical deep dive
    └── FRONTEND.md              # ATLAS console guide
```

---

## How the pipeline works (one-page overview)

```
   data/raw/UpdatedResumeDataSet.csv  (2,484 resumes)
                  │
                  ▼
   ┌─────────────────────────────┐
   │ 1. Preprocessing Agent      │  HTML strip, PII redact, lowercase,
   │                             │  whitespace normalise, stratified
   │                             │  70/15/15 train/val/test split.
   └──────────────┬──────────────┘
                  ▼
   ┌─────────────────────────────┐
   │ 2. Skill-Section Agent      │  Regex header match + vocabulary
   │                             │  fallback. 779 hit headers, 1,669
   │                             │  fell back to vocab, 35 empty.
   └──────────────┬──────────────┘
                  ▼
   ┌─────────────────────────────┐
   │ 3. Screening Agent          │  TF-IDF (1-2 grams, 10k features)
   │                             │  feeds 5 classifiers + grid search.
   │                             │  Random Forest wins (0.690 macro-F1).
   └──────────────┬──────────────┘
                  ▼
   ┌─────────────────────────────┐
   │ 4. Skill Miner              │  Apriori (75 itemsets, 27 rules),
   │                             │  top-N per category, co-occurrence,
   │                             │  per-resume gap analysis.
   └──────────────┬──────────────┘
                  ▼
   ┌─────────────────────────────┐
   │ 5. Resume Clusterer         │  K-means at k in {10,16,24,32},
   │                             │  silhouette + purity sweep.
   └──────────────┬──────────────┘
                  ▼
   ┌─────────────────────────────┐
   │ 6. Evaluator                │  Aggregates everything into
   │                             │  results/metrics.json + figures.
   └─────────────────────────────┘
                  │
                  ▼
   ┌─────────────────────────────┐
   │ ATLAS / 11 Operator Console │  http://localhost:5183/
   │                             │  Three views: Dashboard, Mining,
   │                             │  Pipeline. Press "?" for help.
   └─────────────────────────────┘
```

For a friendly step-by-step walkthrough, see [docs/HANDBOOK.md](docs/HANDBOOK.md).
For technical depth, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Headline results

All numbers below come from the held-out test split (n = 373).

| Model | Macro-F1 | Accuracy | Top-3 Acc. |
|---|---:|---:|---:|
| **Random Forest** | **0.690** | **0.756** | **0.925** |
| Linear SVM | 0.651 | 0.702 | 0.920 |
| Logistic Regression | 0.620 | 0.665 | 0.895 |
| Skill-Augmented LR | 0.533 | 0.579 | 0.810 |
| Keyword baseline | 0.407 | 0.426 | – |

**Skill extraction** vs the 16-resume gold set: precision 0.346, recall 0.532, F1 0.419.
**Skill-overlap @ k=10** (macro): 0.264.
**Apriori:** 75 frequent itemsets, 27 rules at min-confidence 0.60.
**K-means:** best silhouette at k=16 (0.021), purity 0.40 (chance approx 0.04).

Top confusable category pairs (RF errors): `ARTS↔TEACHER` (9), `APPAREL↔SALES` (4), `ACCOUNTANT↔CONSULTANT` (3).

---

## Team and roles

| Member | Owner of |
|---|---|
| Cheng-hsiu Tsai | System architecture, pipeline driver, evaluator, ATLAS console, report |
| Tristan Huynh | Screening Agent (classifiers, grid search, calibration) |
| Edwin Huang | Preprocessing Agent, EDA notebook, keyword baseline |
| Faisal Barkat Khorasi | Skill-Section Agent, Skill Miner, Apriori, mining notebook |

---

## Documentation index

| Document | When to read it |
|---|---|
| [docs/HANDBOOK.md](docs/HANDBOOK.md) | First time setting up or running the project. Plain-language walkthrough. |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | You want to understand or extend the code. Technical deep dive. |
| [docs/FRONTEND.md](docs/FRONTEND.md) | You want to use the ATLAS / 11 operator console. |
| [report/main.pdf](report/main.pdf) | The full written report (ACM SIGKDD format, 7 pages). |
| [literature_review.md](literature_review.md) | The 9-paper literature review submitted earlier in the term. |

---

## Reproducibility

- All randomness is seeded (`config.RANDOM_SEED = 42`).
- Splits are persisted as CSVs to `data/processed/`.
- Every metric is serialised to `results/metrics.json`.
- Every figure in the report is regenerated from `results/`.
- The pipeline runs end-to-end from `python pipeline.py` with no manual steps.

---

## License and data attribution

The Kaggle Resume Dataset was released by Snehaan Bhawal under the Kaggle CC0 license.
This project is academic coursework; not licensed for commercial use.
