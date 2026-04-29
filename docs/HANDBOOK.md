# Operator's Handbook

A friendly, step-by-step guide for setting up the project, running it, and reading the results. Written so that a beginner can follow along, but with enough depth that a professor can verify everything end-to-end.

If you only have five minutes, read [Section 1](#1-what-this-project-is) and [Section 3](#3-running-the-pipeline). Everything else is reference.

---

## Table of contents

1. [What this project is](#1-what-this-project-is)
2. [Setup](#2-setup)
3. [Running the pipeline](#3-running-the-pipeline)
4. [Reading the outputs](#4-reading-the-outputs)
5. [Using the ATLAS / 11 operator console](#5-using-the-atlas--11-operator-console)
6. [Compiling the written report](#6-compiling-the-written-report)
7. [Troubleshooting](#7-troubleshooting)
8. [Glossary of terms](#8-glossary-of-terms)

---

## 1. What this project is

**The problem.** Hiring managers receive thousands of resumes for a single job. Reading them all is impossible. The two common shortcuts are both bad:

- *Keyword matching* throws out good candidates who use different words for the same skill.
- *Black-box AI rankers* are accurate but cannot explain their decisions.

**Our solution.** A team of four small computer programs (we call them *agents*) that each do one job, then pass their results to the next one. The chain ends with a dashboard a recruiter can actually use.

Think of it like a kitchen brigade: a prep cook chops vegetables, a line cook fries them, a saucier ties everything together, and a server plates the dish. None of them is a chef. Together they put out the meal.

| Agent | What it does in one sentence |
|---|---|
| Preprocessing Agent | Cleans the messy raw resumes (HTML, emails, weird whitespace). |
| Skill-Section Agent | Pulls out the list of skills mentioned in each resume. |
| Screening Agent | Predicts which of 24 job categories each resume best fits. |
| Skill Miner | Looks across all resumes and finds patterns in the skills. |

After all four run, an **Evaluator** combines their work into a single report.

A short companion **operator console** ("ATLAS / 11") lets a human review the results in a browser instead of staring at JSON files.

---

## 2. Setup

### 2.1 Requirements

- **Python** 3.10 or newer (3.11 or 3.12 recommended).
- **Disk space**: about 200 MB once the dataset is downloaded.
- **RAM**: 4 GB is comfortable.
- **Operating system**: tested on Windows 11; should work on macOS and Linux without changes.
- **Optional, only for the report**: a LaTeX distribution (MiKTeX on Windows, TeX Live elsewhere).
- **Optional, only for the console**: a recent web browser (Chrome, Edge, Firefox, Safari).

### 2.2 Get the code

If you have not already cloned the repo:

```bash
git clone https://github.com/<your-username>/multi-agent-resume-screening.git
cd multi-agent-resume-screening
```

### 2.3 Install the Python dependencies

We strongly recommend a virtual environment so this project's dependencies don't clash with anything else on your machine.

```bash
python -m venv .venv

# Windows (PowerShell or Git Bash)
.venv\Scripts\activate          # PowerShell
source .venv/Scripts/activate   # Git Bash

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The dependencies are: `pandas`, `scikit-learn`, `numpy`, `matplotlib`, `seaborn`, `jupyter`, and `regex`. Nothing exotic.

### 2.4 Download the dataset

We use the publicly available **Resume Dataset** by Snehaan Bhawal on Kaggle:

> https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset

Either download the CSV manually or use `kagglehub`:

```python
import kagglehub
path = kagglehub.dataset_download("snehaanbhawal/resume-dataset")
print(path)
```

Place the file at:

```
data/raw/UpdatedResumeDataSet.csv
```

The file should have the columns: `ID, Resume_str, Resume_html, Category`.

### 2.5 (Optional) Build the skill-extraction gold set

The Skill-Section Agent is graded against a small hand-validated annotation set. Build it with:

```bash
python tools/build_annotations.py
```

This writes `data/manual_annotations.csv` (16 resumes across 5 categories). If you skip this step, the pipeline still runs but the Evaluator will not report extraction precision/recall.

---

## 3. Running the pipeline

### 3.1 The single-command run

```bash
python pipeline.py
```

That's the whole thing. The pipeline prints six labelled stages as it runs. Each stage takes between a few seconds and a minute.

You should see something like:

```
============================================================
Multi-Agent Resume Screening & Skill Mining Pipeline
============================================================

[1/5] Preprocessing Agent ...
      Loaded 2483 resumes across 24 categories.

[2/5] Skill-Section Agent ...
      Avg skills extracted per resume: 6.9
      Source breakdown: {'vocab': 1669, 'section': 779, 'none': 35}

[3/5] Screening Agent (LR / SVM / RF + keyword baseline) ...

[4/6] Skill Miner (top-N + Apriori + co-occurrence + gaps) ...
      Frequent itemsets: 75 | rules: 27

[5/6] Resume Clusterer (K-means + silhouette) ...
      Best k=16 | silhouette=0.0209 | purity=0.4027

[6/6] Evaluator ...

============================================================
Evaluation Summary
============================================================
  logistic_regression     macro-F1=0.6202  acc=0.6649  top3=0.8954
  linear_svm              macro-F1=0.6511  acc=0.7024  top3=0.9196
  random_forest           macro-F1=0.6899  acc=0.7560  top3=0.9249
  keyword_baseline        macro-F1=0.4075  acc=0.4263  top3=n/a
  skill_augmented_lr      macro-F1=0.5334  acc=0.5791  top3=0.8097
  Winner:  random_forest
  ...
```

### 3.2 What the pipeline produces

When the run finishes, you will have:

```
data/processed/        Stratified train.csv, val.csv, test.csv
results/metrics.json   Every metric the pipeline computed
results/predictions.csv         Per-test-resume predicted category
results/per_category_random_forest.csv   Per-category P/R/F1
results/top_skills_per_category.csv      Top-10 skills per category
results/cooccurrence.csv                 Skill pair counts
results/frequent_itemsets.csv            Apriori frequent itemsets
results/association_rules.csv            Apriori rules with support/conf/lift
results/skill_gaps.csv                   Per-resume skill gap examples
results/cluster_sweep.csv                K-means sweep results
results/cluster_dominant_category.csv    Cluster -> category alignment
results/figures/*.png                    All publication-ready PNG figures
```

### 3.3 Running individual agents

Sometimes you want to re-run a single stage. The agents are independent classes:

```python
import config
from agents.preprocessing_agent import PreprocessingAgent

prep = PreprocessingAgent(config)
df = prep.run()
print(df.head())
```

Every agent follows the same pattern: a constructor that accepts the `config` module, and a `run()` method that returns or modifies a pandas DataFrame.

---

## 4. Reading the outputs

### 4.1 metrics.json — the master summary

This is the file to open first. It contains:

- The performance of every classifier (macro-F1, accuracy, top-3).
- The grid-search history for Logistic Regression and SVM.
- The skill extraction precision and recall.
- The skill-overlap @ k metric per category.
- The K-means sweep.
- The Apriori summary (number of frequent itemsets, number of rules).
- The 10 most-confusable category pairs.

### 4.2 The figures, briefly

| Figure | What it answers |
|---|---|
| `classifier_comparison.png` | Which model is best overall? |
| `per_category_f1.png` | Which categories are easy / hard? |
| `confusion_matrix_random_forest.png` | Where do the errors land? |
| `cooccurrence_heatmap.png` | Which skills tend to appear together? |
| `apriori_rules.png` | What are the strongest skill associations by lift? |
| `cluster_sweep.png` | How does cluster quality change with k? |
| `cluster_alignment.png` | At the best k, do clusters map to occupations? |
| `skill_overlap_at_k.png` | Which categories' skills are best covered by their candidates? |
| `top_skills_per_category.png` | What are the dominant skills per category? |

For the meaning of each metric, see [Section 8 — Glossary](#8-glossary-of-terms).

### 4.3 Notebooks for an interactive view

Three Jupyter notebooks load the saved outputs and display them inline:

- `notebooks/01_eda.ipynb` — class distribution, text-length histograms.
- `notebooks/02_screening_results.ipynb` — classifier comparison, confusion matrix, per-category F1.
- `notebooks/03_mining_results.ipynb` — top skills, co-occurrence heatmap, association rules, skill-overlap.

To open them: `jupyter notebook` from the project root.

---

## 5. Using the ATLAS / 11 operator console

After the pipeline has run at least once:

```bash
cd frontend
python -m http.server 5183
```

Open `http://localhost:5183/` in your browser. The console boots into a 3-column dashboard.

Three views are available, switchable at the top of the page:

- **§01 Dashboard** — review individual candidates against a target role.
- **§02 Mining** — population-level skill analysis (heatmap, cluster graph, association rules).
- **§03 Pipeline** — agent health and model leaderboard.

**Press `?` at any time** for the built-in operator's guide. It explains the colour legend (teal = match, amber = gap), every technical term, and the keyboard shortcuts.

For full details, see [docs/FRONTEND.md](FRONTEND.md).

---

## 6. Compiling the written report

The 7-page ACM SIGKDD-formatted report lives in `report/`. The PDF is already committed to the repo at `report/main.pdf`. To rebuild it from source:

```bash
cd report
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex   # second run resolves cross-references
```

You need a working LaTeX distribution (MiKTeX on Windows, TeX Live on macOS / Linux).

The figures embedded in the report live in `report/figures/` and are copies of the latest `results/figures/*.png`. To refresh them after a new pipeline run:

```bash
cp results/figures/*.png report/figures/
```

---

## 7. Troubleshooting

### "ModuleNotFoundError: No module named 'config'"

You are running an agent from inside its sub-directory. Run from the project root, or add the project root to `PYTHONPATH`:

```bash
# from project root
python pipeline.py
```

### "FileNotFoundError: data/raw/UpdatedResumeDataSet.csv"

The dataset is not committed to the repo. See [Section 2.4](#24-download-the-dataset).

### "Stratified split fails with ValueError"

This happens if a category has fewer than 3 examples. The Preprocessing Agent already drops such ultra-rare categories in `_save_splits()`. If you have modified the data, re-check that.

### LaTeX font expansion error

If `pdflatex` complains about `LinLibertineTI` font expansion, the workaround already at the top of `main.tex` should handle it:

```latex
\PassOptionsToPackage{disable}{microtype}
```

If you still see an error, run `initexmf --mkmaps` once on Windows MiKTeX.

### The dashboard renders blank panels

The console's entrance animations have a 1-second sequence. Wait for it to finish, or hard-reload (Ctrl-Shift-R). If the issue persists, open DevTools (F12) and check for JavaScript errors.

### `python -m http.server 5183` says "Address already in use"

Pick a different port: `python -m http.server 5184`, or kill the existing process.

---

## 8. Glossary of terms

| Term | What it means in plain words |
|---|---|
| **TF-IDF** | A way to turn a piece of text into numbers. Words that appear often in *this* document but rarely across all documents get high weights. Used as the input to every classifier. |
| **Macro-F1** | The model's F1 score averaged over all 24 categories with equal weight, regardless of how many test examples each category has. Our primary metric. |
| **Top-3 accuracy** | The fraction of test resumes whose true category appears anywhere in the model's top three guesses. A more forgiving metric than strict accuracy. |
| **Stratified split** | A train/validation/test split that preserves the proportion of each category in each split. Prevents a rare category from missing entirely from the test set. |
| **Apriori** | A classic data-mining algorithm that finds combinations of items that appear together often, and then derives "if X then Y" rules from them. |
| **Support** | The fraction of resumes that contain a particular itemset. |
| **Confidence** | For a rule X → Y, the fraction of resumes containing X that *also* contain Y. |
| **Lift** | How much more likely Y is to appear when X is present, compared to Y appearing on its own. Lift > 1 means X really does suggest Y. |
| **K-means** | A clustering algorithm that groups resumes into k buckets based on similarity, without using any labels. |
| **Silhouette** | A score between -1 and 1 that says how well-separated the clusters are. Higher is better. |
| **Purity** | A score between 0 and 1 that says how often a cluster's members share the same ground-truth label. Higher is better. |
| **Skill-overlap @ k** | Our custom metric. For each candidate, what fraction of the *target category's top-k most-demanded skills* does the candidate's resume actually mention? |
| **Confusable pair** | A pair of categories the classifier most often swaps. Often diagnostic of genuine vocabulary overlap rather than a model bug. |
| **Bias flag** | A heuristic signal that something in the resume's score correlates with a protected or non-job-related feature. The current implementation is a placeholder; production deployment would need a richer fairness battery. |

---

## Need more depth?

- **Code-level details:** [docs/ARCHITECTURE.md](ARCHITECTURE.md)
- **Console internals:** [docs/FRONTEND.md](FRONTEND.md)
- **Full written report:** [report/main.pdf](../report/main.pdf)
- **Literature survey:** [literature_review.md](../literature_review.md)
