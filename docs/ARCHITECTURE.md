# Architecture Reference

A technical deep-dive into the system. Aimed at a reader who already understands the high-level project (see [README.md](../README.md)) and wants to understand or extend the code.

---

## 1. Design philosophy

Three principles guided the design:

1. **Decompose, don't monolith.** Each agent has one responsibility. Agents communicate exclusively through a shared `pandas.DataFrame` schema. There is no implicit global state.
2. **Audit over magic.** Every decision is traceable to a line of code or a number in a CSV. Classical algorithms (TF-IDF, LR/SVM/RF, Apriori, K-means) are preferred over neural rankers because the recruiter must be able to read the regex, the feature weights, and the rules.
3. **Reproducible from one command.** Every random operation is seeded. Every output is regenerated from `python pipeline.py`. No notebook needs to be re-run by hand.

---

## 2. Data flow and contracts

### 2.1 Sequential pipeline

```
PreprocessingAgent.run()  ─►  df + split CSVs on disk
SkillSectionAgent.run(df) ─►  df with 'skills' column added
ScreeningAgent.run(df)    ─►  trained models + screen_results dict
SkillMiner.run(df)        ─►  CSVs in results/ + miner_results dict
ResumeClusterer.run(df)   ─►  cluster CSVs + cluster_results dict
Evaluator.report(...)     ─►  results/metrics.json
generate_all_figures(...) ─►  results/figures/*.png
```

### 2.2 The DataFrame contract

After the Preprocessing Agent, every downstream agent reads a DataFrame with at least these columns:

| Column | Type | Producer | Notes |
|---|---|---|---|
| `csv_row` | `int` | Preprocessing | Stable original CSV row index. The join key for joining annotations after the train/val/test split. |
| `category` | `str` | Preprocessing | The ground-truth occupational label, uppercase hyphenated (e.g. `INFORMATION-TECHNOLOGY`). |
| `resume_text` | `str` | Preprocessing | Raw text. |
| `clean_text` | `str` | Preprocessing | After HTML strip, PII redact, lowercase, whitespace normalisation. |
| `skills` | `list[str]` | Skill-Section | Lowercase, deduplicated tokens. May be empty when no section header and no vocabulary hit. |
| `skill_count` | `int` | Skill-Section | `len(skills)`. |
| `skill_source` | `str` | Skill-Section | One of `section`, `vocab`, `none`. |

The split CSVs (`data/processed/train.csv`, `val.csv`, `test.csv`) are written *before* skills are extracted. The Screening Agent re-injects `skills` from the in-memory DataFrame using `csv_row` as the join key.

### 2.3 Why `csv_row` matters

Annotation files (the gold set, the manual labels) are pinned to original CSV row indices. The Preprocessing Agent drops a few rows during cleanup and re-indexes the DataFrame. Without a stable identifier, downstream join lookups against the raw row index would silently mis-align. `csv_row` survives every transformation.

---

## 3. Component reference

### 3.1 `agents/preprocessing_agent.py`

**Responsibility:** clean raw resume text and produce stratified splits.

**Inputs:** `data/raw/UpdatedResumeDataSet.csv`.

**Outputs:**
- An in-memory DataFrame with `csv_row, category, resume_text, clean_text`.
- `data/processed/train.csv`, `val.csv`, `test.csv`.

**Cleaning order** (matters):
1. HTML tag removal: `<[^>]+>` → space.
2. URL redaction: `https?://\S+|www\.\S+` → space.
3. Email redaction: `\S+@\S+\.\S+` → space.
4. US phone redaction: `\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}` → space.
5. Non-ASCII collapse to space.
6. Lowercase.
7. Whitespace normalisation.

**Split logic:**
- 70 / 15 / 15 train/val/test, stratified by `category`, seeded with `RANDOM_SEED = 42`.
- Categories with fewer than 3 surviving rows are dropped (cannot stratify into 3 splits).
- Achieved sizes on the current corpus: `1737 / 373 / 373`.

### 3.2 `agents/skill_section_agent.py`

**Responsibility:** extract skill phrases from each resume.

**Strategy (in order):**
1. Locate a skills section header via regex: `(technical\s+skills?|skill\s+set|skills?\s*[:\-]|core\s+competencies|areas?\s+of\s+expertise|expertise|proficiencies|key\s+skills?)`.
2. Capture text from the header until the next section header (Experience, Education, Projects, Certifications, etc.) or 1500 characters, whichever comes first.
3. Tokenise on commas, pipes, bullets, asterisks, newlines, and semicolons.
4. Filter: 2-60 chars, ≤ 6 words, must start with a letter, must match `[a-z][a-z0-9 +#.\-/]+`.
5. Deduplicate while preserving order.
6. **Vocabulary fallback:** if no section was found, scan for tokens from a curated 60-skill vocabulary (`python`, `sql`, `aws`, `accounting`, `tax`, `nursing`, `figma`, etc.).

**Outputs the columns** `skills`, `skill_count`, `skill_source`.

**Empirical breakdown on the full corpus:** 779 resumes hit a section header, 1,669 fell back to vocabulary, 35 produced an empty list.

### 3.3 `agents/screening_agent.py`

**Responsibility:** train and evaluate the resume classifier.

**Feature representation:**
- `TfidfVectorizer(max_features=10_000, ngram_range=(1,2), min_df=2, sublinear_tf=True)`.
- Fitted on training resumes only; transformed on val and test.

**Five classifiers:**

| Name | Configuration | Notes |
|---|---|---|
| `logistic_regression` | LR with `class_weight='balanced'`, `max_iter=2000`, grid search over `C ∈ {0.1, 1.0, 10.0}` on val macro-F1 | Probability outputs available natively. |
| `linear_svm` | `LinearSVC` wrapped in `CalibratedClassifierCV(cv=3)`, same C grid | Wrapping is required so we can compute top-3 accuracy. |
| `random_forest` | 200 trees, balanced class weight, unbounded depth, `n_jobs=-1` | Best performer on the test split. |
| `skill_augmented_lr` | TF-IDF concatenated with binary skill features via `DictVectorizer`. Trained at the LR-optimal C. | Reported as a deliberate negative-result ablation. Underperforms plain LR. |
| `keyword_baseline` | Per category, top-30 TF-IDF terms become a "keyword set"; predict the category whose set has the largest token-set intersection with the test resume. | Lower-bound baseline. |

**Saved artefacts:**
- `results/predictions.csv` (per-test-resume RF prediction + baseline prediction).
- `results/per_category_random_forest.csv` (precision / recall / F1 / support per category).
- `results/figures/confusion_matrix_random_forest.png`.

**Top-k accuracy:** computed via `argsort` over per-class probabilities, with `k=3` by default.

### 3.4 `mining/apriori.py`

A from-scratch level-wise implementation of Apriori (Agrawal & Srikant, 1994).

**Function: `apriori(transactions, min_support, max_k)`**

1. `L_1` = all singletons that meet `min_support × |T|` count.
2. For `k = 2 … max_k`, while `L_{k-1}` is non-empty:
    - Generate candidate itemsets `C_k` by self-joining `L_{k-1}`.
    - Prune candidates whose `(k-1)`-subsets are not all in `L_{k-1}` (anti-monotone closure).
    - Count support across `T`.
    - Keep candidates meeting the threshold as `L_k`.

**Function: `association_rules(itemsets, min_confidence)`**

For every itemset of size ≥ 2, generate every non-empty proper-subset partition `(antecedent, consequent)`. Compute:

- `support = sup(itemset)`
- `confidence = sup(itemset) / sup(antecedent)`
- `lift = confidence / sup(consequent)`

Retain rules with `confidence ≥ min_confidence`. Sort by `(lift desc, confidence desc)`.

**Defaults from `config.py`:** `APRIORI_MIN_SUPPORT = 0.05`, `APRIORI_MIN_CONFIDENCE = 0.60`, `APRIORI_MAX_K = 4`.

**Empirical output on the full corpus:** 18 frequent singletons, 42 pairs, 15 triples (75 total), yielding 27 rules at confidence ≥ 0.60.

### 3.5 `mining/clusterer.py`

K-means clustering on the TF-IDF representation, with both intrinsic (silhouette) and extrinsic (purity) evaluation.

**Inputs:**
- `df['clean_text']` from the cleaned corpus.
- A subsample (`CLUSTER_SAMPLE_SIZE = 1500`) is used because silhouette scoring is `O(n²)`.

**Sweep:** for `k ∈ {10, 16, 24, 32}`:
1. Fit `TfidfVectorizer(max_features=4000, ngram_range=(1,1), stop_words='english', sublinear_tf=True)`.
2. Run `KMeans(n_clusters=k, n_init=8, random_state=42)`.
3. Silhouette via `sklearn.metrics.silhouette_score` on a 600-row sub-sample (further `O(n²)` cap).
4. Purity = `Σ_k max_j |C_k ∩ L_j| / N`.

**Outputs:** `cluster_sweep.csv`, `cluster_dominant_category.csv`.

### 3.6 `mining/skill_miner.py`

Owns three analyses plus the Apriori driver:

- **Top-N skills per category:** `Counter` over each category's combined skill bags, take the top `TOP_N_SKILLS = 10`.
- **Pairwise co-occurrence:** `itertools.combinations` over the unique-skill set per resume, filter by `MIN_COOCCURRENCE = 3`, take the top `TOP_N_COOCCURRENCE = 25`.
- **Skill gaps:** for each of `SKILL_GAP_EXAMPLES = 5` example categories, surface the category's top skills that are missing from a sample resume.
- **Apriori:** drives the algorithm in `mining/apriori.py` over `df['skills']` and writes `frequent_itemsets.csv` and `association_rules.csv`.

### 3.7 `evaluation/evaluator.py`

Aggregates everything into `results/metrics.json`. Top-level keys:

```
{
  "models": {logistic_regression, linear_svm, random_forest, skill_augmented_lr, keyword_baseline},
  "winner": "random_forest",
  "lr_grid_search": [...], "svm_grid_search": [...],
  "skill_extraction": {precision, recall, f1},
  "skill_overlap_at_k": {k, macro, per_category: {...}},
  "dataset": {train_size, val_size, test_size, n_categories},
  "skill_mining": {top_skills_rows, cooccurrence_rows, gap_examples, apriori: {...}},
  "clustering": {sweep, best_k, silhouette, purity, n_used, top_per_cluster},
  "confusable_pairs": [{category_a, category_b, errors}, ...]
}
```

**Skill-overlap @ k** (custom metric, defined in this module):

```
Overlap_k(category) = mean over all resumes r in category of:
    | TopK_category ∩ Skills(r) | / k
```

Macro-averaged across all 24 categories.

**Confusable pairs** are computed from `predictions.csv`: for every test resume where the prediction differs from the truth, increment a counter on the unordered pair `(true, predicted)`. Top 10 returned.

### 3.8 `evaluation/figures.py`

Pure rendering. Reads from the saved CSVs and the metrics object, writes PNGs to `results/figures/`. Each figure function is independent and idempotent.

### 3.9 `pipeline.py`

The driver. Sequential, with print statements at each stage. No CLI flags currently. To run a single stage, instantiate the agent directly (see [HANDBOOK §3.3](HANDBOOK.md#33-running-individual-agents)).

---

## 4. Configuration reference

`config.py` is the single source of truth for paths and hyperparameters. Modify here, not in agent code.

| Setting | Default | Purpose |
|---|---:|---|
| `DATA_PATH` | `data/raw/UpdatedResumeDataSet.csv` | Where to read raw resumes. |
| `PROCESSED_DIR` | `data/processed/` | Stratified split outputs. |
| `RESULTS_DIR` | `results/` | All metrics and CSV outputs. |
| `FIGURES_DIR` | `results/figures/` | All PNGs. |
| `MANUAL_ANNOTATIONS_PATH` | `data/manual_annotations.csv` | Skill-extraction gold set. |
| `RANDOM_SEED` | `42` | Used for everything random. |
| `TRAIN_RATIO`, `VAL_RATIO`, `TEST_RATIO` | `0.70, 0.15, 0.15` | Stratified split ratios. |
| `TFIDF_MAX_FEATURES` | `10_000` | TF-IDF vocabulary cap. |
| `TFIDF_NGRAM_RANGE` | `(1, 2)` | Unigrams and bigrams. |
| `TFIDF_MIN_DF` | `2` | Drop singletons. |
| `LR_MAX_ITER` | `2000` | Newton-CG iterations. |
| `LR_C_VALUES` | `[0.1, 1.0, 10.0]` | LR grid search. |
| `SVM_C_VALUES` | `[0.1, 1.0, 10.0]` | SVM grid search. |
| `RF_N_ESTIMATORS` | `200` | RF tree count. |
| `TOP_N_SKILLS` | `10` | Skill-miner top-N. |
| `MIN_COOCCURRENCE` | `3` | Co-occurrence pruning. |
| `TOP_N_COOCCURRENCE` | `25` | Top pair retention. |
| `SKILL_GAP_EXAMPLES` | `5` | Number of skill-gap examples surfaced. |
| `SKILL_OVERLAP_K` | `10` | k for the custom overlap metric. |
| `KEYWORD_TOP_TERMS` | `30` | Per-category vocabulary size for the keyword baseline. |
| `APRIORI_MIN_SUPPORT` | `0.05` | 5% of resumes minimum. |
| `APRIORI_MIN_CONFIDENCE` | `0.60` | 60% minimum. |
| `APRIORI_MAX_K` | `4` | Cap for combinatorial explosion. |
| `CLUSTER_K_VALUES` | `[10, 16, 24, 32]` | K-means sweep. |
| `CLUSTER_SAMPLE_SIZE` | `1500` | Silhouette tractability cap. |
| `ANNOTATION_SAMPLE_SIZE` | `20` | Target gold-set size. |
| `ANNOTATION_CATEGORIES` | `[IT, ENGINEERING, FINANCE, HEALTHCARE, HR]` | Categories sampled for the gold set. |

---

## 5. Extending the pipeline

### Adding a new classifier
1. Add a new method `_train_<name>()` to `ScreeningAgent` that fits the model on the augmented matrix.
2. Call it inside `run()` and add the metrics dict to the returned object under a new key.
3. Update `evaluation/evaluator.py` to include the new key in `models_block`.
4. Update `evaluation/figures.py` `_classifier_comparison()` to add the new key to the bar chart.
5. (Optional) Update the report's classifier table.

### Adding a new mining algorithm
1. Implement it in `mining/<name>.py` with a single class exposing `run(df)`.
2. Register it in `pipeline.py` between the Skill Miner and the Evaluator.
3. Add CSV outputs to `results/`.
4. Add a figure renderer in `evaluation/figures.py`.
5. Surface it in `evaluation/evaluator.py` under a new top-level metrics key.

### Changing categories or the dataset
- Update `ANNOTATION_CATEGORIES` if the gold-set categories are no longer in the data.
- Re-run `python tools/build_annotations.py` to regenerate the gold set.
- The Preprocessing Agent handles unseen categories automatically; no code change required.

---

## 6. Performance notes

On a modern laptop (M2 Pro / Ryzen 7), the full pipeline runs in roughly:

| Stage | Time |
|---|---:|
| Preprocessing | 2 sec |
| Skill-Section | 6 sec |
| Screening (5 models + grid search) | 70 sec |
| Skill Miner (incl. Apriori) | 8 sec |
| Clusterer (K sweep + silhouette) | 60 sec |
| Evaluator + figures | 10 sec |
| **Total** | **~3 min** |

The two slow stages are the SVM calibration cross-validation (3-fold) and the silhouette score (`O(n²)`). Both could be parallelised further if needed.

Memory peak is approximately 800 MB during the K-means sweep on the TF-IDF subsample.

---

## 7. Code style and dependencies

- Python ≥ 3.10 (we use the union-type syntax `dict | None`).
- Strict adherence to `pandas` DataFrame in/out for agent methods.
- No global mutable state outside `config.py`.
- All randomness routed through `config.RANDOM_SEED`.
- Module imports follow `agents.foo`, `mining.foo`, `evaluation.foo` namespacing; run from the project root.

External dependencies (`requirements.txt`):

```
pandas>=2.0
scikit-learn>=1.3
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
jupyter>=1.0
regex>=2023.0
```

---

## 8. Known limitations

1. **Gold annotation set is small** (16 resumes). Skill-extraction precision/recall numbers are estimates rather than tight bounds.
2. **Bias detection is heuristic.** The current bias signals are placeholders. Production deployment would require a real fairness battery covering disparate impact.
3. **K-means assumes globular clusters.** The low silhouette scores suggest the TF-IDF resume geometry is not globular. HDBSCAN would be a natural follow-up.
4. **Apriori is corpus-wide.** Rules are not category-conditioned, so a rule like `social media → marketing` reflects the whole corpus, not a specific role.
5. **No incremental retraining.** Adding new resumes requires a full pipeline re-run.

These are documented in the report's "Limitations" subsection (Section 6.5 of `report/main.tex`) and inform the future-work direction.
