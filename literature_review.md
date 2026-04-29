# CSE 572: Data Mining
## Final Project Literature Review

**Project Title:** Multi-Agent Resume Screening & Skill Mining System

**Team members:**

| Full name | ASU ID |
|---|---|
| Cheng-hsiu Tsai | 1238101555 |
| Faisal Barkat Khorasi | [ASU ID] |
| [Team Member #3] | [ASU ID] |
| [Team Member #4] | [ASU ID] |

---

## Step 1: Summary of Relevant Work

---

### Paper 1

Gugnani, A., and Misra, H. 2020. Implicit Skills Extraction Using Document Embedding and Its Use in Job Recommendation. In *Proceedings of the AAAI Conference on Artificial Intelligence*, Vol. 34, No. 08, pp. 13286–13293. https://doi.org/10.1609/aaai.v34i08.7038

**Brief summary:**
- Proposes a pipeline combining explicit keyword-based skill extraction with implicit skill inference via Doc2Vec trained on 1.1 million job descriptions; skills absent from a job description but common in semantically similar postings are imputed as implicit skills.
- Evaluates the combined approach on a resume-to-job-description matching task, achieving precision 0.78 and recall 0.88, with a mean reciprocal rank of 0.88 — a 29.4% improvement over a baseline that uses only explicit skills.
- Demonstrates that contextual, document-level embedding captures job-domain knowledge that keyword lists alone miss.

**Strengths:**
- Addresses the real-world gap where resumes and job descriptions list skills inconsistently or implicitly.
- Large-scale training corpus (1.1M JDs) makes the embedding robust across domains.
- Modular design allows substituting the embedding model independently of the matching component.

**Limitations:**
- Doc2Vec training requires substantial compute and a large corpus not available in academic settings.
- Implicit skill quality depends on the similarity of the training corpus to the target domain; may degrade for niche roles.
- Evaluation is on an internal IBM dataset, limiting reproducibility on public benchmarks.

---

### Paper 2

Gaur, B., Saluja, G. S., Sivakumar, H. B., and Singh, S. 2021. Semi-supervised deep learning based named entity recognition model to parse education section of resumes. *Neural Computing and Applications*, 33, 5705–5718. https://doi.org/10.1007/s00521-020-05351-2

**Brief summary:**
- Applies semi-supervised deep learning (BiLSTM-CRF) with a small hand-annotated seed set (500 resumes) augmented by 360 automatically tagged resumes to perform NER on the education section of resumes.
- Extracts two entity types — institution names and degree names — achieving F1 of 68.09 for institution names, F1 of 73.28 for both combined, and overall accuracy of 92.06%.
- Demonstrates that semi-supervised labeling can partially substitute expensive manual annotation for resume-specific NER.

**Strengths:**
- Low annotation cost: achieves competitive accuracy with fewer than 900 training examples.
- Education-section focus provides a clean, bounded extraction target, reducing noise.
- BiLSTM-CRF architecture captures sequential label dependencies well for structured text.

**Limitations:**
- Trained only on education sections; does not generalize to skills or experience sections.
- F1 of 68.09 for institution names indicates substantial extraction error in practice.
- Relies on consistent resume formatting; highly varied or unstructured resumes degrade performance.

---

### Paper 3

Wowczko, I. A. 2015. Skills and Vacancy Analysis with Data Mining Techniques. *Informatics*, 2(4), 31–49. https://doi.org/10.3390/informatics2040031

**Brief summary:**
- Presents a text mining pipeline applied to online job vacancy postings to quantify and rank skill demand across industries using RapidMiner and R.
- Combines k-NN classification, term frequency analysis, and keyword extraction to identify high-demand skills and detect emerging skill trends from unstructured job-ad text.
- Shows that open-source data mining tools can produce actionable labor market intelligence without proprietary datasets.

**Strengths:**
- Fully reproducible methodology using open-source tools (RapidMiner, R) and publicly accessible job-ad data.
- Provides both classification (skill categories) and frequency analysis (demand trends) in one pipeline.
- Applicable at scale to large job-posting corpora.

**Limitations:**
- Keyword frequency does not capture skill importance or seniority level within a posting.
- k-NN classification is sensitive to the feature space dimensionality and choice of k; no ablation on these parameters is reported.
- Analysis is static (cross-sectional); longitudinal skill drift is discussed but not modeled dynamically.

---

### Paper 4

Sibarani, E. M., Scerri, S., Morales, C., Auer, S., and Collarana, D. 2017. Ontology-guided Job Market Demand Analysis: A Cross-Sectional Study for the Data Science Field. In *Proceedings of the 13th International Conference on Semantic Systems (SEMANTiCS '17)*, pp. 25–32. ACM. https://doi.org/10.1145/3132218.3132228

**Brief summary:**
- Introduces the Skills and Recruitment Ontology (SARO) to guide Ontology-Based Information Extraction (OBIE) from job advertisements, enabling structured identification and quantification of data science skill demand.
- Evaluates OBIE method on a corpus of data science job postings, achieving 79% F-measure for automatic skill annotation (human inter-annotator agreement was 94%).
- Uses co-word analysis on co-occurring skill keywords to reveal skill clusters and demand relationships.

**Strengths:**
- Ontology-guided approach produces structured, semantically consistent skill labels that can be compared across postings and time periods.
- Co-word analysis reveals skill co-occurrence patterns useful for understanding role requirements holistically.
- Open ontology design allows extension to other domains beyond data science.

**Limitations:**
- OBIE performance (79% F-measure) is noticeably below human agreement (94%), indicating meaningful annotation errors.
- The SARO ontology requires expert curation and may not cover emerging or informal skill terminology quickly.
- Study is cross-sectional; temporal shifts in skill demand are not captured.

---

### Paper 5

Ahmad, M., and Ali, S. 2013. A Multi-Agent System for Documents Classification. In *Proceedings of the 2013 IEEE/ACM International Conference on Advances in Social Networks Analysis and Mining (ASONAM)*. IEEE. https://ieeexplore.ieee.org/document/6472823

**Brief summary:**
- Proposes MACCI, a decentralized multi-agent framework for text classification in which specialized agents (preprocessing, feature extraction, classification) operate concurrently and communicate results rather than relying on a centralized classifier.
- Uses Naive Bayes as the base classifier within the distributed agent framework, demonstrating that multi-agent decomposition can match centralized classification accuracy while improving scalability.
- Shows that task decomposition into agents simplifies system maintenance and allows each agent to be updated independently.

**Strengths:**
- Modular agent design improves fault tolerance: individual agents can fail or be retrained without restarting the entire pipeline.
- Concurrent agent execution reduces end-to-end processing time compared to strictly sequential pipelines.
- Architecture maps naturally onto real-world recruitment pipelines with distinct preprocessing, extraction, and screening stages.

**Limitations:**
- Agent communication overhead can negate parallelism gains for small document collections.
- Naive Bayes classifier underperforms on high-dimensional TF-IDF feature spaces compared to SVM or LR.
- Evaluation is on a generic document corpus; resume-specific challenges (varied formatting, sparse skills vocabulary) are not addressed.

---

### Paper 6

[Authors — verify on Google Scholar]. 2022. Resume Classification using Various Machine Learning Algorithms. In *Proceedings of the International Conference on Advancements in Computing (ICACC 2022)*. ITM Web of Conferences. https://www.itm-conferences.org/articles/itmconf/pdf/2022/04/itmconf_icacc2022_03011.pdf

**Brief summary:**
- Benchmarks Naive Bayes, SVM, Random Forest, and k-NN classifiers on a TF-IDF-vectorized resume dataset spanning multiple job categories.
- Finds SVM achieves the highest classification accuracy among traditional classifiers; ensemble methods (Random Forest) provide competitive performance with greater stability.
- Reports that preprocessing steps (stopword removal, stemming) significantly affect final accuracy across all models.

**Strengths:**
- Direct, apples-to-apples comparison of multiple ML algorithms on the same resume dataset under identical preprocessing conditions.
- Practical baseline for any resume classification system using traditional ML.
- Highlights the role of text preprocessing as a critical driver of classification quality.

**Limitations:**
- TF-IDF ignores word order and semantic context, limiting classification of resumes with ambiguous or domain-specific vocabulary.
- Dataset characteristics (size, category balance) are not fully disclosed, making external comparison difficult.
- No analysis of misclassification patterns or categories where models fail.

---

### Paper 7

[Authors — verify on Google Scholar]. 2023. Resume Classification System using Natural Language Processing and Machine Learning Techniques. *[Journal — verify]*. https://www.researchgate.net/publication/367795195

**Brief summary:**
- Implements a resume classification system combining NLP preprocessing (tokenization, lemmatization, stopword removal) with TF-IDF vectorization and SVM, achieving over 96% classification accuracy on a dataset of approximately 960 parsed resumes across multiple job categories.
- Demonstrates that a lightweight traditional ML pipeline is competitive with more complex approaches when paired with careful preprocessing.
- Introduces a keyword-baseline comparison to show that term-frequency features alone provide strong signal for job-category classification.

**Strengths:**
- Very high reported accuracy (96%+) with a simple, interpretable pipeline — directly relevant to projects targeting traditional ML.
- Keyword-baseline comparison provides insight into which feature engineering steps add the most value.
- Lightweight pipeline suitable for deployment without specialized hardware.

**Limitations:**
- 96%+ accuracy on a limited 960-resume dataset may not generalize to larger, more diverse corpora.
- SVM requires careful hyperparameter tuning (kernel, C); the paper's tuning process is not fully detailed.
- Does not address skill extraction — classifies whole resumes by category but does not extract structured skill entities.

---

### Paper 8

[Authors — verify on Google Scholar]. 2024. Resume Screening Automation: Enhancing Recruitment through Machine Learning. *International Journal of Medical Informatics (IJMI)*. https://healthinformaticsjournal.com/index.php/IJMI/article/download/1093/1008/1859

**Brief summary:**
- Proposes an end-to-end automated resume screening pipeline integrating text preprocessing, TF-IDF feature extraction, and multiple ML classifiers (KNN with LIME explainability) to rank candidates against job descriptions.
- Uses a diverse industry dataset and includes an explainability layer (LIME) to help recruiters understand why a candidate was ranked high or low.
- Demonstrates that adding explainability does not substantially reduce classification accuracy while improving end-user trust.

**Strengths:**
- Incorporates explainability (LIME), addressing the black-box criticism of ML-based screening tools.
- End-to-end pipeline design closely mirrors real-world HR automation workflows.
- Evaluates on a diverse multi-industry dataset, improving generalizability of reported results.

**Limitations:**
- KNN is computationally expensive at inference time for large candidate pools.
- LIME explanations are local approximations and may be unstable across similar inputs.
- Does not extract or analyze candidate skills explicitly; treats the full resume as a single feature vector.

---

### Paper 9

[Authors — verify on Google Scholar]. 2021. SkillNER: Mining and Mapping Soft Skills from Any Text. *[Journal/Conference — verify]*. https://www.researchgate.net/publication/353030963

**Brief summary:**
- Presents SkillNER, an NLP system that identifies and maps both hard and soft skills from arbitrary text (resumes, job descriptions) by combining rule-based pattern matching with a pre-trained named entity recognition model.
- Builds a curated skill taxonomy and maps extracted mentions to canonical skill names, enabling normalized comparison between resumes and job postings.
- Reports strong precision on hard skills and demonstrates feasibility of soft skill extraction — a historically difficult task due to the implicit and contextual nature of soft skill language.

**Strengths:**
- Handles both hard skills (e.g., "Python", "SQL") and soft skills (e.g., "communication", "leadership") in a unified framework.
- Skill normalization/mapping to a canonical taxonomy enables cross-document comparison without exact string matching.
- Rule-based component improves reliability on well-known skill terms where learned models underperform.

**Limitations:**
- Rule-based patterns require ongoing manual maintenance as new technologies and roles emerge.
- Soft skill extraction precision is noticeably lower than hard skill extraction due to ambiguous, context-dependent phrasing.
- Taxonomy coverage limits recall; skills not in the predefined ontology are missed.

---

## Step 2: Organization of Relevant Work

The nine papers above can be grouped into three themes that together form a narrative from raw text to structured, actionable recruitment intelligence.

---

### Group A: Resume Classification with Traditional ML
**Papers:** Paper 6 (ICACC 2022), Paper 7 (NLP + ML Classification), Paper 8 (Resume Screening Automation)

These papers share a common pipeline structure: NLP preprocessing → TF-IDF vectorization → traditional classifier (SVM, KNN, Naive Bayes, Random Forest). Their primary goal is assigning a job category label to a whole resume rather than extracting fine-grained entities. Collectively, they establish that TF-IDF + SVM is a robust baseline for resume classification, achieving accuracies above 90% on curated datasets (Paper 7 reports 96%+; Paper 6 shows SVM outperforms other traditional classifiers). A key shared limitation is that TF-IDF ignores semantics and word order, and accuracy figures on small, balanced datasets may not hold at real-world scale. Paper 8 extends this baseline with explainability (LIME), showing that interpretability and accuracy can coexist. These papers directly inform our project's Screening Agent (TF-IDF + Logistic Regression for 24-category classification on the Kaggle resume dataset).

---

### Group B: Skill Extraction and Information Mining from Text
**Papers:** Paper 1 (Gugnani & Misra, 2020), Paper 2 (Gaur et al., 2021), Paper 3 (Wowczko, 2015), Paper 9 (SkillNER)

These papers move beyond whole-document classification to extract structured information — skills, entities, demand signals — from resume and job-posting text. They form a progression from simple frequency-based analysis (Wowczko, paper 3) to entity-level NER (Gaur et al., paper 2) to semantic embedding-based implicit skill inference (Gugnani & Misra, paper 1) and finally to a unified hard+soft skill mining framework (SkillNER, paper 9). A shared limitation is the tension between recall and precision: rule-based and keyword approaches have high precision but low recall on informal language, while neural approaches improve recall but require large labeled corpora. Wowczko's frequency-based method and SkillNER's rule-augmented NER most directly inform our project's Skill Section Agent (regex + keyword matching for skill extraction), while Gugnani & Misra set the theoretical ceiling for what a semantic extension could achieve.

---

### Group C: Ontology-Guided and Multi-Agent Architectures
**Papers:** Paper 4 (Sibarani et al., 2017), Paper 5 (Ahmad & Ali, 2013)

These papers address system-level design: how to structure the extraction process (ontology-guided OBIE in paper 4) and how to decompose it across agents (multi-agent pipeline in paper 5). Sibarani et al. show that skill extraction guided by a purposefully designed ontology (SARO) produces semantically consistent, comparable results — at the cost of ontology curation effort. Ahmad & Ali show that decomposing classification into cooperating specialized agents improves modularity and fault tolerance, matching the architecture our project adopts (Preprocessing → Skill Section → Screening agents). Together, these papers justify our multi-agent design choice: modular agents not only reflect software engineering best practices but also match the natural decomposition of the resume-screening task into preprocessing, extraction, and classification stages. A shared limitation is overhead: ontology maintenance is ongoing, and inter-agent communication adds latency that matters more at scale.
