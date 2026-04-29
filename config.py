# config.py — central configuration for the multi-agent pipeline.
# Owner: Member 1 (Cheng-hsiu Tsai)

# --- Paths ---
DATA_PATH = "data/raw/UpdatedResumeDataSet.csv"
PROCESSED_DIR = "data/processed/"
RESULTS_DIR = "results/"
FIGURES_DIR = "results/figures/"
MANUAL_ANNOTATIONS_PATH = "data/manual_annotations.csv"

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Data splits ---
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# --- TF-IDF ---
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2

# --- Logistic Regression ---
LR_MAX_ITER = 2000
LR_C_VALUES = [0.1, 1.0, 10.0]   # grid search on validation set

# --- Linear SVM ---
SVM_C_VALUES = [0.1, 1.0, 10.0]

# --- Random Forest ---
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = None

# --- Skill mining ---
TOP_N_SKILLS = 10
MIN_COOCCURRENCE = 3
TOP_N_COOCCURRENCE = 25
SKILL_GAP_EXAMPLES = 5

# --- Apriori (frequent itemset mining + association rules) ---
APRIORI_MIN_SUPPORT = 0.05      # at least 5% of resumes contain the itemset
APRIORI_MIN_CONFIDENCE = 0.60   # 60%
APRIORI_MAX_K = 4

# --- K-means clustering ---
CLUSTER_K_VALUES = [10, 16, 24, 32]
CLUSTER_SAMPLE_SIZE = 1500

# --- Skill-overlap @ k (domain-specific metric) ---
SKILL_OVERLAP_K = 10

# --- Keyword baseline ---
KEYWORD_TOP_TERMS = 30  # number of TF-IDF terms per category used as keywords

# --- Manual annotation subset ---
ANNOTATION_SAMPLE_SIZE = 20
ANNOTATION_CATEGORIES = [
    "INFORMATION-TECHNOLOGY",
    "ENGINEERING",
    "FINANCE",
    "HEALTHCARE",
    "HR",
]
