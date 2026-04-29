"""
pipeline.py - End-to-end driver for the Multi-Agent Resume Screening &
Skill Mining System.
Owner: Member 1 (Cheng-hsiu Tsai)

Run:
    python pipeline.py
"""

import os
import config
from agents.preprocessing_agent import PreprocessingAgent
from agents.skill_section_agent import SkillSectionAgent
from agents.screening_agent import ScreeningAgent
from mining.skill_miner import SkillMiner
from mining.clusterer import ResumeClusterer
from evaluation.evaluator import Evaluator
from evaluation.figures import generate_all_figures


def run_pipeline():
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    print("=" * 60)
    print("Multi-Agent Resume Screening & Skill Mining Pipeline")
    print("=" * 60)

    print("\n[1/5] Preprocessing Agent ...")
    prep = PreprocessingAgent(config)
    df = prep.run()
    print(f"      Loaded {len(df)} resumes across {df['category'].nunique()} categories.")

    print("\n[2/5] Skill-Section Agent ...")
    skill_agent = SkillSectionAgent(config)
    df = skill_agent.run(df)
    avg_skills = df["skills"].apply(len).mean()
    print(f"      Avg skills extracted per resume: {avg_skills:.1f}")
    print(f"      Source breakdown: {df['skill_source'].value_counts().to_dict()}")

    print("\n[3/5] Screening Agent (LR / SVM / RF + keyword baseline) ...")
    screening = ScreeningAgent(config)
    screen_results = screening.run(df)

    print("\n[4/6] Skill Miner (top-N + Apriori + co-occurrence + gaps) ...")
    miner = SkillMiner(config)
    miner_results = miner.run(df)
    print(f"      Frequent itemsets: {miner_results['apriori']['n_frequent_itemsets']} | "
          f"rules: {miner_results['apriori']['n_rules']}")

    print("\n[5/6] Resume Clusterer (K-means + silhouette) ...")
    clusterer = ResumeClusterer(
        config,
        k_values=config.CLUSTER_K_VALUES,
        sample_size=config.CLUSTER_SAMPLE_SIZE,
    )
    cluster_results = clusterer.run(df)
    print(f"      Best k={cluster_results['best_k']} | "
          f"silhouette={cluster_results['silhouette']:.4f} | "
          f"purity={cluster_results['purity']:.4f}")

    print("\n[6/6] Evaluator ...")
    evaluator = Evaluator(config)
    metrics = evaluator.report(screen_results, df, miner_results, cluster_results)

    print("\n[+] Generating figures ...")
    generate_all_figures(config, df, screen_results, miner_results, metrics, cluster_results)

    print("\n" + "=" * 60)
    print(f"Pipeline complete. Outputs in {config.RESULTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
