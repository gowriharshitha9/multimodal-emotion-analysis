"""
Master Evaluation & Report Generation Orchestrator Script

Runs all evaluations, figures generation, and summary report compilation in order:
1. evaluate_text.py
2. evaluate_face.py
3. evaluate_multimodal.py
4. generate_paper_figures.py
5. generate_evaluation_summary.py
"""

import sys
import time

from evaluate_text import evaluate_text_model
from evaluate_face import evaluate_facial_model
from evaluate_multimodal import evaluate_multimodal_pipeline
from generate_paper_figures import generate_figures
from generate_evaluation_summary import generate_summary

def main():
    t_start = time.time()
    print("==================================================================", flush=True)
    print("STARTING FULL REPRODUCIBLE EVALUATION SUITE", flush=True)
    print("==================================================================", flush=True)

    # 1. Text Model Evaluation
    print("\n>>> [1/5] Running Text Model Evaluation (GoEmotions)...", flush=True)
    text_metrics = evaluate_text_model()

    # 2. Facial Model Evaluation
    print("\n>>> [2/5] Running Facial Model Evaluation (FER2013)...", flush=True)
    face_metrics = evaluate_facial_model()

    # 3. Multimodal Pipeline Evaluation
    print("\n>>> [3/5] Running Multimodal & Fusion Pipeline Evaluation...", flush=True)
    multimodal_res = evaluate_multimodal_pipeline(dataset_samples=None)

    # 4. Generate IEEE Paper Figures
    print("\n>>> [4/5] Generating IEEE Publication Figures...", flush=True)
    generate_figures()

    # 5. Generate Consolidated Evaluation Summary Report
    print("\n>>> [5/5] Compiling Consolidated Summary Report...", flush=True)
    generate_summary()

    t_end = time.time()
    print("\n==================================================================", flush=True)
    print(f"ALL EVALUATIONS & REPORT GENERATION COMPLETED IN {t_end - t_start:.2f}s", flush=True)
    print("==================================================================", flush=True)

if __name__ == "__main__":
    main()
