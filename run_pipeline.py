"""
End-to-End Master Pipeline Runner.

Orchestrates the entire research workflow from start to finish:
- Stage 1: Dataset Acquisition, Preprocessing & Non-IID Dirichlet Partitioning
- Stage 2: Isolated Local Client Training (4 independent models)
- Stage 3: Federated Collaborative Training (FedAvg aggregation)
- Stage 4: Centralized Baseline Training (theoretical upper bound)
- Stage 5: Standardized Evaluation on Held-Out KDDTest+
- Stage 6: Multi-Paradigm Comparison, Communication Analysis & Research Visualizations

Run via:
    python run_pipeline.py
"""

import sys
import time
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import print_banner, get_logger
from scripts.prepare_data import main as run_stage1
from scripts.train_local import main as run_stage2
from scripts.train_federated import main as run_stage3
from scripts.train_centralized import main as run_stage4
from scripts.evaluate import main as run_stage5
from scripts.run_comparison import main as run_stage6_comp
from scripts.plot_results import main as run_stage6_plots

logger = get_logger("orchestrator")


def main():
    parser = argparse.ArgumentParser(description="Master End-to-End Pipeline for Federated Network Anomaly Detection")
    parser.add_argument("--strategy", type=str, default="dirichlet", choices=["dirichlet", "controlled"],
                        help="Partitioning strategy: 'dirichlet' (default) or 'controlled'")
    parser.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration parameter (default: 0.5)")
    parser.add_argument("--rounds", type=int, default=5, help="Federated communication rounds (default: 5)")
    parser.add_argument("--local-epochs", type=int, default=2, help="Local epochs per client (default: 2)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate (default: 0.01)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--skip-prep", action="store_true", help="Skip data preparation if already processed")
    args = parser.parse_args()

    pipeline_start = time.time()
    print("\n" + "=" * 80)
    print("PRIVACY-PRESERVING FEDERATED NETWORK ANOMALY DETECTION".center(80))
    print("END-TO-END RESEARCH EXPERIMENTAL PIPELINE".center(80))
    print("=" * 80 + "\n")

    # Stage 1: Data Preparation & Partitioning
    if not args.skip_prep:
        print_banner("STAGE 1 / 6: DATASET PREPARATION & DIRICHLET PARTITIONING")
        run_stage1(strategy=args.strategy, alpha=args.alpha, random_state=args.seed)
    else:
        logger.info("Stage 1 skipped (--skip-prep flag provided).")

    # Stage 2: Isolated Local Client Training
    print_banner("STAGE 2 / 6: ISOLATED LOCAL CLIENT TRAINING (4 CLIENTS)")
    # Set sys.argv temporarily for scripts
    sys.argv = ["train_local.py", "--epochs", str(args.local_epochs), "--lr", str(args.lr), "--seed", str(args.seed)]
    run_stage2()

    # Stage 3: Federated Learning (FedAvg)
    print_banner("STAGE 3 / 6: FEDERATED LEARNING (FedAvg PARAMETER AGGREGATION)")
    sys.argv = ["train_federated.py", "--rounds", str(args.rounds), "--local-epochs", str(args.local_epochs), "--lr", str(args.lr), "--seed", str(args.seed)]
    run_stage3()

    # Stage 4: Centralized Baseline Training
    print_banner("STAGE 4 / 6: CENTRALIZED BASELINE TRAINING (UPPER BOUND)")
    sys.argv = ["train_centralized.py", "--epochs", str(args.local_epochs), "--lr", str(args.lr)]
    run_stage4()

    # Stage 5: Evaluation on Held-Out Test Set
    print_banner("STAGE 5 / 6: EVALUATION ON HELD-OUT TEST BENCHMARK")
    sys.argv = ["evaluate.py"]
    run_stage5()

    # Stage 6: Comparison Report & Research Plots
    print_banner("STAGE 6 / 6: RESEARCH COMPARISONS, COMMUNICATION & PLOTS")
    sys.argv = ["run_comparison.py"]
    run_stage6_comp()

    sys.argv = ["plot_results.py"]
    run_stage6_plots()

    total_time = time.time() - pipeline_start
    print("\n" + "=" * 80)
    print("RESEARCH PIPELINE EXECUTED SUCCESSFULLY IN {:.2f} SECONDS!".format(total_time).center(80))
    print("=" * 80)
    print("\nGenerated Research Deliverables:")
    print("  * Global Model:       models/global_federated_model.joblib")
    print("  * Local Models:        models/local_client_1..4.joblib")
    print("  * Centralized Model:   models/centralized_model.joblib")
    print("  * Baseline CSV:        results/metrics/baseline_comparison.csv")
    print("  * Evaluation CSV:      results/metrics/evaluation_summary.csv")
    print("  * Communication JSON:  results/metrics/communication_overhead.json")
    print("  * Research Figures:    results/plots/*.png (5 publication plots)\n")


if __name__ == "__main__":
    main()
