"""
Module 6 Execution Script: Generate Research Plots & Communication Analysis.

Parses saved experimental logs and generates:
1. Communication overhead report & bandwidth savings metrics.
2. Five publication-grade figures in results/plots/.

Run via:
    python scripts/plot_results.py
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.communication import analyze_communication_overhead
from src.visualization import generate_all_plots


def main():
    comm = analyze_communication_overhead()

    print("\n" + "=" * 70)
    print("COMMUNICATION OVERHEAD & EFFICIENCY REPORT:")
    print(f"  - Model Parameters Transmitted: {comm['model_parameter_count']:,} parameters")
    print(f"  - Model Payload Size:          {comm['payload_kb_per_client']:.2f} KB per client")
    print(f"  - Round Communication Volume:  {comm['total_kb_per_round']:.2f} KB (4 clients up + down)")
    print(f"  - Total Federated Bandwidth:   {comm['total_federated_mb']:.3f} MB ({comm['num_communication_rounds']} rounds)")
    print(f"  - Centralized Raw Data Size:   {comm['raw_dataset_transfer_mb']:.2f} MB")
    print(f"  - Total Bandwidth Saved:       {comm['bandwidth_savings_percentage']:.2f}% reduction")
    print("=" * 70)

    print("\nGenerating all research plots...")
    generate_all_plots()

    print("\nAll plots saved to results/plots/:")
    print("  1. client_class_distributions.png")
    print("  2. federated_convergence.png")
    print("  3. confusion_matrices.png")
    print("  4. baseline_metrics_comparison.png")
    print("  5. communication_overhead.png\n")


if __name__ == "__main__":
    main()
