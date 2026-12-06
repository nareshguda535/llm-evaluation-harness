"""CLI demo: evaluate two local responders on the built-in eval set.

Runs with no API key and no external services. Scores are written to the
console and to reports/eval_report.md.
"""
import os

from evaluate import METRICS, render_report, run_evaluation


def main() -> None:
    print("LLM Evaluation Harness  [DEMO MODE: local responders, local metrics]")
    results = run_evaluation()

    header = f"{'responder':<12}" + "".join(f"{m:>14}" for m in METRICS)
    print("\n" + header)
    print("-" * len(header))
    for name, res in results.items():
        print(f"{name:<12}" + "".join(f"{res['aggregate'][m]:>14.3f}" for m in METRICS))

    g, b = results["grounded"]["aggregate"], results["baseline"]["aggregate"]
    print(f"\nGrounded beats baseline on faithfulness by "
          f"{g['faithfulness'] - b['faithfulness']:+.3f} and on token F1 by "
          f"{g['token_f1'] - b['token_f1']:+.3f} "
          f"across {len(results['grounded']['per_item'])} questions.")

    os.makedirs("reports", exist_ok=True)
    path = os.path.join("reports", "eval_report.md")
    with open(path, "w") as f:
        f.write(render_report(results))
    print(f"Full report written to {path}")


if __name__ == "__main__":
    main()
