import argparse

from .evaluate import run_evaluation


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-eval", description="Open LLM Evaluation Harness")
    sub = p.add_subparsers(dest="command")

    # evaluate
    ep = sub.add_parser("evaluate", help="Run a single evaluation")
    ep.add_argument("--task", choices=["classification", "regression"], required=True)
    ep.add_argument("--dataset", choices=["breast_cancer", "diabetes"], required=True)
    ep.add_argument("--model", choices=["logistic", "random_forest", "linear"], required=True)
    ep.add_argument("--test-size", type=float, default=0.2)
    ep.add_argument("--seed", type=int, default=42)
    ep.add_argument("--calibrate", choices=["none", "sigmoid", "isotonic"], default="none")
    ep.add_argument("--output-dir", type=str, default="outputs/run")
    ep.add_argument("--verbosity", type=int, default=1)
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "evaluate":
        run_evaluation(
            task=args.task,
            dataset_name=args.dataset,
            model_name=args.model,
            test_size=args.test_size,
            seed=args.seed,
            calibrate=args.calibrate,
            output_dir=args.output_dir,
            verbosity=args.verbosity,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
