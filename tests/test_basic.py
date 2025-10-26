from llm_eval_harness.evaluate import run_evaluation

def test_classification_breast_cancer(tmp_path):
    out = run_evaluation(
        task="classification",
        dataset_name="breast_cancer",
        model_name="logistic",
        output_dir=str(tmp_path / "bc"),
        verbosity=0,
    )
    assert "metrics" in out and "f1" in out["metrics"]

def test_regression_diabetes(tmp_path):
    out = run_evaluation(
        task="regression",
        dataset_name="diabetes",
        model_name="linear",
        output_dir=str(tmp_path / "diab"),
        verbosity=0,
    )
    assert "metrics" in out and "r2" in out["metrics"]
