from pathlib import Path
from decision_match.model_training import train_and_eval


def test_train_and_eval_runs(synthetic_data_dir: Path, tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts"
    m = train_and_eval(synthetic_data_dir, artifacts_dir=artifacts_dir)
    assert m["n_train"] > 0 and m["n_test"] > 0
    assert 0.0 <= m["f1"] <= 1.0
    assert (artifacts_dir / "model.joblib").exists()
    assert (artifacts_dir / "last_report.txt").exists()
