from fastapi.testclient import TestClient
from decision_match.predict_api import app

client = TestClient(app)

API_HEADERS = {"X-API-Key": "test-key-for-ci"}  # bate com o valor setado em conftest.py


def _inject_fake_model():
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    import decision_match.predict_api as mod

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=50)),
    ])
    X = ["a vaga pede java", "a vaga pede sap"]
    y = [1, 0]
    pipe.fit(X, y)
    mod._model = pipe
    return mod


def test_api_health_and_predict_by_text():
    _inject_fake_model()
    payload = {"job_text": "pede java", "applicant_text": "java spring experiência"}
    r = client.post("/predict", json=payload, headers=API_HEADERS)
    assert r.status_code == 200
    assert "match_score" in r.json()


def test_predict_missing_fields_returns_400():
    _inject_fake_model()
    r = client.post("/predict", json={}, headers=API_HEADERS)
    assert r.status_code == 400


def test_predict_by_ids_uses_data_dir(synthetic_data_dir, monkeypatch):
    mod = _inject_fake_model()
    monkeypatch.setattr(mod, "DATA_DIR", synthetic_data_dir)
    r = client.post("/predict", json={"job_id": "1", "applicant_id": "10"}, headers=API_HEADERS)
    assert r.status_code == 200
    assert "match_score" in r.json()


def test_predict_unknown_ids_returns_404(synthetic_data_dir, monkeypatch):
    mod = _inject_fake_model()
    monkeypatch.setattr(mod, "DATA_DIR", synthetic_data_dir)
    r = client.post("/predict", json={"job_id": "999", "applicant_id": "999"}, headers=API_HEADERS)
    assert r.status_code == 404


def test_healthz_reports_model_state():
    mod = _inject_fake_model()
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True

    mod._model = None
    r = client.get("/healthz")
    assert r.json()["model_loaded"] is False


def test_examples_returns_ids_from_data_dir(synthetic_data_dir, monkeypatch):
    mod = _inject_fake_model()
    monkeypatch.setattr(mod, "DATA_DIR", synthetic_data_dir)
    r = client.get("/examples?n=3", headers=API_HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert len(body["job_ids"]) <= 3
    assert len(body["applicant_ids"]) <= 3
    assert set(body["job_ids"]) <= {"1", "2"}


def test_metrics_no_report_yet(tmp_path, monkeypatch):
    _inject_fake_model()
    import decision_match.predict_api as mod
    monkeypatch.setattr(mod, "ARTIFACT_PATH", tmp_path / "artifacts" / "model.joblib")
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.json()["has_report"] is False


def test_metrics_reads_existing_report(tmp_path, monkeypatch):
    _inject_fake_model()
    import decision_match.predict_api as mod
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "last_report.txt").write_text(
        "F1: 0.500\nROC AUC: 0.600\n\nreport text", encoding="utf-8"
    )
    monkeypatch.setattr(mod, "ARTIFACT_PATH", artifacts_dir / "model.joblib")
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["has_report"] is True
    assert body["f1"] == 0.5
    assert body["roc_auc"] == 0.6


# --- Autenticação ---------------------------------------------------------

def test_predict_without_api_key_returns_401():
    _inject_fake_model()
    payload = {"job_text": "pede java", "applicant_text": "java spring experiência"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 401


def test_predict_with_wrong_api_key_returns_401():
    _inject_fake_model()
    payload = {"job_text": "pede java", "applicant_text": "java spring experiência"}
    r = client.post("/predict", json=payload, headers={"X-API-Key": "chave-errada"})
    assert r.status_code == 401


def test_examples_without_api_key_returns_401(synthetic_data_dir, monkeypatch):
    mod = _inject_fake_model()
    monkeypatch.setattr(mod, "DATA_DIR", synthetic_data_dir)
    r = client.get("/examples")
    assert r.status_code == 401


# --- Rate limiting ----------------------------------------------------------

def test_predict_rate_limit_returns_429(monkeypatch):
    """Com um limite bem baixo, alguma das requisições rápidas deve estourar 429.
    Não assume um número exato de hits anteriores acumulados por outros testes
    no mesmo processo — só garante que o limite É aplicado."""
    _inject_fake_model()
    monkeypatch.setenv("PREDICT_RATE_LIMIT", "2/minute")
    payload = {"job_text": "pede java", "applicant_text": "java spring experiência"}

    statuses = [
        client.post("/predict", json=payload, headers=API_HEADERS).status_code
        for _ in range(10)
    ]
    assert 429 in statuses
