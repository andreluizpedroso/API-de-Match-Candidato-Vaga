from pathlib import Path
from decision_match.preprocessing import (
    make_supervised_dataset,
    _clean_text,
    _extract_job_text,
    _extract_applicant_text,
)


def test_make_supervised_dataset_not_empty(synthetic_data_dir: Path):
    df = make_supervised_dataset(synthetic_data_dir)
    assert not df.empty
    assert {"text", "label"}.issubset(df.columns)
    assert set(df["label"].unique()) <= {0, 1}


def test_clean_text_normalizes_whitespace():
    assert _clean_text("  a   b\n\tc  ") == "a b c"
    assert _clean_text(None) == ""
    assert _clean_text("") == ""


def test_extract_job_text_joins_fields():
    job = {
        "perfil_vaga": {
            "principais_atividades": "Desenvolver APIs",
            "competencia_tecnicas_e_comportamentais": "Python",
            "areas_atuacao": "TI",
            "nivel profissional": "Pleno",
        }
    }
    text = _extract_job_text(job)
    assert "Desenvolver APIs" in text
    assert "Python" in text
    assert "TI" in text
    assert "Pleno" in text


def test_extract_applicant_text_joins_fields():
    applicant = {
        "informacoes_profissionais": {
            "conhecimentos_tecnicos": "Python, SQL",
            "area_atuacao": "TI",
            "titulo_profissional": "Desenvolvedor",
        },
        "formacao_e_idiomas": {"nivel_ingles": "Avançado", "nivel_espanhol": "Básico", "outro_idioma": ""},
        "cv_pt": "Experiência de 5 anos",
    }
    text = _extract_applicant_text(applicant)
    assert "Desenvolvedor" in text
    assert "Python, SQL" in text
    assert "Experiência de 5 anos" in text
