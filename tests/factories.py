from __future__ import annotations
import json
from pathlib import Path


def write_synthetic_dataset(data_dir: Path) -> None:
    """Escreve vagas.json / applicants.json / prospects.json sintéticos e mínimos,
    usando exatamente o schema e as strings de status que
    decision_match.preprocessing.make_supervised_dataset() espera.

    10 pares rotulados (4 positivos / 6 negativos) — suficiente para o
    train_test_split estratificado (test_size=0.2) não quebrar.
    """
    data_dir.mkdir(parents=True, exist_ok=True)

    vagas = {
        "1": {
            "perfil_vaga": {
                "principais_atividades": "Desenvolver APIs em Python e FastAPI",
                "competencia_tecnicas_e_comportamentais": "Python, SQL, comunicação",
                "areas_atuacao": "Tecnologia da Informação",
                "nivel profissional": "Pleno",
            }
        },
        "2": {
            "perfil_vaga": {
                "principais_atividades": "Suporte administrativo e financeiro",
                "competencia_tecnicas_e_comportamentais": "Excel, organização",
                "areas_atuacao": "Administrativo",
                "nivel profissional": "Junior",
            }
        },
    }

    def applicant(titulo: str, area: str, conhecimentos: str, cv: str) -> dict:
        return {
            "informacoes_profissionais": {
                "conhecimentos_tecnicos": conhecimentos,
                "area_atuacao": area,
                "titulo_profissional": titulo,
            },
            "formacao_e_idiomas": {"nivel_ingles": "Avançado", "nivel_espanhol": "Básico", "outro_idioma": ""},
            "cv_pt": cv,
        }

    applicants = {
        "10": applicant("Desenvolvedor Backend", "TI", "Python, FastAPI, SQL", "Experiência de 5 anos com Python e APIs REST."),
        "11": applicant("Engenheiro de Dados", "TI", "Python, SQL, ETL", "Experiência com pipelines de dados em Python."),
        "12": applicant("Analista Financeiro", "Financeiro", "Excel, contabilidade", "Experiência em rotinas financeiras e contábeis."),
        "13": applicant("Vendedor", "Comercial", "Negociação, CRM", "Experiência em vendas e atendimento ao cliente."),
        "14": applicant("Estagiário", "Administrativo", "Word, Excel básico", "Sem experiência profissional prévia."),
        "15": applicant("Assistente Administrativo", "Administrativo", "Excel, Word", "Experiência com rotinas administrativas e financeiras."),
        "16": applicant("Analista Administrativo", "Administrativo", "Excel avançado, organização", "Experiência em processos administrativos."),
        "17": applicant("Desenvolvedor Java", "TI", "Java, Spring", "Experiência com desenvolvimento de sistemas em Java."),
        "18": applicant("Recepcionista", "Administrativo", "Atendimento", "Experiência em recepção e atendimento ao público."),
        "19": applicant("Auxiliar de Limpeza", "Serviços Gerais", "Limpeza predial", "Experiência em limpeza e conservação predial."),
    }

    prospects = {
        "1": {
            "prospects": [
                {"codigo": "10", "situacao_candidado": "Contratado pela Decision"},
                {"codigo": "11", "situacao_candidado": "Aprovado"},
                {"codigo": "12", "situacao_candidado": "Não Aprovado pelo Cliente"},
                {"codigo": "13", "situacao_candidado": "Não Aprovado pelo RH"},
                {"codigo": "14", "situacao_candidado": "Não Aprovado pelo Requisitante"},
            ]
        },
        "2": {
            "prospects": [
                {"codigo": "15", "situacao_candidado": "Aprovado"},
                {"codigo": "16", "situacao_candidado": "Contratado pela Decision"},
                {"codigo": "17", "situacao_candidado": "Não Aprovado pelo RH"},
                {"codigo": "18", "situacao_candidado": "Não Aprovado pelo Cliente"},
                {"codigo": "19", "situacao_candidado": "Não Aprovado pelo Requisitante"},
            ]
        },
    }

    (data_dir / "vagas.json").write_text(json.dumps(vagas, ensure_ascii=False), encoding="utf-8")
    (data_dir / "applicants.json").write_text(json.dumps(applicants, ensure_ascii=False), encoding="utf-8")
    (data_dir / "prospects.json").write_text(json.dumps(prospects, ensure_ascii=False), encoding="utf-8")
