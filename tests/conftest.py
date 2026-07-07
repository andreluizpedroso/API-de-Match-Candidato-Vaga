# tests/conftest.py
"""
Garante que o pacote `decision_match` seja importável durante os testes,
independente de onde o pytest for executado.
Também ajusta o diretório de trabalho para a raiz do projeto,
para que caminhos como Path("data") funcionem nos testes.
"""

import os
import sys
from pathlib import Path
import pytest


# Raiz do projeto: .../decision-match
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Coloca a raiz do projeto no sys.path (antes de outros caminhos)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Precisa existir antes de qualquer import de decision_match.predict_api,
# que lê essa env var no import do módulo para configurar a autenticação.
os.environ.setdefault("DECISION_MATCH_API_KEY", "test-key-for-ci")


@pytest.fixture(autouse=True, scope="session")
def _set_cwd_to_project_root():
    """
    Força o diretório de trabalho para a raiz do projeto durante toda a sessão de testes.
    Isso garante que Path("data") e similares funcionem.
    """
    os.chdir(PROJECT_ROOT)
    yield


@pytest.fixture()
def synthetic_data_dir(tmp_path):
    """Diretório com um dataset sintético mínimo (vagas/applicants/prospects),
    para testes que não devem depender do dataset real (gitignored, não
    presente no checkout limpo usado pelo CI)."""
    from tests.factories import write_synthetic_dataset

    write_synthetic_dataset(tmp_path)
    return tmp_path
