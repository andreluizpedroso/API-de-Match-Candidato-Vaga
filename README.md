# Decision Match API

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-latest-green?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)

API de **Inteligência Artificial** que avalia a compatibilidade entre uma vaga de emprego e um candidato, retornando uma probabilidade de contratação.  
O sistema aprende com histórico real de contratações da empresa Decision para prever, de forma automática e padronizada, quais candidatos têm mais chance de ser aprovados em cada vaga.

---

## 💡 Por que esse projeto?

Empresas de recrutamento recebem dezenas de candidaturas por vaga e precisam decidir rapidamente quem avançar — mas fazer isso manualmente é caro, lento e inconsistente.  
Este projeto automatiza essa triagem inicial: dado o perfil de uma vaga e de um candidato, o sistema diz qual a chance real de aquela contratação dar certo, com base em histórico de decisões anteriores.  
O resultado é um processo de seleção mais ágil, justo e baseado em dados, sem depender da intuição de cada recrutador.

---

## 🛠 Stack

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.11 |
| API | FastAPI |
| ML | scikit-learn, pandas, numpy |
| Serialização | joblib |
| Testes | pytest |
| Empacotamento | Docker |

---

## 📂 Estrutura do Projeto

```
DecisionMatchAPI/
├── data/                       # Arquivos JSON do dataset
│   ├── applicants.json
│   ├── prospects.json
│   └── vagas.json
├── decision_match/
│   ├── preprocessing.py        # Leitura e limpeza dos dados
│   ├── feature_engineering.py  # Vetorização TF-IDF e modelo
│   ├── model_training.py       # Treino, avaliação e salvamento
│   ├── predict_api.py          # API FastAPI
│   ├── monitoring.py           # Log de previsões e drift
│   └── main.py                 # Pipeline de treino
├── frontend/                   # Demo estático (Vercel)
├── tests/                      # Testes unitários
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 🔄 Pipeline de Machine Learning

1. **Pré-processamento** — leitura dos JSONs, criação do dataset supervisionado e geração dos textos consolidados de vaga e candidato.

2. **Engenharia de Features** — vetorização TF-IDF com bigramas e stopwords PT-BR customizadas. Modelo: Regressão Logística com `class_weight='balanced'`.

3. **Treinamento** — split 80/20 estratificado, avaliado por F1-score e ROC AUC. Artefatos salvos em `artifacts/`.

4. **API** — endpoint `/predict` retorna score de match; endpoints auxiliares `/healthz`, `/metrics` e `/examples`.

5. **Monitoramento** — log de previsões em `artifacts/predictions_log.jsonl` e checagem de cobertura de vocabulário para detectar drift.

---

## 📦 Instalação e Execução

### Local (Python)

```bash
# 1) Criar e ativar ambiente virtual
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2) Instalar dependências
pip install -r requirements.txt

# 3) Treinar modelo
python -m decision_match.main

# 4) Rodar API
uvicorn decision_match.predict_api:app --reload
# Documentação: http://127.0.0.1:8000/docs
```

### Docker

```bash
docker build -t decision-match .
docker run -p 8000:8000 decision-match
```

---

## 🌐 Endpoints da API

| Método | Endpoint | Descrição |
|---|---|---|
| GET | `/healthz` | Status do modelo |
| GET | `/metrics` | F1-score e ROC AUC do último treino |
| GET | `/examples` | IDs válidos para teste rápido |
| POST | `/predict` | Calcula score de match |

### `POST /predict`

**Por IDs (base interna):**
```json
{ "job_id": "5185", "applicant_id": "31000" }
```

**Por texto livre:**
```json
{
  "job_text": "Desenvolvedor Java com Spring e APIs",
  "applicant_text": "Experiência com Java, Spring Boot, REST"
}
```

**Resposta:**
```json
{ "match_score": 0.2639, "label": 0, "threshold": 0.5 }
```

- `match_score` — probabilidade de match (0 a 1)
- `label` — classe prevista (1 = match, 0 = sem match)
- `threshold` — valor de corte (padrão 0.5, ajustável via query param)

---

## 📊 Métricas do Modelo

```
F1-score:  0.396
ROC AUC:   0.755
```

---

## 🧪 Testes

```bash
pytest -q
```

Meta: ≥ 80% de cobertura.
