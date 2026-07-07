# Decision Match API

![CI](https://github.com/andreluizpedroso/DecisionMatchAPI/actions/workflows/ci.yml/badge.svg)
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

| Método | Endpoint | Descrição | Autenticação |
|---|---|---|---|
| GET | `/healthz` | Status do modelo | Pública |
| GET | `/metrics` | F1-score e ROC AUC do último treino | Pública |
| GET | `/examples` | IDs válidos para teste rápido | Requer `X-API-Key` |
| POST | `/predict` | Calcula score de match | Requer `X-API-Key` |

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

## 🔐 Autenticação e Rate Limiting

`/predict` e `/examples` exigem o header `X-API-Key`, validado contra a variável de ambiente `DECISION_MATCH_API_KEY` configurada no servidor. Sem a env var configurada no servidor, os endpoints protegidos retornam `500` (falha fechada — nunca libera acesso por engano); com a chave errada ou ausente, retornam `401`.

Limites de requisição por IP (configuráveis via env var, valores padrão entre parênteses):
- `/predict` — `PREDICT_RATE_LIMIT` (`20/minute`)
- `/examples` — `EXAMPLES_RATE_LIMIT` (`10/minute`)

Excedendo o limite, a API responde `429 Too Many Requests`.

```bash
export DECISION_MATCH_API_KEY="sua-chave-secreta"

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $DECISION_MATCH_API_KEY" \
  -d '{"job_text": "Java Spring", "applicant_text": "Java Spring Boot"}'
```

---

## 📊 Métricas do Modelo

```
F1-score:  0.396   (medido antes da correção de class_weight)
ROC AUC:   0.755   (medido antes da correção de class_weight)
```

> ⚠️ Estes números foram medidos **antes** da aplicação de `class_weight='balanced'` (ver seção "Limitações do Modelo" abaixo). O código já foi corrigido — o `README` afirmava usar `class_weight='balanced'`, mas o código não aplicava. Os números acima serão atualizados no próximo retreino com o dataset real.

---

## ⚠️ Limitações do Modelo

- **Baseline intencionalmente simples**: TF-IDF (uni+bigramas, ~90 stopwords PT-BR estáticas, até 40k features) + Regressão Logística — sem embeddings, sem cross-validation, avaliado com um único split 80/20 estratificado (`random_state=42`).
- **Dataset pequeno e de uma única empresa**: o modelo aprende com decisões históricas de contratação de uma empresa específica — sem auditoria de viés/fairness. Como o modelo influencia decisões sobre candidatos reais, ele **não deve ser usado para rejeição automática sem revisão humana**.
- **Correção aplicada**: `class_weight='balanced'` foi adicionado à `LogisticRegression` para corrigir a divergência entre o que o README afirmava e o que o código de fato fazia — deve ajudar com o desbalanceamento de classes, mas o ganho real só será confirmado no próximo retreino com o dataset completo.
- **Roadmap de melhoria** (ordenado por esforço/impacto):
  1. Cross-validation (k-fold) em vez de um único split, para uma estimativa de métrica mais confiável num dataset pequeno.
  2. Tuning do `threshold` (já exposto como query param em `/predict`) — 0.5 não é necessariamente o ponto ótimo de F1 ou do trade-off precisão/recall.
  3. Features mais ricas: embeddings de sentença (ex: sentence-transformers multilingue) em vez de/além do TF-IDF.
  4. Mais dados de treino / melhor qualidade de rótulo (hoje os status "neutros" são descartados inteiramente).
  5. Tratamento de desbalanceamento além do `class_weight` (ex: SMOTE), se o desbalanceamento for severo.

---

## 🧪 Testes

```bash
pytest -q
```

Os testes não dependem do dataset real (`data/*.json` é gitignored) — usam um dataset sintético mínimo em `tests/factories.py`, gerado sob demanda via a fixture `synthetic_data_dir`. Isso garante que o CI rode em qualquer checkout limpo.

CI (GitHub Actions) roda `pytest` com cobertura (`pytest-cov`) e lint (`ruff`) em todo push/PR para `main`. Threshold de cobertura configurado: **≥ 60%** (cobertura atual: ~84%).
