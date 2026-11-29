# Modelagem de Risco de Crédito em Python

Projeto completo de **modelagem de probabilidade de default (PD)**, do dado bruto à política de crédito: exploração e limpeza, regressão logística, gradient boosting (XGBoost), calibração, taxa de aceitação, perda esperada, scorecard com WoE/IV e validação (KS, Gini, PSI). Acompanha uma **apostila de 60 páginas** com a teoria, exemplos resolvidos, exercícios e preparação para entrevistas.

## Resultados (base de teste, 11.763 empréstimos)

| Modelo | AUC | Gini | Observação |
|---|---|---|---|
| Regressão logística (variáveis brutas) | 0,868 | 0,737 | Modelo de referência |
| Regressão logística padronizada | 0,881 | 0,762 | `StandardScaler` + `Pipeline` |
| XGBoost (padrão) | 0,874 | 0,749 | Captura não linearidades e interações |
| XGBoost (validação cruzada, 4 folds) | 0,889 | 0,778 | Média dos folds |
| **Scorecard logístico com WoE** | **0,887** | **0,774** | **KS = 0,62**, ordenação monotônica por decil |

**Impacto na política de crédito (XGBoost):**

- Aprovando 85% dos pedidos, a **bad rate cai de 22,1% para 12,2%**.
- A estratégia de maior resultado econômico (juros dos bons menos LGD × exposição dos maus) é **aprovar ~70%**, com bad rate de 7,0%: lucro estimado de R$ 4,4 milhões, contra prejuízo de R$ 5,8 milhões aprovando todos.
- A **perda esperada** (PD × LGD × EAD) dos aprovados cai **67%** frente a aprovar todos; a perda prevista (R$ 14,2 mi) ficou próxima da realizada (R$ 14,6 mi), sinal de boa calibração.

## Conteúdo

| # | Notebook | O que faz | Técnicas |
|---|---|---|---|
| 1 | [Exploração e preparação](notebooks/01_explorando_e_preparando_dados.ipynb) | EDA, tabelas cruzadas, outliers, dados faltantes | pandas, IQR, imputação pela mediana |
| 2 | [Regressão logística](notebooks/02_regressao_logistica.ipynb) | PD, one-hot, limiar, matriz de confusão, ROC/AUC, impacto financeiro | `LogisticRegression`, `Pipeline` |
| 3 | [Gradient boosting](notebooks/03_gradient_boosting_xgboost.ipynb) | Importância, seleção de variáveis, validação cruzada, desbalanceamento, hiperparâmetros | `XGBClassifier`, `xgb.cv`, undersampling, `scale_pos_weight` |
| 4 | [Avaliação e implementação](notebooks/04_avaliacao_e_implementacao.ipynb) | Calibração, taxa de aceitação, bad rate, tabela de estratégias, perda esperada | `calibration_curve`, `CalibratedClassifierCV` |
| 5 | [Scorecard e validação](notebooks/05_bonus_scorecard_e_validacao.ipynb) | WoE, IV, scorecard (PDO), KS, Gini, decis, PSI | Logística em WoE |

**Apostila:** [APOSTILA.docx](APOSTILA.docx) (Word, com sumário) ou [APOSTILA.md](APOSTILA.md). São 12 capítulos: fundamentos (PD, LGD, EAD, perda esperada), Python para crédito, dados, regressão logística, métricas, boosting, calibração, política de crédito, scorecards, validação e monitoramento, regulação (Basileia/IRB, IFRS 9, Resolução CMN 4.966) e preparação para entrevistas.

## Estrutura

```
├── APOSTILA.docx / APOSTILA.md     teoria completa, exemplos e exercícios
├── requirements.txt
├── dados/
│   ├── cr_loan2.csv                base (32.581 empréstimos, 12 colunas)
│   ├── cr_loan_clean.csv           base limpa (gerada pelo notebook 01)
│   └── gerar_base.js               gerador da base sintética (semente fixa)
└── notebooks/
    ├── 01 ... 05 .ipynb            executados, com saídas e gráficos
    └── utils_credito.py            funções reutilizadas nos notebooks 04 e 05
```

## Como rodar

Requer Python 3.11 ou mais novo.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter lab notebooks
```

Rode os notebooks em ordem: o 01 gera `dados/cr_loan_clean.csv` (os notebooks 04 e 05 recriam o arquivo se ele não existir).

## Sobre os dados

A base é **sintética**, com o mesmo esquema da base pública *Credit Risk Dataset* (Kaggle). Ela embute padrões realistas: default crescente da nota A (10%) à G (64%), maior para quem aluga e para quem compromete mais renda, ~22% de default, efeitos não lineares e interações. Também traz sujeiras propositais para o exercício de limpeza (idades de 144 anos, faltantes em `person_emp_length` e `loan_int_rate`). Para usar a base real, basta substituir `dados/cr_loan2.csv` mantendo o nome.

## Tecnologias

Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib · Jupyter
