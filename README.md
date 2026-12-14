# Deteccao-de-Anomalias-em-Transacoes-em-Python
# Detecção de Fraudes em Cartões de Crédito

Este projeto apresenta um fluxo completo de análise exploratória, pré-processamento, treinamento, otimização e interpretabilidade de modelos de *Machine Learning* para a identificação de transações fraudulentas em cartões de crédito.

---

## 1. O Problema e o Impacto do Desbalanceamento na Avaliação

O objetivo do projeto é classificar transações financeiras entre **legítimas (`Class = 0`)** e **fraudulentas (`Class = 1`)**.

O principal desafio técnico desse conjunto de dados é o **extremo desbalanceamento entre as classes**:

* **Transações legítimas (`0`):** \~99,83% dos registros ($85.295$ amostras no conjunto de teste).
* **Transações fraudulentas (`1`):** \~0,17% dos registros ($148$ amostras no conjunto de teste).

### Por que o desbalanceamento muda a forma de avaliar?

Em cenários altamente desbalanceados, a **acurácia (`accuracy`) torna-se enganosa**. Um modelo ingênuo que classificasse todas as transações como legítimas alcançaria **99,83% de acurácia**, mas falharia em 100% do objetivo real do negócio (detectar fraudes).

Por isso, a avaliação concentra-se especificamente na **classe minoritária (`Class = 1`)**, utilizando três métricas principais:

* **Recall (Revocação):** mede a proporção de fraudes reais que o modelo conseguiu capturar. Em prevenção a fraudes, um *recall* baixo representa prejuízo financeiro direto por fraudes não bloqueadas.
* **Precision (Precisão):** mede a proporção de alertas emitidos que eram de fato fraudes. Uma precisão muito baixa gera excesso de falsos positivos (bloqueio indevido de cartões de clientes legítimos).
* **F1-score:** média harmônica entre *Precision* e *Recall*, útil para avaliar o equilíbrio geral do classificador na classe de fraude.

---

## 2. Preparação dos Dados

Para estruturar os dados antes da modelagem, foram aplicadas as seguintes etapas:

1. **Engenharia e Transformação de Atributos (`Amount`):**
   * Criação da variável `Amount_log` utilizando transformação logarítmica ($\log(1 + \text{Amount})$) para reduzir a assimetria da distribuição dos valores das transações.
   * Criação da variável `Amount_scaled` com `StandardScaler` para padronizar a escala da variável numérica.
2. **Divisão Estratificada (`Train/Test Split`):**
   * Separação dos dados em **70% treino** e **30% teste** (`test_size=0.3`, `random_state=42`) utilizando o parâmetro `stratify=y`, garantindo que a proporção original de \~0,17% de fraudes fosse preservada tanto no treino quanto no teste.
3. **Encapsulamento com `Pipeline`:**
   * Uso de `Pipeline` integrando `StandardScaler` e os classificadores (Regressão Logística e Random Forest), assegurando que o ajuste da escala ocorra estritamente dentro dos dados de treino e evitando vazamento de dados (*data leakage*).
4. **Exploração de Técnicas de Reamostragem:**
   * Implementação de experimentos exploratórios com *Undersampling* (`df_under`) e *Oversampling* sintético via `SMOTE` (`X_res, y_res`), além do uso nativo de pesos nas classes (`class_weight="balanced"` no Random Forest e `scale_pos_weight=10` no XGBoost).

---

## 3. Comparação entre os Modelos (Classe de Fraude `1`)

Todos os modelos abaixo foram avaliados sobre o mesmo conjunto de teste estratificado contendo **$85.443$ transações** ($148$ fraudes reais):

| Modelo / Configuração | Precision (`1`) | Recall (`1`) | F1-score (`1`) | Observação |
| :--- | :---: | :---: | :---: | :--- |
| **Regressão Logística** (limiar `0.5`) | `0.87` | `0.66` | `0.75` | Baseline linear; captura menos padrões não lineares de fraude (`AUC = 0.9297`). |
| **Regressão Logística** (limiar `0.3`) | `0.85` | `0.71` | `0.77` | Reduzir o limiar elevou o *recall* de `0.66` para `0.71` com leve queda na precisão. |
| **Random Forest Pipeline** (limiar `0.5`) | `0.84` | `0.76` | `0.80` | Bom equilíbrio inicial utilizando `class_weight="balanced"`. |
| **Random Forest Pipeline** (limiar `0.3`) | `0.61` | **`0.81`** | `0.70` | **Maior recall geral**, capturando \~120 das 148 fraudes, ao custo de mais falsos positivos. |
| **XGBoost (`scale_pos_weight=10`)** | **`0.94`** | `0.78` | **`0.85`** | **Melhor equilíbrio geral (F1 = 0.85)** e altíssima precisão na detecção de fraudes. |
| **XGBoost (`GridSearchCV` ampliado)** | `0.92` | `0.73` | `0.81` | Combinação vencedora na validação (`cv=3`), mas com generalização inferior no teste. |

### Síntese Comparativa

* O **XGBoost com `scale_pos_weight=10`** obteve o melhor desempenho global para a classe de fraude, combinando **94% de precisão** com **78% de recall** (`F1-score = 0.85`).
* O **Random Forest com limiar `0.3`** destacou-se quando a prioridade absoluta é maximizar o **recall (`0.81`)**, aceitando uma precisão menor (`0.61`) para deixar passar o menor número possível de fraudes.

---

## 4. Limiar de Decisão Escolhido e Interpretabilidade com SHAP

### Ajuste do Limiar de Decisão (`Threshold = 0.3`)

Por padrão, classificadores binários convertem probabilidades em classes usando o ponto de corte `0.5`. Como o custo de não detectar uma fraude é alto, foi testado o **limiar de decisão `0.3`** (`y_probs > 0.3`):

* No **Pipeline com Random Forest**, essa mudança aumentou o *recall* da classe de fraude de **`0.76` para `0.81`** (elevando o *macro avg recall* de `0.88` para `0.90`), enquanto a precisão caiu de `0.84` para `0.61`.
* Esse resultado demonstra na prática o *trade-off* operacional: limiares menores tornam o sistema mais sensível para interceptar fraudes, exigindo maior capacidade de verificação de alertas legítimos.

### O que o SHAP mostrou sobre o modelo

A explicação global SHAP do XGBoost foi calculada sobre 100 transações do conjunto de teste. As variáveis com maior contribuição média foram:

1. `V4`
2. `V14`
3. `V12`
4. `V10`
5. `V3`

O SHAP indica quais atributos mais movem as previsões da base, mas não afirma causalidade.

---

## 5. Evoluções Realizadas em Relação à Abordagem Base (Expert)

Em comparação à estrutura inicial apresentada pela Expert, foram implementadas e avaliadas duas melhorias principais no fluxo de modelagem:

### 1. Pipeline com Random Forest e Ajuste de Limiar de Decisão

* **O que foi feito:** substituição do treino isolado por um `Pipeline` estruturado com `StandardScaler` e `RandomForestClassifier` (`n_estimators=50`, `max_depth=10`, `class_weight="balanced"`), seguido pela extração de probabilidades (`predict_proba`) e avaliação comparativa entre o limiar padrão (`0.5`) e o limiar ajustado (`0.3`).
* **Resultado:** garantiu um fluxo livre de vazamento de dados entre treino e teste e comprovou o ganho de sensibilidade (*recall* subindo de `0.76` para `0.81`) ao calibrar o ponto de corte para o contexto de fraude.

### 2. Ampliação da Busca de Hiperparâmetros do `GridSearchCV` no XGBoost

* **O que foi feito:** expansão da grade de pesquisa (`param_grid_expand`) além de `max_depth` (`[3, 5]`) e `n_estimators` (`[50, 100]`), incorporando a taxa de aprendizado **`learning_rate` (`[0.05, 0.1]`)** e a subamostragem de linhas **`subsample` (`[0.8, 1]`)**, otimizados diretamente para `scoring="recall"` com validação cruzada (`cv=3`).
* **Resultado:** a busca identificou a combinação `{'learning_rate': 0.05, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8}` como melhor média na validação cruzada. Ao confrontar esse modelo no conjunto de teste (`recall = 0.73`, `precision = 0.92`, `F1 = 0.81`) contra o XGBoost anterior (`recall = 0.78`, `precision = 0.94`, `F1 = 0.85`), verificou-se que a configuração anterior manteve melhor generalização em `X_test` — evidenciando a importância de validar ganhos da validação cruzada no conjunto de teste antes de promover um modelo.
