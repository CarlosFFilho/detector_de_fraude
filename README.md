# Detector de Fraudes em Cartão de Crédito

Projeto de classificação para identificar transações fraudulentas em uma base extremamente desbalanceada, comparando Regressão Logística, Random Forest e XGBoost, com balanceamento via SMOTE, ajuste de hiperparâmetros por validação cruzada e interpretação do modelo com SHAP.

**Stack:** Python · pandas · scikit-learn · imbalanced-learn · XGBoost · SHAP · matplotlib

**Notebook:** [`detector_fraudes.ipynb`](detector_fraudes.ipynb)

---

## 1. O problema e por que o desbalanceamento muda a forma de avaliar

A base contém **284.807 transações** de cartão de crédito, com 30 variáveis de entrada (`Time`, `V1` a `V28` e `Amount`) e a variável-alvo `Class` (0 = normal, 1 = fraude). As variáveis `V1` a `V28` são componentes anonimizados (resultado de PCA), então não têm significado de negócio direto.

O ponto central é o desbalanceamento: **99,83% das transações são normais e apenas 0,17% são fraudes**. Isso muda a avaliação:

- **A acurácia perde o sentido.** Um modelo que classifica tudo como "normal" já acerta 99,83% e não detecta nenhuma fraude. No teste, todos os modelos passaram de 99,7% de acurácia, o que diz muito pouco.
- **O foco passa a ser a classe Fraude**, com três métricas: **recall** (das fraudes reais, quantas foram detectadas), **precisão** (dos alertas emitidos, quantos eram fraude de fato) e **F1** (equilíbrio entre as duas).
- **A curva Precisão-Recall é mais informativa que a ROC.** Com ~85 mil transações normais no teste, até uma taxa de falsos positivos de 0,1% gera muitos alertas falsos, algo que a ROC esconde.
- **Os erros têm custos diferentes.** Uma fraude não detectada (falso negativo) e um alerta falso (falso positivo) custam coisas distintas, e por isso o limiar de decisão importa.

## 2. Preparação dos dados

1. **Transformação logarítmica em `Amount`.** A coluna tem ordem de grandeza muito superior às demais e é assimétrica. Foi criada `Amount_log = log1p(Amount)` e a coluna original foi removida.
2. **Separação entre entradas e alvo.** `Class` é o alvo; as demais colunas (incluindo `Amount_log`) são as features.
3. **Padronização com `StandardScaler`** (média 0, desvio padrão 1), para que variáveis em escalas diferentes contribuam de forma equilibrada.
4. **Divisão treino/teste 70/30, estratificada** (`random_state=42`), mantendo a proporção de fraudes nos dois conjuntos. O teste ficou com 85.443 transações, sendo **148 fraudes**.
5. **Balanceamento do treino com SMOTE** (`sampling_strategy=0.1`, `k_neighbors=5`), aplicado **somente ao conjunto de treino**, depois da divisão, para não contaminar o teste. As fraudes passaram de 0,17% para cerca de **9,1% do treino** (1 fraude para cada 10 normais).

## 3. Comparação entre os modelos

### 3.1 Linha de base: conjunto de teste, limiar 0,5

Modelos treinados com hiperparâmetros fixos e avaliados no teste (148 fraudes, 85.295 normais). Métricas da **classe Fraude**:

| Modelo | Precisão | Recall | F1 | Falsos positivos | Fraudes não detectadas | AUC-ROC |
|---|---|---|---|---|---|---|
| Regressão Logística | 0,3455 | **0,8311** | 0,4881 | 233 | 25 | 0,9625 |
| Random Forest | **0,9120** | 0,7703 | **0,8352** | 11 | 34 | 0,9620 |
| XGBoost | 0,5524 | 0,7838 | 0,6480 | 94 | 32 | **0,9748** |

- A **Regressão Logística** teve o maior recall, mas com precisão baixa (233 alertas falsos).
- O **Random Forest** apresentou o melhor equilíbrio (F1 de 0,835), com apenas 11 falsos positivos, ao custo de 34 fraudes não detectadas.
- O **XGBoost** teve a maior AUC-ROC, mas precisão de apenas 0,55 no limiar 0,5.
- Na curva Precisão-Recall, o Random Forest também se destacou, coerente com o melhor F1.

### 3.2 Após o ajuste de hiperparâmetros: validação cruzada, limiar 0,3

Busca em grade (`GridSearchCV`) com `StratifiedKFold` de 3 divisões, otimizando o **recall** no limiar 0,3. Métricas médias da validação cruzada, classe Fraude:

| Modelo | Melhores hiperparâmetros | Precisão | Recall | F1* | PR-AUC |
|---|---|---|---|---|---|
| Regressão Logística | `C=10`, `class_weight='balanced'` | 0,6679 | 0,9640 | 0,789 | 0,9651 |
| Random Forest | `max_depth=20`, `min_samples_leaf=5`, `n_estimators=100`, `class_weight='balanced_subsample'` | **0,9878** | 0,9975 | **0,993** | **0,9996** |
| XGBoost | `max_depth=3`, `learning_rate=0.1`, `n_estimators=200`, `scale_pos_weight=24` | 0,8410 | **0,9998** | 0,914 | 0,9981 |

\* F1 calculado a partir da precisão e do recall médios da validação cruzada.

O **Random Forest** foi escolhido como modelo final por combinar recall e precisão altos. O XGBoost atingiu o maior recall, mas com mais falsos positivos, e a Regressão Logística ficou como baseline.

> **Atenção ao ler estes números:** o SMOTE foi aplicado antes da validação cruzada, então as partições de validação contêm amostras sintéticas e as métricas desta seção tendem a ser otimistas em relação ao desempenho em dados reais (veja a seção 6).

## 4. Limiar de decisão e o que o SHAP mostrou

### Limiar de decisão

O limiar foi reduzido de **0,5 para 0,3**. Em detecção de fraude, deixar passar uma fraude costuma custar mais do que revisar um alerta falso, então o modelo foi tornado mais sensível à classe positiva. O limiar de 0,3 foi usado na busca de hiperparâmetros (recall e precisão calculados com ele), e o critério de seleção do modelo foi o recall.

### Interpretabilidade com SHAP

O SHAP (`TreeExplainer`) foi aplicado ao Random Forest otimizado, usando todas as 148 fraudes do teste e uma amostra de 2.000 transações normais. O que apareceu:

- **V14 é a variável mais importante**, tanto na importância nativa do Random Forest (20,6%) quanto no SHAP. Em seguida vêm `V12`, `V4`, `V10`, `V3`, `V17`, `V11` e `V16`. `Amount_log` e `Time` têm importância pequena (menos de 1%).
- **Valores muito baixos (negativos) de V14 empurram a previsão para fraude.** No gráfico de dependência, o SHAP de V14 fica em torno de +0,13 para valores bem negativos e cai de forma acentuada perto de zero, ficando negativo para valores positivos.
- **V12, V10, V17 e V3** seguem o mesmo padrão (valores baixos aumentam o risco de fraude), enquanto valores altos de **V4 e V11** aumentam o risco.
- Como as variáveis são anonimizadas, o SHAP mostra *quais* componentes e em *qual direção* pesam na decisão, mas não permite atribuir um significado de negócio a elas.

## 5. O que mudei em relação ao que a Expert fez

- **Balanceamento dos dados com SMOTE.** Gerei exemplos sintéticos da classe fraude no conjunto de treino (apenas nele, após a divisão treino/teste), em vez de treinar diretamente sobre a base desbalanceada.
- **Teste de hiperparâmetros com validação cruzada.** Em vez de usar hiperparâmetros fixos, apliquei `GridSearchCV` com validação cruzada estratificada em pipelines (`StandardScaler` + modelo) para os três algoritmos, selecionando pelo recall da classe Fraude.

## 6. Limitações e próximos passos

- **SMOTE dentro da validação cruzada.** Para métricas de validação mais realistas, o SMOTE deve ficar dentro do pipeline (`imblearn.pipeline.Pipeline`), de modo que só os dados de treino de cada divisão sejam sintetizados.
- **Avaliação final do modelo otimizado no teste.** O teste foi reservado para a avaliação final; reportar recall, precisão e F1 do Random Forest otimizado no limiar de 0,3, sobre as 148 fraudes originais, fecha a comparação com a linha de base da seção 3.1.
- **Escolha do limiar.** O limiar de 0,3 foi definido a priori. Escolhê-lo a partir da curva Precisão-Recall (ou de um custo estimado por tipo de erro) o tornaria mais bem fundamentado.
- **Grades de hiperparâmetros pequenas.** O Random Forest testou só 2 combinações; há espaço para explorar mais.
- **Padronização antes da divisão.** O `StandardScaler` foi ajustado na base inteira antes do `train_test_split`; ajustá-lo só no treino evita vazamento de informação.

## Como executar

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost shap matplotlib
jupyter notebook detector_fraudes.ipynb
```

A base é carregada diretamente de `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`.
