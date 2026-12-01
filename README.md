# Detecção de fraude em cartão de crédito

Projeto de classificação altamente desbalanceada com notebook executado, tabelas, curvas, ajuste de limiar e interpretação SHAP.

## Problema e avaliação

O objetivo é identificar transações fraudulentas. A classe positiva representa apenas 0.173% das observações (492 fraudes em 284,807 transações). Por isso, acurácia isolada pode parecer excelente mesmo quando o modelo deixa de encontrar fraudes. A comparação prioriza **recall, precisão e F1 da classe fraude**, além da AUPRC.

## Dados

O notebook lê o CSV diretamente da Base de Dados:

`https://huggingface.co/datasets/jyunyilin/credit-card-fraud-detection/resolve/main/creditcard.csv`

O arquivo `creditcard.csv` não é incluído no repositório, pois tem aproximadamente 151 MB. Ele também está bloqueado por `.gitignore`.

## Preparação

1. Separação estratificada em treino (70%), validação (15%) e teste (15%).
2. Escalonamento no pipeline da regressão logística, sem vazamento.
3. Balanceamento por pesos de classe somente no treino.
4. Escolha do limiar na validação e avaliação final uma única vez no teste.

## Comparação dos modelos

| Modelo | Precisão fraude | Recall fraude | F1 fraude | AUPRC | Limiar |
|---|---:|---:|---:|---:|---:|
| Regressão logística balanceada | 0.9062 | 0.7838 | 0.8406 | 0.7929 | 1.000000 |
| HistGradientBoosting balanceado | 0.8615 | 0.7568 | 0.8058 | 0.7781 | 0.959966 |

O modelo selecionado foi **Regressão logística balanceada**, com limiar **1.000000**, escolhido pelo maior F1 da classe fraude na validação. No teste, obteve precisão **0.9062**, recall **0.7838** e F1 **0.8406**.

![Curva Precisão-Recall](precision_recall_curve.png)

![Matriz de confusão](confusion_matrix.png)

## SHAP

A importância global por média de valor SHAP absoluto destacou principalmente: **V1, V4, V10, V14, V12**. Isso indica influência sobre as previsões do modelo, não causalidade.

![Importância SHAP](shap_importance.png)

## O que mudei em relação à abordagem da Expert

- Separei validação e teste para que o limiar não fosse escolhido no conjunto de avaliação final.
- Troquei o foco de acurácia para métricas da classe fraude e AUPRC.
- Comparei um baseline linear balanceado com um modelo não linear.
- Ajustei o limiar de decisão em vez de manter automaticamente 0,5.
- Acrescentei interpretação global com SHAP e mantive as saídas executadas no notebook.

## Arquivos

- `fraud_detection.ipynb`: análise completa, com saídas salvas.
- `precision_recall_curve.png`: curvas de precisão-recall.
- `confusion_matrix.png`: matriz de confusão do modelo escolhido.
- `shap_importance.png`: importância global SHAP.
- `requirements.txt`: dependências.

## Como executar

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook fraud_detection.ipynb
```

> A primeira leitura baixa aproximadamente 151 MB da Base de Dados.
