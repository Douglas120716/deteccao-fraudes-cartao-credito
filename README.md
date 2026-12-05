# Detecção de Fraudes em Cartões de Crédito

Projeto de Machine Learning desenvolvido em Python para identificar transações potencialmente fraudulentas em uma base altamente desbalanceada.

## Problema

A fraude é uma classe rara no conjunto de dados. Nesse cenário, a acurácia isolada pode ser enganosa: um classificador que prevê todas as transações como normais pode acertar quase tudo e, mesmo assim, não detectar fraudes. Por isso, a análise prioriza **recall, precisão e F1 da classe de fraude**, além de Average Precision e ROC-AUC.

## Dados

O notebook lê o conjunto diretamente da URL indicada no desafio:

https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

O CSV não deve ser enviado ao repositório. As colunas `V1` a `V28` são variáveis transformadas por PCA; `Time` e `Amount` descrevem o momento e o valor da transação; `Class` indica a classe (0 = normal, 1 = fraude).

## O que foi implementado

1. Carregamento dos dados com pandas e exploração inicial.
2. Verificação de valores ausentes e proporção das classes.
3. Criação de `LogAmount` usando `numpy.log1p`.
4. Separação treino/teste com `stratify`, preservando a proporção da classe minoritária.
5. Comparação entre Regressão Logística com pesos de classe, Random Forest balanceado e XGBoost com `scale_pos_weight`.
6. Relatórios de classificação, matrizes de confusão, curva ROC e curva Precision-Recall.
7. Teste de limiares de decisão, incluindo 0,30, usando uma validação separada para apoiar a escolha.
8. `Pipeline` e `GridSearchCV` com seleção pelo recall.
9. Importância de variáveis e explicações SHAP globais e individuais.

O pré-processamento é ajustado dentro de um `Pipeline` para reduzir o risco de vazamento de dados entre treino e teste.

## Resultados

**Execute o notebook no Google Colab e preencha esta seção com os valores reais exibidos na tabela de comparação.** Não foram incluídas métricas fictícias: os resultados dependem da execução completa do notebook.

Registre, no mínimo, para cada modelo:
- Recall da classe de fraude;
- Precisão da classe de fraude;
- F1 da classe de fraude;
- ROC-AUC e Average Precision.

Explique qual modelo atende melhor ao objetivo escolhido e qual é o compromisso entre fraudes detectadas e falsos alertas.

## Limiar e SHAP

O notebook compara o limiar padrão de 0,50 com 0,30 e outros valores. Um limiar menor pode aumentar o recall, mas também pode aumentar falsos positivos. A decisão deve considerar o custo de cada tipo de erro.

Os gráficos SHAP mostram como as variáveis contribuem para as previsões do modelo XGBoost. Essas contribuições explicam o comportamento do modelo, mas não demonstram causalidade.

## Diferenças e escolhas metodológicas

- Incluí uma divisão de validação dentro do treino para selecionar um limiar sem usar o conjunto de teste para essa escolha.
- Usei `Pipeline` e `GridSearchCV` com validação cruzada para manter o pré-processamento dentro do processo de treinamento.
- Acrescentei Average Precision e curva Precision-Recall, importantes para avaliar classes raras.
- Mantive a grade de hiperparâmetros pequena para uma primeira execução no Colab; ela pode ser ampliada.
- Usei uma amostra do teste para gerar os gráficos SHAP e reduzir o tempo de execução.

## Como executar

1. Abra https://colab.research.google.com/.
2. Selecione **Arquivo > Fazer upload de notebook** e envie `deteccao-fraudes-cartao-credito.ipynb`, ou abra o notebook depois de enviá-lo ao GitHub.
3. Execute as células em ordem, do início ao fim.
4. Aguarde o treinamento e a geração dos gráficos.
5. Salve o notebook com as saídas visíveis: **Arquivo > Salvar** ou **Salvar uma cópia no GitHub**.
6. Atualize a seção de resultados deste README com as métricas reais.

## Limitações e próximos passos

- Comparar undersampling e oversampling dentro de uma validação correta.
- Ajustar o Random Forest por busca de hiperparâmetros e limiar.
- Ampliar a busca do `GridSearchCV` e testar outras estratégias de validação.
- Avaliar em dados mais recentes e monitorar mudanças no padrão de fraude.
- Considerar o custo operacional de falsos positivos e falsos negativos antes de escolher um limiar para uso real.

## Tecnologias

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, XGBoost e SHAP.
