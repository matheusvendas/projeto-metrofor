# Metrofor ML

Sistema de previsão de manutenção para a via férrea com interface web em Streamlit e modelo de Machine Learning para classificar a condição da via em categorias de risco.

## Objetivo

O projeto permite:
- analisar uma medição individual da via e prever sua condição futura;
- processar arquivos CSV em lote para avaliar vários trechos simultaneamente;
- treinar e salvar um modelo preditivo a partir de dados históricos.

## Estrutura do projeto

- [app.py](app.py): aplicação Streamlit com interface manual e processamento em lote.
- [model.py](model.py): script de treinamento do modelo, alinhamento dos dados e avaliação.
- [func.py](func.py): função auxiliar para destacar linhas na tabela com base na previsão.
- [model.pkl](model.pkl): artefato treinado do modelo salvo para uso na aplicação.
- [requirements.txt](requirements.txt): dependências do projeto.
- [df_2018_clean.csv](df_2018_clean.csv) e [df_2025_clean.csv](df_2025_clean.csv): bases utilizadas para treino e teste.
- [df18_aligned.csv](df18_aligned.csv) e [df25_aligned.csv](df25_aligned.csv): versões alinhadas dos datasets.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## Requisitos

Certifique-se de ter o Python instalado e, em seguida, instale as dependências:

```bash
pip install -r requirements.txt
```

## Como executar a aplicação

1. Ative o ambiente virtual (se estiver usando um):

```bash
venv\Scripts\activate
```

2. Execute a aplicação Streamlit:

```bash
streamlit run app.py
```

3. Abra o endereço local exibido no terminal no navegador.

## Como treinar o modelo

Para treinar o modelo a partir dos arquivos CSV:

```bash
python model.py
```

Esse script:
- carrega e alinha os datasets;
- prepara as features para treinamento;
- cria um pipeline com pré-processamento e Random Forest;
- salva o modelo em [model.pkl](model.pkl);
- exibe métricas de avaliação.

## Formato esperado para entrada em lote

A aba de processamento em lote aceita arquivos CSV contendo colunas como:

- KM
- Velocidade(Km/h)
- Bitola(mm)
- Variação Bitola(mm)
- Super Elevação(mm)
- Empeno Base Curta(mm)
- Empeno Base Longa(mm)
- Torção Base Curta(mm)
- Torção Base Longa(mm)
- Flecha(mm)
- Alinhamento(mm)
- Temperatura(ºC)
- Direção curva

Os valores de direção curva podem ser:
- Tangente
- Esquerda
- Direita

## Observações

- Se o arquivo [model.pkl](model.pkl) não estiver presente, a aplicação pode solicitar o upload manual de um modelo treinado no formato `.pkl`.
- O modelo foi construído com um pipeline que combina pré-processamento numérico e categórico, além de um classificador Random Forest.
