import re
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer 
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# %% [2] CARGA E ALINHAMENTO DOS DATASETS
p = Path('.')
df18 = pd.read_csv('df_2018_clean.csv')
df25 = pd.read_csv('df_2025_clean.csv')

# Normalização das colunas (padrão PEP 8 /snake_case)
df18.columns = df18.columns.str.strip().str.lower().str.replace(' ', '_')
df25.columns = df25.columns.str.strip().str.lower().str.replace(' ', '_')

cols18, cols25 = set(df18.columns), set(df25.columns)
only18 = sorted(list(cols18 - cols25))
only25 = sorted(list(cols25 - cols18))
comum = sorted(list(cols18 & cols25))
uniao = sorted(list(cols18 | cols25))

# Adiciona colunas faltantes de forma limpa
for c in uniao:
    if c not in df18.columns: df18[c] = pd.NA
    if c not in df25.columns: df25[c] = pd.NA

# Força conversão para numérico se mais de 60% dos dados forem válidos
for c in comum:
    valid_data = df18[c].dropna()
    if len(valid_data) > 0 and (pd.to_numeric(valid_data, errors='coerce').notna().sum() / len(valid_data)) >= 0.6:
        df18[c] = pd.to_numeric(df18[c], errors='coerce')
        df25[c] = pd.to_numeric(df25[c], errors='coerce')

# Reordena e salva em formato CSV verdadeiro
df18, df25 = df18[uniao], df25[uniao]
df18.to_csv('df18_aligned.csv', index=False)
df25.to_csv('df25_aligned.csv', index=False)

# %% [3] PREPARAÇÃO DOS DADOS PARA MODELAGEM
features = [
    'km', 
    'velocidade(km/h)', 
    'bitola(mm)', 
    'variação_bitola(mm)',
    'super_elevação(mm)', 
    'empeno_base_curta(mm)', 
    'empeno_base_longa(mm)',
    'torção_base_curta(mm)', 
    'torção_base_longa(mm)', 
    'flecha(mm)',
    'alinhamento(mm)', 
    'temperatura(ºc)', 
    'direção_curva'
]

X_train, y_train = df18[features].copy(), df18['target_condicao']
X_test, y_test = df25[features].copy(), df25['target_condicao']

# %% [4] CONSTRUÇÃO E TREINAMENTO DO PIPELINE
numerical_features = [f for f in features if f != 'direção_curva']
categorical_features = ['direção_curva']

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numerical_features),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical_features)
])

rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', rf)
])

# Treinamento temporal (Estuda em 2018)
model.fit(X_train, y_train)

# Salvamento seguro do artefato
joblib.dump(model, 'model.pkl')
print("✅ Modelo treinado e salvo com sucesso em 'model.pkl'!")

# %% [5] AVALIAÇÃO INDEPENDENTE (TESTE EM 2025)
y_pred = model.predict(X_test)

print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report (Teste 2025):\n", classification_report(y_test, y_pred))

# Gráfico 1: Matriz de Confusão
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Matriz de Confusão: Treino 2018 -> Teste 2025')
plt.xlabel('Previsão do Modelo')
plt.ylabel('Alvo Real (Campo)')  
plt.show()

# Gráfico 2: Correlação de Features (Corrigido para evitar quebra)
plt.figure(figsize=(10, 8))
sns.heatmap(df25[numerical_features].corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Matriz de Correlação das Variáveis Numéricas (2025)')
plt.tight_layout()
plt.show()