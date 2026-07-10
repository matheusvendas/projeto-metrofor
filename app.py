import streamlit as st
import pandas as pd
import joblib
import unicodedata
from io import BytesIO
from matplotlib import pyplot as plt

# --- CONFIGURAÇÃO DO PANDAS PARA EVITAR O ERRO DE STYLER ---
# Aumenta o limite máximo de células que podem ser coloridas simultaneamente
pd.set_option("styler.render.max_elements", 1500000)

# --- 1. CONFIGURAÇÕES INICIAIS E ESTILIZAÇÃO ---
st.set_page_config(page_title="Metrofor ML", layout="wide", page_icon="🚆")

def highlight_critical(row):
    """Aplica cores nas linhas da tabela baseada na previsão do modelo"""
    val = str(row['Previsão_Futura']).lower()
    if 'crit' in val:
        return ['background-color: #fee2e2; color: #991b1b'] * len(row)  # Vermelho suave
    elif 'aten' in val:
        return ['background-color: #fef3c7; color: #92400e'] * len(row)  # Amarelo suave
    return [''] * len(row)

# --- 2. CARREGAMENTO DO MODELO ---
@st.cache_resource
def load_metrofor_model():
    try:
        return joblib.load('model.pkl')
    except:
        with st.expander("⚙️ Carregar modelo manualmente (Recuperação)", expanded=False):
            uploaded = st.file_uploader("Faça upload de um modelo treinado (.pkl)", type=["pkl"])
        if uploaded:
            return joblib.load(uploaded)
        return None

model = load_metrofor_model()

# Mapeamento de nomes de colunas do CSV para o formato exigido pelo modelo
column_map = {
    'KM': 'km', 'Velocidade(Km/h)': 'velocidade(km/h)', 'Bitola(mm)': 'bitola(mm)',
    'Variação Bitola(mm)': 'variação_bitola(mm)', 'Super Elevação(mm)': 'super_elevação(mm)',
    'Empeno Base Curta(mm)': 'empeno_base_curta(mm)', 'Empeno Base Longa(mm)': 'empeno_base_longa(mm)',
    'Torção Base Curta(mm)': 'torção_base_curta(mm)', 'Torção Base Longa(mm)': 'torção_base_longa(mm)',
    'Flecha(mm)': 'flecha(mm)', 'Alinhamento(mm)': 'alinhamento(mm)',
    'Temperatura(ºC)': 'temperatura(ºc)', 'Direção curva': 'direção_curva'
}

# --- 3. INTERFACE PRINCIPAL ---
st.title("🚆 Metrofor: Sistema de Predição de Manutenção")
st.markdown("Analise o estado atual da via para prever a condição de segurança no horizonte de 7 anos.")

# Criação das Abas
tab1, tab2 = st.tabs(["⌨️ Entrada Manual", "📊 Processamento em Lote (CSV)"])

# --- ABA 1: MANUSEIO MANUAL ---
with tab1:
    st.subheader("Inserir Medições Individuais")
    
    with st.form("form_manual"):
        c1, c2, c3 = st.columns(3)
        with c1:
            km = st.number_input('KM', value=12.0)
            vel = st.number_input('Velocidade(Km/h)', value=40.0)
            bit = st.number_input('Bitola(mm)', value=1435.0)
            var_bit = st.number_input('Variação Bitola(mm)', value=2.0)
        with c2:
            sup_elev = st.number_input('Super Elevação(mm)', value=67.0)
            emp_bc = st.number_input('Empeno Base Curta(mm)', value=1.7)
            emp_bl = st.number_input('Empeno Base Longa(mm)', value=1.8)
            tor_bc = st.number_input('Torção Base Curta(mm)', value=5.20)
        with c3:
            tor_bl = st.number_input('Torção Base Longa(mm)', value=0.0)
            fle = st.number_input('Flecha(mm)', value=4.0)
            ali = st.number_input('Alinhamento(mm)', value=1.7)
            tem = st.number_input('Temperatura(ºC)', value=39.0)
            dir_curva = st.selectbox('Direção curva', ['Tangente', 'Esquerda', 'Direita'])
        
        btn_manual = st.form_submit_button("Calcular Predição Futura")

    if btn_manual:
        if model:
            # Prepara o dado no formato que o modelo espera
            data = pd.DataFrame([{
                'km': km, 'velocidade(km/h)': vel, 'bitola(mm)': bit, 'variação_bitola(mm)': var_bit,
                'super_elevação(mm)': sup_elev, 'empeno_base_curta(mm)': emp_bc, 'empeno_base_longa(mm)': emp_bl,
                'torção_base_curta(mm)': tor_bc, 'torção_base_longa(mm)': tor_bl, 'flecha(mm)': fle,
                'alinhamento(mm)': ali, 'temperatura(ºc)': tem, 'direção_curva': dir_curva
            }])
            
            pred = model.predict(data)[0]
            
            # Exibe o resultado de forma visual e chamativa
            colors = {'critico': '#dc2626', 'atencao': '#f59e0b', 'conforme': '#16a34a'}
            st.markdown(f"""
                <div style="background-color:{colors.get(pred.lower(), '#666')}; padding:25px; border-radius:12px; text-align:center; color:white; margin-bottom:20px">
                    <h2 style="margin:0; font-weight:bold">Condição Prevista: {pred.upper()}</h2>
                    <p style="margin:5px 0 0 0; opacity:0.9">Baseado no modelo de regressão geométrica do Metrofor</p>
                </div>
            """, unsafe_allow_html=True)

            probs = model.predict_proba(data)[0] 
            classes = model.classes_

            prob_df = pd.DataFrame({
                'Condição': classes,
                'Confiança (%)': [p * 100 for p in probs]
            })

            st.write("### 📈 Probabilidade por Categoria")
            st.bar_chart(prob_df.set_index('Condição'))
        else:
            st.error("Erro: Modelo não carregado. Certifique-se de que o ficheiro 'model.pkl' está no mesmo diretório.")


# --- ABA 2: SUBIR CSV (LOTE) ---
with tab2:
    st.subheader("Carregar Ficheiro de Inspeção")
    st.info("O ficheiro CSV deve conter as colunas de medição bruta recolhidas em campo (KM, Bitola, etc).")
    
    batch_file = st.file_uploader("Selecione o ficheiro de medição (.csv)", type=["csv"])
    
    if batch_file:
        df_batch = pd.read_csv(batch_file, encoding='utf-8', sep=',')
        
        # 1. Correção crucial: Forçar as colunas de Empeno e Torção a virarem números
        # Caso o arquivo novo venha com o formato "object" (texto) por causa de sujeiras
        colunas_sujas = [
            'Empeno Base Curta(mm)', 'Empeno Base Longa(mm)', 
            'Torção Base Curta(mm)', 'Torção Base Longa(mm)'
        ]
        for col in colunas_sujas:
            if col in df_batch.columns:
                df_batch[col] = df_batch[col].astype(str).str.replace(',', '.').str.strip()
                df_batch[col] = pd.to_numeric(df_batch[col], errors='coerce')
        
        # 2. Copia e renomeia as colunas usando o dicionário mapeador
        df_mapped = df_batch.rename(columns=column_map)
        
        # Colunas e ordem exatas que o modelo exige
        features_modelo = [
            'km', 'velocidade(km/h)', 'bitola(mm)', 'variação_bitola(mm)',
            'super_elevação(mm)', 'empeno_base_curta(mm)', 'empeno_base_longa(mm)',
            'torção_base_curta(mm)', 'torção_base_longa(mm)', 'flecha(mm)',
            'alinhamento(mm)', 'temperatura(ºc)', 'direção_curva'
        ]
        
        # Verifica se todas as colunas necessárias estão presentes
        missing_features = [f for f in features_modelo if f not in df_mapped.columns]
        
        if missing_features:
            st.error(f"Erro: O ficheiro enviado não possui todas as colunas necessárias. Colunas em falta: {missing_features}")
        else:
            # Filtra apenas as colunas necessárias para o modelo
            df_clean = df_mapped[features_modelo].copy()
            
            if model:
                try:
                    # Roda as predições em lote
                    df_batch['Previsão_Futura'] = model.predict(df_clean)
                    
                    # Calcula as probabilidades de confiança de cada classe
                    prob_cols = model.predict_proba(df_clean)
                    for i, class_name in enumerate(model.classes_):
                        df_batch[f'Confiança_{class_name}'] = [f"{p*100:.1f}%" for p in prob_cols[:, i]]
                    
                    st.write("### ⚙️ Painel de Monitorização")
                    
                    # FILTRO: Permite que o operador filtre o que quer analisar na hora
                    opcoes_filtro = st.multiselect(
                        "Filtrar exibição por gravidade:",
                        options=list(df_batch['Previsão_Futura'].unique()),
                        default=list(df_batch['Previsão_Futura'].unique())
                    )
                    
                    df_filtrado = df_batch[df_batch['Previsão_Futura'].isin(opcoes_filtro)]
                    
                    # Exibe o número de trechos encontrados divididos em 4 cartões de métricas
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total de Trechos", len(df_filtrado))
                    c2.metric("Conforme (Seguros)", len(df_filtrado[df_filtrado['Previsão_Futura'].str.lower() == 'conforme']))
                    c3.metric("Atenção (Prevenção)", len(df_filtrado[df_filtrado['Previsão_Futura'].str.lower() == 'atencao']))
                    c4.metric("Críticos (Urgentes)", len(df_filtrado[df_filtrado['Previsão_Futura'].str.lower() == 'critico']))

                    # --- NOVO GRÁFICO DE DISTRIBUIÇÃO DAS PREVISÕES ---
                    st.write("#### 📊 Distribuição das Previsões no Lote")
                    contagem_previsoes = df_filtrado['Previsão_Futura'].value_counts()
                    st.bar_chart(contagem_previsoes)

                    # --- REORDENAÇÃO DAS COLUNAS PARA DESTAQUE IMEDIATO ---
                    # Coloca a previsão e os graus de confiança como as primeiras colunas da tabela
                    colunas_prioritarias = ['Previsão_Futura'] + [f'Confiança_{c}' for c in model.classes_]
                    outras_colunas = [c for c in df_filtrado.columns if c not in colunas_prioritarias]
                    df_exibir_ordenado = df_filtrado[colunas_prioritarias + outras_colunas]

                    # Exibe a tabela estilizada e colorida com segurança
                    st.write("#### 📋 Relatório Detalhado de Trechos (Previsões nas primeiras colunas)")
                    st.dataframe(
                        df_exibir_ordenado.style.apply(highlight_critical, axis=1), 
                        use_container_width=True
                    )
                    
                    # Botão para download do relatório pronto para a equipa de manutenção de campo
                    csv_data = df_batch.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Baixar Relatório Gerencial (CSV)", csv_data, "relatorio_manutencao_metrofor.csv", "text/csv")
                    
                except Exception as e:
                    st.error(f"Erro no processamento interno do modelo. Detalhe: {e}")


# --- EXPANDER: IMPORTÂNCIA DE VARIÁVEIS ---
with st.container():
    if model is not None and hasattr(model, 'named_steps'):
        numerical_features = [
            'km', 'velocidade(km/h)', 'bitola(mm)', 'variação_bitola(mm)',
            'super_elevação(mm)', 'empeno_base_curta(mm)', 'empeno_base_longa(mm)',
            'torção_base_curta(mm)', 'torção_base_longa(mm)', 'flecha(mm)',
            'alinhamento(mm)', 'temperatura(ºc)'
        ]

        try:
            nomes_categoricos = list(
                model.named_steps['preprocessor']
                .transformers_[1][1]
                .named_steps['onehot']
                .get_feature_names_out(['direção_curva'])
            )

            todas_features = numerical_features + nomes_categoricos
            importancias = model.named_steps['classifier'].feature_importances_

            df_importancia = pd.DataFrame({
                'Feature': todas_features,
                'Importância': importancias
            }).sort_values(by='Importância', ascending=True)

            with st.expander("🔍 Visualizar Importância das Variáveis (Gini Importance)", expanded=False):
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.barh(df_importancia['Feature'], df_importancia['Importância'], color='steelblue')
                ax.set_xlabel('Importância Relativa')
                ax.set_title('Quais parâmetros físicos mais influenciam o desgaste da via?')
                ax.grid(axis='x', linestyle='--', alpha=0.5)

                for index, value in enumerate(df_importancia['Importância']):
                    ax.text(value, index, f' {value:.1%}', va='center', fontsize=9)
                
                plt.tight_layout()
                st.pyplot(fig)
        except Exception as e:
            pass