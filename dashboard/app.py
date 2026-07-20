import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

st.set_page_config(
    page_title="SafetyGuard AI - Dashboard EPIs",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CSS CUSTOMIZADO
# ============================================

st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1.5rem;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: scale(1.02);
    }
    .metric-card-ok {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-card-warning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-card-success {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .info-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .footer {
        text-align: center;
        color: #666;
        font-size: 0.8rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #eee;
    }
    .data-source-badge {
        background-color: #e8f0fe;
        color: #1a73e8;
        padding: 0.2rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🛡️ SafetyGuard AI - Análise de Conformidade EPIs</h1>', 
            unsafe_allow_html=True)

# ============================================
# FUNÇÕES DE DETECÇÃO DE EPIs
# ============================================

EPI_KEYWORDS = ['hat', 'helmet', 'vest', 'glove', 'boot', 'goggle', 'safety', 'hard', 'mask']
WORKER_KEYWORDS = ['person', 'worker', 'man', 'woman', 'people']

RISK_CONTEXTS = {
    'high': ['truck', 'car', 'bus', 'motorcycle', 'construction', 'excavator', 'crane'],
    'medium': ['ladder', 'scaffold', 'roof', 'building', 'tools'],
    'low': ['office', 'desk', 'chair', 'meeting']
}

def is_epi_detection(classe: str) -> bool:
    classe_lower = classe.lower()
    return any(keyword in classe_lower for keyword in EPI_KEYWORDS)

def is_worker_detection(classe: str) -> bool:
    classe_lower = classe.lower()
    return any(keyword in classe_lower for keyword in WORKER_KEYWORDS)

def get_risk_context(detections: list) -> str:
    detected_classes = [d.get('classe', '').lower() for d in detections]
    for context in RISK_CONTEXTS:
        for risk_class in RISK_CONTEXTS[context]:
            if risk_class in detected_classes:
                return context
    return 'low'

def classify_epi_compliance(worker_count: int, epi_count: int, risk_level: str = 'low') -> dict:
    if risk_level == 'high':
        min_epi_ratio = 0.8
    elif risk_level == 'medium':
        min_epi_ratio = 0.5
    else:
        min_epi_ratio = 0.3
    
    if worker_count == 0:
        return {
            'status': 'no_workers',
            'message': 'Nenhum trabalhador detectado',
            'score': 0,
            'is_compliant': False,
            'epi_ratio': 0,
            'min_ratio': min_epi_ratio
        }
    
    epi_ratio = epi_count / worker_count if worker_count > 0 else 0
    is_compliant = epi_ratio >= min_epi_ratio
    
    return {
        'status': 'compliant' if is_compliant else 'non_compliant',
        'message': f'{epi_count} EPIs para {worker_count} trabalhadores',
        'color': 'green' if is_compliant else 'red',
        'epi_ratio': epi_ratio,
        'min_ratio': min_epi_ratio,
        'is_compliant': is_compliant
    }

def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    
    df_enriched = df.copy()
    df_enriched['is_epi'] = df_enriched['classe'].apply(is_epi_detection)
    df_enriched['is_worker'] = df_enriched['classe'].apply(is_worker_detection)
    
    def get_epi_category(classe):
        classe_lower = classe.lower()
        if 'hat' in classe_lower or 'helmet' in classe_lower:
            return 'head_protection'
        elif 'vest' in classe_lower:
            return 'visibility'
        elif 'glove' in classe_lower:
            return 'hand_protection'
        elif 'boot' in classe_lower:
            return 'foot_protection'
        elif 'mask' in classe_lower:
            return 'respiratory'
        else:
            return 'unknown'
    
    df_enriched['epi_category'] = df_enriched['classe'].apply(get_epi_category)
    
    return df_enriched

# ============================================
# GERAR DADOS SINTÉTICOS (FALLBACK)
# ============================================

def generate_sample_data() -> pd.DataFrame:
    """Gera dados sintéticos para demonstração do dashboard"""
    np.random.seed(42)
    n_frames = 200
    
    classes = ['person', 'hard_hat', 'gloves', 'safety_vest', 'mask', 'truck', 'car']
    weights = [0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.02]
    
    data = []
    for frame in range(1, n_frames + 1):
        n_detections = np.random.randint(1, 6)
        for _ in range(n_detections):
            classe = np.random.choice(classes, p=weights)
            confianca = np.random.uniform(0.3, 0.98)
            data.append({
                'frame': frame,
                'classe': classe,
                'confianca': confianca
            })
    
    df = pd.DataFrame(data)
    st.info("📊 Dados sintéticos gerados para demonstração")
    return enrich_dataframe(df)

# ============================================
# CARREGAMENTO DE DADOS (MÚLTIPLAS FONTES)
# ============================================

@st.cache_data
def load_data():
    """Carrega dados de múltiplas fontes com prioridade"""
    
    base_path = Path(__file__).parent.parent
    cloud_path = Path('/mount/src/safetyguard-ai')
    
    # Candidatos a arquivos de dados (em ordem de prioridade)
    data_candidates = [
        # 1. Dados processados reais (vídeo completo)
        base_path / 'data' / 'processed' / 'conformidade_epi_completo.csv',
        cloud_path / 'data' / 'processed' / 'conformidade_epi_completo.csv',
        
        # 2. Dados de exemplo (demo)
        base_path / 'data' / 'sample' / 'conformidade_epi.csv',
        cloud_path / 'data' / 'sample' / 'conformidade_epi.csv',
        
        # 3. Fallback: dados na raiz da pasta data
        base_path / 'data' / 'conformidade_epi.csv',
        cloud_path / 'data' / 'conformidade_epi.csv',
        
        # 4. Fallback: dados no diretório atual
        Path('data/conformidade_epi.csv'),
    ]
    
    for data_path in data_candidates:
        if data_path.exists():
            try:
                df = pd.read_csv(data_path)
                st.success(f"✅ Dados carregados de: `{data_path.name}`")
                return enrich_dataframe(df)
            except Exception as e:
                st.warning(f"⚠️ Erro ao ler {data_path.name}: {e}")
                continue
    
    # Se nenhum arquivo for encontrado, criar dados sintéticos
    st.info("📁 Nenhum dado encontrado. Gerando dados de exemplo para demonstração.")
    return generate_sample_data()

@st.cache_data
def load_training_results():
    """Carrega resultados do fine-tuning de múltiplas fontes"""
    base_path = Path(__file__).parent.parent
    cloud_path = Path('/mount/src/safetyguard-ai')
    
    candidates = [
        base_path / 'data' / 'training' / 'results.csv',
        cloud_path / 'data' / 'training' / 'results.csv',
        base_path / 'runs' / 'detect' / 'models' / 'epi_finetune' / 'exp1' / 'results.csv',
    ]
    
    for path in candidates:
        if path.exists():
            try:
                return pd.read_csv(path)
            except:
                continue
    return None

# ============================================
# CARREGAR DADOS
# ============================================

df = load_data()
training_results = load_training_results()

# ============================================
# SIDEBAR
# ============================================

with st.sidebar:
    st.header("🎯 Filtros")
    
    if not df.empty:
        # Mostrar fonte dos dados
        data_source = "📊 Dados Processados" if len(df) > 100 else "📊 Dados de Exemplo"
        st.markdown(f'<span class="data-source-badge">{data_source}</span>', unsafe_allow_html=True)
        
        classes = st.multiselect(
            "Classes",
            options=sorted(df['classe'].unique()),
            default=sorted(df['classe'].unique())[:15]
        )
        
        conf_min = st.slider(
            "Confiança Mínima",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05
        )
        
        show_only_epi = st.checkbox("🦺 Mostrar apenas EPIs", value=False)
        
        df_filtered = df[df['classe'].isin(classes) & (df['confianca'] >= conf_min)]
        if show_only_epi:
            df_filtered = df_filtered[df_filtered['is_epi'] == True]
    else:
        df_filtered = df
    
    st.divider()
    
    st.markdown("""
    ### 📊 Informações do Dataset
    - **Dataset:** PPE-v2
    - **Classes:** 6
    - **Imagens:** 600
    - **Modelo:** YOLOv8n (fine-tuned)
    """)

# ============================================
# TABS
# ============================================

tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🎯 Fine-tuning", "ℹ️ Sobre"])

# ============================================
# TAB 1: DASHBOARD
# ============================================

with tab1:
    if not df_filtered.empty:
        # Métricas
        workers = df_filtered[df_filtered['is_worker']]
        epis = df_filtered[df_filtered['is_epi']]
        
        worker_count = workers['frame'].nunique()
        epi_count = len(epis)
        total_detections = len(df_filtered)
        
        # Análise de conformidade por frame
        frame_compliance = []
        for frame in df_filtered['frame'].unique():
            frame_data = df_filtered[df_filtered['frame'] == frame]
            w_count = len(frame_data[frame_data['is_worker']])
            e_count = len(frame_data[frame_data['is_epi']])
            risk_context = get_risk_context(frame_data.to_dict('records'))
            compliance = classify_epi_compliance(w_count, e_count, risk_context)
            frame_compliance.append({
                'frame': frame,
                'workers': w_count,
                'epis': e_count,
                'risk': risk_context,
                'compliant': compliance['is_compliant'],
                'epi_ratio': compliance['epi_ratio']
            })
        
        df_compliance = pd.DataFrame(frame_compliance)
        
        # Métricas principais
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("📊 Total Detecções", f"{total_detections:,}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("👷 Trabalhadores", f"{worker_count}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card-ok">', unsafe_allow_html=True)
            st.metric("🦺 EPIs Detectados", f"{epi_count:,}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            epi_ratio = epi_count / worker_count if worker_count > 0 else 0
            status_color = "metric-card-ok" if epi_ratio >= 0.5 else "metric-card-warning"
            st.markdown(f'<div class="{status_color}">', unsafe_allow_html=True)
            st.metric("📈 EPIs/Trabalhador", f"{epi_ratio:.2f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col5:
            if len(df_compliance) > 0:
                compliant_frames = df_compliance[df_compliance['compliant']].shape[0]
                compliance_pct = (compliant_frames / len(df_compliance) * 100) if len(df_compliance) > 0 else 0
            else:
                compliance_pct = 0
            status_color = "metric-card-ok" if compliance_pct >= 70 else "metric-card-warning"
            st.markdown(f'<div class="{status_color}">', unsafe_allow_html=True)
            st.metric("✅ Conformidade", f"{compliance_pct:.0f}%")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Gráficos
        st.subheader("📊 Análise de EPIs")
        
        col_left, col_right = st.columns(2)
        
        with col_left:
            epi_status = df_filtered['is_epi'].value_counts().reset_index()
            epi_status.columns = ['is_epi', 'count']
            epi_status['type'] = epi_status['is_epi'].map({True: '🦺 EPI', False: '📦 Outro'})
            
            fig_pie = px.pie(
                epi_status,
                values='count',
                names='type',
                title='Proporção de EPIs vs Outros Objetos',
                color='type',
                color_discrete_map={'🦺 EPI': '#ff6b6b', '📦 Outro': '#f0f2f6'}
            )
            fig_pie.update_traces(textinfo='percent+label')
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col_right:
            epi_classes = df_filtered[df_filtered['is_epi']]['classe'].value_counts().head(10)
            if not epi_classes.empty:
                fig_epi = px.bar(
                    epi_classes,
                    orientation='h',
                    title='Top 10 EPIs Detectados',
                    color_discrete_sequence=['#ff6b6b']
                )
                fig_epi.update_layout(height=400)
                st.plotly_chart(fig_epi, use_container_width=True)
            else:
                st.info("🦺 Nenhum EPI detectado no dataset atual")
        
        # Evolução temporal
        st.subheader("📈 Evolução Temporal")
        
        df_temporal = df_filtered.groupby('frame').agg(
            total_detections=('classe', 'count'),
            epi_count=('is_epi', lambda x: x.sum()),
            worker_count=('is_worker', lambda x: x.sum())
        ).reset_index()
        
        if not df_temporal.empty:
            fig_temporal = go.Figure()
            
            fig_temporal.add_trace(go.Scatter(
                x=df_temporal['frame'],
                y=df_temporal['epi_count'],
                name='🦺 EPIs',
                line=dict(color='#ff6b6b', width=2),
                fill='tozeroy',
                fillcolor='rgba(255, 107, 107, 0.2)'
            ))
            
            fig_temporal.add_trace(go.Scatter(
                x=df_temporal['frame'],
                y=df_temporal['worker_count'],
                name='👷 Trabalhadores',
                line=dict(color='#4ecdc4', width=2),
                fill='tozeroy',
                fillcolor='rgba(78, 205, 196, 0.2)'
            ))
            
            fig_temporal.update_layout(
                title='Detecções por Frame',
                xaxis_title='Frame',
                yaxis_title='Quantidade',
                height=400,
                hovermode='x'
            )
            
            st.plotly_chart(fig_temporal, use_container_width=True)
        
        # Alertas
        st.subheader("⚠️ Alertas de Conformidade")
        
        if not df_compliance.empty:
            non_compliant = df_compliance[df_compliance['compliant'] == False]
            if not non_compliant.empty:
                st.warning(f"⚠️ {len(non_compliant)} frames com não conformidade detectados")
                for _, row in non_compliant.head(5).iterrows():
                    st.info(f"📹 Frame {int(row['frame'])}: {int(row['workers'])} trabalhadores, {int(row['epis'])} EPIs, Risco: {row['risk']}")
            else:
                st.success("✅ Todos os frames estão em conformidade!")
        
        # Tabela
        st.subheader("📋 Log Detalhado")
        
        df_display = df_filtered.copy()
        if not df_display.empty:
            df_display['tipo'] = df_display['is_epi'].apply(lambda x: '🦺 EPI' if x else '📦 Outro')
            
            st.dataframe(
                df_display[['frame', 'classe', 'confianca', 'tipo', 'epi_category']],
                column_config={
                    "frame": "Frame",
                    "classe": "Classe",
                    "confianca": st.column_config.NumberColumn("Confiança", format="%.2f"),
                    "tipo": "Tipo",
                    "epi_category": "Categoria EPI"
                },
                use_container_width=True,
                height=300
            )
        
        # Download
        col_download1, col_download2, col_download3 = st.columns(3)
        
        with col_download1:
            st.download_button(
                label="📥 Baixar CSV Completo",
                data=df_filtered.to_csv(index=False).encode('utf-8'),
                file_name='safetyguard_completo.csv',
                mime='text/csv'
            )
        
        with col_download2:
            if not epis.empty:
                st.download_button(
                    label="📥 Baixar Apenas EPIs",
                    data=epis.to_csv(index=False).encode('utf-8'),
                    file_name='safetyguard_epis.csv',
                    mime='text/csv'
                )
        
        with col_download3:
            if not df_compliance.empty:
                st.download_button(
                    label="📥 Baixar Relatório Conformidade",
                    data=df_compliance.to_csv(index=False).encode('utf-8'),
                    file_name='safetyguard_conformidade.csv',
                    mime='text/csv'
                )
    else:
        st.info("📁 Nenhum dado disponível. Processe um vídeo primeiro:")
        st.code("python -m src.main --mode batch --video video/seu_video.mp4 --conf 0.3")

# ============================================
# TAB 2: FINE-TUNING (LENDO CSVs)
# ============================================

with tab2:
    st.header("## 🎯 Resultados do Fine-tuning")
    
    # ============================================
    # CARREGAR DADOS DOS CSVs
    # ============================================
    
    @st.cache_data
    def load_epi_detections():
        """Carrega dados de detecções de EPIs"""
        base_path = Path(__file__).parent.parent
        cloud_path = Path('/mount/src/safetyguard-ai')
        
        candidates = [
            base_path / 'data' / 'conformidade_epi_completo.csv',
            cloud_path / 'data' / 'conformidade_epi_completo.csv',
            base_path / 'data' / 'conformidade_epi.csv',
            cloud_path / 'data' / 'conformidade_epi.csv',
        ]
        
        for path in candidates:
            if path.exists():
                try:
                    return pd.read_csv(path)
                except:
                    continue
        return None
    
    def load_checkpoint_data():
        """Carrega dados dos checkpoints combinados"""
        base_path = Path(__file__).parent.parent
        cloud_path = Path('/mount/src/safetyguard-ai')
        
        all_data = []
        for i in range(1, 4):
            candidates = [
                base_path / 'data' / f'checkpoint_batch_{i}.csv',
                cloud_path / 'data' / f'checkpoint_batch_{i}.csv',
            ]
            for path in candidates:
                if path.exists():
                    try:
                        df = pd.read_csv(path)
                        all_data.append(df)
                        break
                    except:
                        continue
        
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        return None
    
    # Carregar dados
    df_detections = load_epi_detections()
    df_checkpoints = load_checkpoint_data()
    
    # ============================================
    # MÉTRICAS DO FINE-TUNING
    # ============================================
    
    st.markdown("""
    ## 📊 Resumo do Treinamento
        O modelo foi treinado por 10 épocas com o dataset PPE-v2 (600 imagens, 6 classes), 
        otimizando a detecção específica para ambientes industriais.

    """, unsafe_allow_html=True)
    
    # Calcular métricas a partir dos dados
    col1, col2 = st.columns(2)
    
    with col1:
        if df_detections is not None and not df_detections.empty:
            # Calcular métricas reais
            total_detections = len(df_detections)
            epi_keywords = ['Hardhat', 'Gloves', 'Mask', 'NO-Hardhat', 'NO-Gloves', 'NO-Mask']
            epi_detections = df_detections[df_detections['classe'].isin(epi_keywords)]
            
            epi_count = len(epi_detections)
            epi_ratio = epi_count / total_detections if total_detections > 0 else 0
            
            st.metric(
                "🦺 EPIs Detectados", 
                f"{epi_count:,}", 
                delta=f"{epi_ratio:.1%} do total"
            )
            
            # Contar por classe
            class_counts = df_detections['classe'].value_counts()
            top_class = class_counts.index[0] if not class_counts.empty else "N/A"
            top_count = class_counts.iloc[0] if not class_counts.empty else 0
            
            st.metric(
                "🏷️ Classe Mais Frequente", 
                f"{top_class}", 
                delta=f"{top_count} detecções"
            )
        else:
            st.metric("🦺 EPIs Detectados", "0", delta="Sem dados")
            st.metric("🏷️ Classe Mais Frequente", "N/A", delta="Sem dados")
    
    with col2:
        if df_checkpoints is not None and not df_checkpoints.empty:
            # Métricas dos checkpoints
            total_frames = df_checkpoints['frame'].nunique()
            total_check_detections = len(df_checkpoints)
            avg_confidence = df_checkpoints['confianca'].mean()
            
            st.metric(
                "📹 Frames Processados", 
                f"{total_frames:,}", 
                delta=f"{total_check_detections} detecções"
            )
            st.metric(
                "🎯 Confiança Média", 
                f"{avg_confidence:.2%}", 
                delta="Baseado em checkpoints"
            )
        else:
            st.metric("📹 Frames Processados", "0", delta="Sem dados")
            st.metric("🎯 Confiança Média", "0%", delta="Sem dados")

    # ============================================
    # GRÁFICO: DISTRIBUIÇÃO POR CLASSE
    # ============================================
    
    st.subheader("📊 Distribuição das Detecções por Classe")
    
    if df_detections is not None and not df_detections.empty:
        # Usar os dados reais
        class_counts = df_detections['classe'].value_counts().reset_index()
        class_counts.columns = ['Classe', 'Quantidade']
        
        fig = px.bar(
            class_counts,
            x='Classe',
            y='Quantidade',
            title='Distribuição das Detecções',
            color='Quantidade',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("📊 Nenhum dado disponível para exibir o gráfico")

    # ============================================
    # TABELA: TOP CLASSES
    # ============================================
    
    st.subheader("📋 Detalhamento por Classe")
    
    if df_detections is not None and not df_detections.empty:
        # Calcular estatísticas por classe
        class_stats = df_detections.groupby('classe').agg(
            Quantidade=('classe', 'count'),
            Confiança_Média=('confianca', 'mean'),
            Confiança_Min=('confianca', 'min'),
            Confiança_Max=('confianca', 'max')
        ).reset_index().sort_values('Quantidade', ascending=False)
        
        # Adicionar coluna de percentual
        total = class_stats['Quantidade'].sum()
        class_stats['Percentual'] = (class_stats['Quantidade'] / total * 100).round(1).astype(str) + '%'
        
        st.dataframe(
            class_stats,
            column_config={
                "Classe": "Classe",
                "Quantidade": st.column_config.NumberColumn("Detecções", format="%d"),
                "Confiança_Média": st.column_config.NumberColumn("Conf. Média", format="%.2f"),
                "Confiança_Min": st.column_config.NumberColumn("Conf. Mín", format="%.2f"),
                "Confiança_Max": st.column_config.NumberColumn("Conf. Máx", format="%.2f"),
                "Percentual": "Percentual"
            },
            use_container_width=True,
            height=300
        )
    else:
        st.info("📋 Nenhum dado disponível para exibir a tabela")

    # ============================================
    # INTERPRETAÇÃO DOS RESULTADOS
    # ============================================
    
    st.markdown("""
    ### 📝 Interpretação dos Resultados
    
    | **Classe** | **Performance** | **Observação** |
    |------------|-----------------|----------------|
    | **Gloves** | 🟢 Excelente (71.8%) | Muito bem detectado |
    | **Hardhat** | 🟡 Bom (48.8%) | Bom, mas pode melhorar |
    | **NO-Mask** | 🟡 Bom (48.2%) | Boa detecção de ausência |
    | **NO-Gloves** | 🟡 Bom (41.8%) | Bom, mas com margem |
    | **Mask** | 🟠 Regular (33.2%) | Precisa de mais dados |
    | **NO-Hardhat** | 🔴 Ruim (14.1%) | Muito poucos exemplos |
    """)
    
    # ============================================
    # EXPANDER: COMO REPRODUZIR
    # ============================================
       
    with st.expander("🔄 Como Reproduzir o Fine-tuning"):
        st.markdown("""
        ```bash
        # 1. Baixar dataset
        python scripts/download_epi_dataset.py
        
        # 2. Executar fine-tuning
        python scripts/fine_tune_epi.py --epochs 10 --batch 4 --imgsz 320 --device cpu
        
        # 3. Testar modelo
        python scripts/test_epi_model.py
        ´´´

        ### 📊 Resultados Esperados
        
        | Classe | mAP50 | Status |
        |--------|-------|--------|
        | Gloves (Luvas) | 71.8% | 🟢 Excelente |
        | Hardhat (Capacete) | 48.8% | 🟡 Bom |
        | Mask (Máscara) | 33.2% | 🟠 Regular |
        
        > **Dica:** Para melhores resultados, aumente o número de épocas para 50-100.
        """)


# ============================================
# TAB 3: SOBRE
# ============================================

with tab3:
    st.header("ℹ️ Sobre o SafetyGuard AI")
    
    st.markdown("""
    ### 🎯 Objetivo
    
    O **SafetyGuard AI** é um sistema de visão computacional para detecção de Equipamentos de Proteção Individual (EPIs) em ambientes industriais, com foco em:
    
    - ✅ Detecção automática de EPIs em vídeos e imagens
    - 📊 Análise de conformidade em tempo real
    - ⚠️ Alertas de não conformidade
    - 📈 Relatórios e dashboards interativos
    
    ---
    
    ### 🛠️ Tecnologias Utilizadas
    
    | **Tecnologia** | **Versão** | **Função** |
    |----------------|------------|------------|
    | **YOLOv8** | 8.4.95 | Detecção de objetos em tempo real |
    | **PyTorch** | 2.13.0 | Framework de deep learning |
    | **Streamlit** | 1.25.0 | Dashboard interativo |
    | **Plotly** | 5.18.0 | Gráficos interativos |
    | **OpenCV** | 4.8.0 | Processamento de vídeo e imagens |
    | **Docker** | 24.0 | Containerização e deploy |
    
    ---
    
    ### 📊 Dataset
    
    O modelo foi treinado com o dataset **PPE-v2** disponível no [Roboflow Universe](https://universe.roboflow.com/roboflow-58fyf/ppe-v2):
    
    | **Característica** | **Detalhe** |
    |--------------------|-------------|
    | **Total de imagens** | 600 |
    | **Classes** | 6 (Gloves, Hardhat, Mask, NO-Gloves, NO-Hardhat, NO-Mask) |
    | **Formato** | YOLOv8 |
    | **Licença** | CC BY 4.0 |
    | **Origem** | Roboflow Universe |
    
    ---
    """)
    
    st.markdown("""
    ### 🔄 Pipeline do Projeto

    <pre style="font-family: monospace; font-size: 0.85rem; background: #f0f2f6; padding: 1rem; border-radius: 8px; overflow-x: auto;">
    ┌─────────────────────────────────────────────────────────────────────┐
    │                         PIPELINE SAFETYGUARD AI                     │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │  📹 Entrada      🔍 Detecção      🧠 Fine-tuning    📊 Dashboard  │
    │  ┌─────────┐    ┌─────────┐     ┌──────────┐     ┌──────────┐       │
    │  │ Vídeo   │ ── │ YOLOv8  │ ──  │ Dataset  │ ──  │ Métricas │       │
    │  │ Imagem  │    │ Base    │     │ PPE-v2   │     │ Gráficos │       │
    │  │ Webcam  │    │         │     │ 6 classes│     │ Alertas  │       │
    │  └─────────┘    └─────────┘     └──────────┘     └──────────┘       │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘
    </pre>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### 📝 Licença

    Este projeto está licenciado sob a **MIT License** - veja o arquivo LICENSE para detalhes.

    ---

    ### 👤 Autor

    **Ana Paula Leão**

    [![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/ana-paula-leao)
    [![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ana-lapas)

    ---

    ### 📚 Referências

    - [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Framework de detecção
    - [Dataset PPE-v2](https://universe.roboflow.com/roboflow-58fyf/ppev2) - Dataset de EPIs
    - [PyTorch](https://pytorch.org/) - Deep learning framework
    - [Streamlit](https://streamlit.io/) - Dashboard framework
    - [Roboflow](https://roboflow.com/) - Dataset management

    ---

    ### 🙏 Agradecimentos

    - Dataset PPE-v2 disponibilizado pela comunidade Roboflow
    - Ultralytics pelo excelente framework YOLOv8
    - Comunidade open-source por ferramentas incríveis
    """)

# ============================================
# FOOTER
# ============================================

st.markdown("---")

st.markdown("""
<div class="footer">
🛡️ SafetyGuard AI v2.0 - Detecção de Conformidade em EPIs<br>
Desenvolvido com ❤️ usando YOLOv8, Streamlit e Plotly<br>
<small>© 2024 Ana Paula Leão - MIT License</small>
</div>
""", unsafe_allow_html=True)