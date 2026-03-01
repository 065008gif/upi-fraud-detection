import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UPI Fraud Detection — ANN Lab",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

.stApp { background: #020510; color: #e2e8f0; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0f1e 0%, #050d1a 100%);
    border-right: 1px solid #1a3a5c;
}
[data-testid="stSidebar"] * { color: #94b8d4 !important; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; font-weight: 800; }

[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0d1f35 0%, #091527 100%);
    border: 1px solid #1e4976;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 0 20px rgba(30,100,200,0.15);
}
[data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 2rem !important;
    color: #38bdf8 !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.75rem !important;
    color: #64748b !important;
    text-transform: uppercase;
    letter-spacing: 2px;
}

.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    color: white !important;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 12px 32px;
    width: 100%;
    font-size: 0.9rem;
    box-shadow: 0 0 20px rgba(14,165,233,0.4);
    transition: all 0.3s;
}
.stButton > button:hover {
    box-shadow: 0 0 40px rgba(14,165,233,0.7);
    transform: translateY(-2px);
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
    margin: 0;
}
.hero-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: #475569;
    letter-spacing: 2px;
    margin-top: 8px;
}
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: #0ea5e9;
    border-bottom: 1px solid #1e4976;
    padding-bottom: 8px;
    margin: 24px 0 16px 0;
}
.layer-badge {
    display: inline-block;
    background: linear-gradient(135deg, #0f2744, #1a3a5c);
    border: 1px solid #1e4976;
    border-radius: 6px;
    padding: 6px 14px;
    margin: 4px;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #94b8d4;
}
.architecture-box {
    background: #0a1628;
    border: 1px solid #1e4976;
    border-radius: 8px;
    padding: 16px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #64748b;
    text-align: center;
    line-height: 2;
}
.warning-box {
    background: rgba(245,158,11,0.1);
    border: 1px solid #f59e0b;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.85rem;
    color: #fcd34d;
    margin: 8px 0;
}
.success-box {
    background: rgba(16,185,129,0.1);
    border: 1px solid #10b981;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.85rem;
    color: #6ee7b7;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)


# ─── SESSION STATE INIT ────────────────────────────────────────────────────────
for key in ['df', 'data_loaded', 'results']:
    if key not in st.session_state:
        st.session_state[key] = None if key != 'data_loaded' else False


# ─── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(csv_path: str, nrows: int = 50000):
    # ── Read full nrows ──────────────────────────────────────────────────────
    df = pd.read_csv(csv_path, nrows=nrows)
    df = df[df['type'].isin(['TRANSFER', 'PAYMENT'])].copy()
    df.drop('isFlaggedFraud', axis=1, errors='ignore', inplace=True)

    # ── Oversample fraud to ensure healthy fraud rate (~10%) ─────────────────
    fraud_df  = df[df['isFraud'] == 1]
    normal_df = df[df['isFraud'] == 0]

    # Target: fraud should be ~10% of final dataset
    target_fraud_count = max(len(fraud_df), int(len(normal_df) * 0.10))
    if len(fraud_df) < target_fraud_count:
        fraud_df = fraud_df.sample(n=target_fraud_count, replace=True, random_state=42)

    df = pd.concat([normal_df, fraud_df]).sample(frac=1, random_state=42).reset_index(drop=True)

    # ── Feature Engineering ──────────────────────────────────────────────────
    df['hour']                    = df['step'] % 24
    df['is_night']                = (df['hour'] < 6).astype(int)
    df['amount_ratio']            = df['amount'] / (df['oldbalanceOrg'] + 1)
    df['sender_balance_change']   = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['receiver_balance_change'] = df['newbalanceDest'] - df['oldbalanceDest']
    df['orig_balance_zero']       = (df['oldbalanceOrg'] == 0).astype(int)
    df['dest_balance_zero']       = (df['oldbalanceDest'] == 0).astype(int)
    df = pd.get_dummies(df, columns=['type'], drop_first=True)
    if 'type_TRANSFER' in df.columns:
        df['type_TRANSFER'] = df['type_TRANSFER'].astype(int)
    df.drop(['nameOrig', 'nameDest'], axis=1, errors='ignore', inplace=True)
    return df


def preprocess(df):
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    X = df.drop('isFraud', axis=1)
    y = df['isFraud']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test, X.columns.tolist()


def plotly_dark_layout():
    return dict(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Syne', color='#94b8d4'),
    )


# ─── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ UPI Fraud ANN Lab")
    st.markdown('<div class="section-header">Dataset</div>', unsafe_allow_html=True)
    csv_path = st.text_input(
        "CSV File Path",
        value="PS_20174392719_1491204439457_log.csv",
        help="Paste the full path to your CSV dataset file"
    )

    st.markdown('<div class="section-header">ANN Architecture</div>', unsafe_allow_html=True)
    hidden_layers = st.slider("Hidden Layers", 1, 6, 3)

    neurons_per_layer = []
    default_neurons = [128, 64, 32, 16, 8, 4]
    for i in range(hidden_layers):
        n = st.slider(
            f"Layer {i+1} — Neurons", 8, 512,
            default_neurons[i] if i < len(default_neurons) else 16,
            step=8, key=f"neurons_{i}"
        )
        neurons_per_layer.append(n)

    activation    = st.selectbox("Activation Function", ['relu','tanh','sigmoid','elu','selu'], index=0)
    use_batchnorm = st.checkbox("Batch Normalization", value=True)
    dropout_rate  = st.slider("Dropout Rate", 0.0, 0.6, 0.3, step=0.05)

    st.markdown('<div class="section-header">Training Config</div>', unsafe_allow_html=True)
    optimizer     = st.selectbox("Optimizer", ['adam','rmsprop','sgd','adamax'], index=0)
    learning_rate = st.select_slider(
        "Learning Rate",
        options=[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1],
        value=0.001
    )
    epochs     = st.slider("Epochs", 5, 100, 20, step=5)
    batch_size = st.select_slider("Batch Size", options=[32,64,128,256,512], value=256)

    st.markdown('<div class="section-header">Class Imbalance</div>', unsafe_allow_html=True)
    class_weight_ratio = st.slider(
        "Fraud Class Weight", 1, 100, 10,
        help="Penalty multiplier for missing fraud transactions"
    )

    st.markdown("---")
    train_btn = st.button("⚡ TRAIN MODEL", use_container_width=True)


# ─── HERO ──────────────────────────────────────────────────────────────────────
st.markdown('<p class="hero-title">UPI Fraud Detection</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">ARTIFICIAL NEURAL NETWORK &nbsp;·&nbsp; HYPERPARAMETER LAB &nbsp;·&nbsp; IMBALANCED CLASSIFICATION</p>',
    unsafe_allow_html=True
)
st.markdown("")

# ─── TABS ──────────────────────────────────────────────────────────────────────
tab_eda, tab_arch, tab_train, tab_results = st.tabs(
    ["📊 Data Explorer", "🧠 Architecture", "⚡ Train & Monitor", "📈 Results & Metrics"]
)


# ════════════════════════════════════════════════════════════
# TAB 1 — DATA EXPLORER
# ════════════════════════════════════════════════════════════
with tab_eda:
    st.markdown("#### Load & Explore Your Dataset")
    st.info("📂 Loads up to **50,000 rows** with fraud oversampling to ~10% for balanced training.")

    if st.button("🔍 Load & Explore Data", key="load_btn"):
        try:
            with st.spinner("Loading dataset..."):
                df = load_data(csv_path, nrows=50000)
            st.session_state['df'] = df
            st.session_state['data_loaded'] = True
        except FileNotFoundError:
            st.error(
                f"❌ File not found: `{csv_path}`\n\n"
                "**Tip:** Use the full absolute path, e.g.:\n"
                "`C:/Users/YourName/Downloads/PS_20174392719_1491204439457_log.csv`"
            )
            st.stop()
        except Exception as e:
            st.error(f"❌ Error loading file: {e}")
            st.stop()

    if st.session_state['data_loaded']:
        df = st.session_state['df']
        fraud_count  = int(df['isFraud'].sum())
        normal_count = len(df) - fraud_count
        fraud_pct    = fraud_count / len(df) * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Transactions", f"{len(df):,}")
        c2.metric("Fraud Cases",        f"{fraud_count:,}", f"{fraud_pct:.2f}% of total")
        c3.metric("Normal Cases",       f"{normal_count:,}")
        c4.metric("Features",           f"{df.shape[1]-1}")

        st.markdown("---")
        col_a, col_b = st.columns(2)

        with col_a:
            fig_pie = go.Figure(data=[go.Pie(
                labels=['Normal', 'Fraud'],
                values=[normal_count, fraud_count],
                hole=0.6,
                marker=dict(colors=['#1e4976','#ef4444'], line=dict(color='#020510',width=3)),
                textfont=dict(family='Space Mono', size=13)
            )])
            fig_pie.update_layout(
                **plotly_dark_layout(),
                title=dict(text='Class Distribution', font=dict(family='Syne',size=18,color='#e2e8f0')),
                legend=dict(font=dict(family='Space Mono')),
                annotations=[dict(text=f'{fraud_pct:.1f}%<br>Fraud', x=0.5, y=0.5,
                                   font=dict(size=16,family='Space Mono',color='#ef4444'), showarrow=False)]
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_b:
            fig_box = px.box(
                df, x='isFraud', y='amount', color='isFraud',
                labels={'isFraud':'Is Fraud','amount':'Amount (₹)'},
                title='Transaction Amount Distribution',
                color_discrete_map={0:'#1e4976', 1:'#ef4444'}
            )
            fig_box.update_layout(
                **plotly_dark_layout(),
                title=dict(font=dict(family='Syne',size=18,color='#e2e8f0')),
                showlegend=False,
                xaxis=dict(gridcolor='#1e4976', tickvals=[0,1], ticktext=['Normal','Fraud']),
                yaxis=dict(gridcolor='#0d1f35')
            )
            st.plotly_chart(fig_box, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            hourly = df.groupby(['hour','isFraud']).size().reset_index(name='count')
            fig_hour = px.bar(
                hourly[hourly['isFraud']==1], x='hour', y='count',
                title='Fraud Count by Hour of Day',
                color='count', color_continuous_scale='Blues'
            )
            fig_hour.update_layout(
                **plotly_dark_layout(),
                title=dict(font=dict(family='Syne',size=18,color='#e2e8f0')),
                xaxis=dict(gridcolor='#1e4976',title='Hour of Day'),
                yaxis=dict(gridcolor='#0d1f35',title='Fraud Transactions'),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_hour, use_container_width=True)

        with col_d:
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()[:12]
            corr = df[numeric_cols].corr()
            fig_hm = px.imshow(
                corr, color_continuous_scale='RdBu_r',
                title='Feature Correlation Matrix', aspect='auto', zmin=-1, zmax=1
            )
            fig_hm.update_layout(
                **plotly_dark_layout(),
                title=dict(font=dict(family='Syne',size=18,color='#e2e8f0'))
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        st.markdown("##### Sample Data (first 100 rows)")
        st.dataframe(df.head(100).style.format(precision=2), use_container_width=True, height=280)

    else:
        st.markdown(
            '<div class="warning-box">👆 Click <b>Load & Explore Data</b> above to begin.<br>'
            'Make sure your CSV file path in the sidebar is correct.</div>',
            unsafe_allow_html=True
        )


# ════════════════════════════════════════════════════════════
# TAB 2 — ARCHITECTURE
# ════════════════════════════════════════════════════════════
with tab_arch:
    st.markdown("#### ANN Architecture Preview")
    st.caption("Updates live as you adjust sidebar hyperparameters.")

    layers_info = [('INPUT', '~13 features')]
    for i, n in enumerate(neurons_per_layer[:hidden_layers]):
        layers_info.append((f'DENSE Layer {i+1}', f'{n} neurons · {activation.upper()}'))
        if use_batchnorm:
            layers_info.append(('BATCH NORM', ''))
        if dropout_rate > 0:
            layers_info.append((f'DROPOUT', f'{dropout_rate}'))
    layers_info.append(('OUTPUT', '1 neuron · sigmoid'))

    badges = []
    for name, detail in layers_info:
        label = f"{name}  [{detail}]" if detail else name
        badges.append(f"<span class='layer-badge'>{label}</span>")

    st.markdown('<div class="architecture-box">', unsafe_allow_html=True)
    st.markdown("  ↓  ".join(badges), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig_depth = go.Figure(go.Bar(
            x=[f"L{i+1}" for i in range(hidden_layers)],
            y=neurons_per_layer[:hidden_layers],
            marker=dict(
                color=neurons_per_layer[:hidden_layers],
                colorscale='Viridis',
                line=dict(color='#020510', width=2)
            ),
            text=neurons_per_layer[:hidden_layers],
            textposition='outside',
            textfont=dict(family='Space Mono', color='#94b8d4')
        ))
        fig_depth.update_layout(
            **plotly_dark_layout(),
            title=dict(text='Neurons per Layer', font=dict(family='Syne',size=18,color='#e2e8f0')),
            xaxis=dict(gridcolor='#0d1f35'),
            yaxis=dict(gridcolor='#0d1f35',title='Neurons'),
            height=360
        )
        st.plotly_chart(fig_depth, use_container_width=True)

    with col2:
        st.markdown("##### Hyperparameter Summary")
        params = {
            "Hidden Layers":    hidden_layers,
            "Activation":       activation.upper(),
            "Optimizer":        optimizer.upper(),
            "Learning Rate":    learning_rate,
            "Batch Size":       batch_size,
            "Epochs":           epochs,
            "Dropout Rate":     dropout_rate,
            "Batch Norm":       "✅ Yes" if use_batchnorm else "❌ No",
            "Class Weight":     f"Normal=1 : Fraud={class_weight_ratio}",
        }
        for k, v in params.items():
            ca, cb = st.columns([1.5, 1])
            ca.markdown(f"<span style='color:#64748b;font-size:0.8rem;font-family:Space Mono'>{k}</span>", unsafe_allow_html=True)
            cb.markdown(f"<span style='color:#38bdf8;font-size:0.85rem;font-family:Space Mono;font-weight:700'>{v}</span>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# TAB 3 — TRAIN & MONITOR
# ════════════════════════════════════════════════════════════
with tab_train:
    st.markdown("#### Train Your ANN Model")

    if not st.session_state['data_loaded']:
        st.markdown(
            '<div class="warning-box">⚠️ Load your dataset first in the <b>📊 Data Explorer</b> tab.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="success-box">✅ Dataset loaded. Configure hyperparameters in the sidebar, then press <b>⚡ TRAIN MODEL</b>.</div>',
            unsafe_allow_html=True
        )

        if train_btn:
            df = st.session_state['df']

            with st.spinner("🔧 Preprocessing..."):
                X_train, X_test, y_train, y_test, feature_names = preprocess(df)

            st.success(f"Train: **{len(X_train):,}** samples | Test: **{len(X_test):,}** samples | Fraud in test: **{y_test.mean()*100:.2f}%**")

            import tensorflow as tf
            from tensorflow import keras
            tf.random.set_seed(42)

            # Build model
            n_in = X_train.shape[1]
            model = keras.Sequential()
            model.add(keras.layers.Input(shape=(n_in,)))
            for i, n_units in enumerate(neurons_per_layer[:hidden_layers]):
                model.add(keras.layers.Dense(
                    n_units, activation=activation,
                    kernel_initializer='he_normal' if activation not in ['sigmoid','tanh'] else 'glorot_uniform'
                ))
                if use_batchnorm:
                    model.add(keras.layers.BatchNormalization())
                if dropout_rate > 0:
                    model.add(keras.layers.Dropout(dropout_rate))
            model.add(keras.layers.Dense(1, activation='sigmoid'))

            optims = {
                'adam':    keras.optimizers.Adam(learning_rate),
                'sgd':     keras.optimizers.SGD(learning_rate),
                'rmsprop': keras.optimizers.RMSprop(learning_rate),
                'adamax':  keras.optimizers.Adamax(learning_rate),
            }
            model.compile(
                optimizer=optims[optimizer],
                loss='binary_crossentropy',
                metrics=['accuracy',
                         keras.metrics.Precision(name='precision'),
                         keras.metrics.Recall(name='recall'),
                         keras.metrics.AUC(name='auc')]
            )

            progress_bar = st.progress(0, text="Starting training...")
            status_text  = st.empty()
            chart_area   = st.empty()

            train_loss_hist, val_loss_hist  = [], []
            train_acc_hist,  val_acc_hist   = [], []

            cw = {0: 1, 1: class_weight_ratio}
            for epoch in range(epochs):
                h = model.fit(
                    X_train, y_train,
                    validation_split=0.15,
                    epochs=1, batch_size=batch_size,
                    class_weight=cw, verbose=0
                )
                train_loss_hist.append(h.history['loss'][0])
                val_loss_hist.append(h.history['val_loss'][0])
                train_acc_hist.append(h.history['accuracy'][0])
                val_acc_hist.append(h.history['val_accuracy'][0])

                pct = int((epoch+1)/epochs*100)
                progress_bar.progress(pct, text=f"Epoch {epoch+1}/{epochs}")
                status_text.markdown(
                    f"`Epoch {epoch+1}/{epochs}` — "
                    f"Loss: `{train_loss_hist[-1]:.4f}` | "
                    f"Val Loss: `{val_loss_hist[-1]:.4f}` | "
                    f"Acc: `{train_acc_hist[-1]*100:.1f}%` | "
                    f"Val Acc: `{val_acc_hist[-1]*100:.1f}%`"
                )

                if (epoch+1) % max(1, epochs//10) == 0 or epoch == epochs-1:
                    ep_range = list(range(1, epoch+2))
                    fig_live = make_subplots(rows=1, cols=2, subplot_titles=['Loss','Accuracy'])
                    fig_live.add_trace(go.Scatter(x=ep_range, y=train_loss_hist, name='Train Loss',
                                                   line=dict(color='#38bdf8',width=2)), row=1, col=1)
                    fig_live.add_trace(go.Scatter(x=ep_range, y=val_loss_hist, name='Val Loss',
                                                   line=dict(color='#ef4444',width=2,dash='dot')), row=1, col=1)
                    fig_live.add_trace(go.Scatter(x=ep_range, y=train_acc_hist, name='Train Acc',
                                                   line=dict(color='#38bdf8',width=2), showlegend=False), row=1, col=2)
                    fig_live.add_trace(go.Scatter(x=ep_range, y=val_acc_hist, name='Val Acc',
                                                   line=dict(color='#10b981',width=2,dash='dot'), showlegend=False), row=1, col=2)
                    fig_live.update_layout(
                        **plotly_dark_layout(),
                        legend=dict(font=dict(family='Space Mono',size=11)),
                        height=300
                    )
                    chart_area.plotly_chart(fig_live, use_container_width=True)

            progress_bar.progress(100, text="✅ Training complete!")

            # Evaluate
            from sklearn.metrics import (accuracy_score, confusion_matrix,
                                          classification_report, roc_auc_score,
                                          roc_curve, precision_recall_curve)
            y_prob = model.predict(X_test, verbose=0).flatten()
            y_pred = (y_prob >= 0.5).astype(int)

            st.session_state['results'] = {
                'history': {
                    'loss': train_loss_hist, 'val_loss': val_loss_hist,
                    'accuracy': train_acc_hist, 'val_accuracy': val_acc_hist
                },
                'acc':    accuracy_score(y_test, y_pred),
                'cm':     confusion_matrix(y_test, y_pred),
                'report': classification_report(y_test, y_pred, output_dict=True),
                'auc':    roc_auc_score(y_test, y_prob),
                'fpr':    roc_curve(y_test, y_prob)[0],
                'tpr':    roc_curve(y_test, y_prob)[1],
                'prec_c': precision_recall_curve(y_test, y_prob)[0],
                'rec_c':  precision_recall_curve(y_test, y_prob)[1],
                'y_prob': y_prob,
                'y_pred': y_pred,
                'y_test': y_test.values
            }

            st.markdown(
                '<div class="success-box">🎉 Done! Go to <b>📈 Results & Metrics</b> to see the full evaluation.</div>',
                unsafe_allow_html=True
            )


# ════════════════════════════════════════════════════════════
# TAB 4 — RESULTS
# ════════════════════════════════════════════════════════════
with tab_results:
    st.markdown("#### Model Evaluation & Metrics")

    if not st.session_state['results']:
        st.markdown(
            '<div class="warning-box">⚠️ No results yet. Train your model in the <b>⚡ Train & Monitor</b> tab.</div>',
            unsafe_allow_html=True
        )
    else:
        res    = st.session_state['results']
        report = res['report']

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("Accuracy",        f"{res['acc']*100:.2f}%")
        c2.metric("ROC-AUC",         f"{res['auc']:.4f}")
        c3.metric("Fraud Precision", f"{report['1']['precision']*100:.1f}%")
        c4.metric("Fraud Recall",    f"{report['1']['recall']*100:.1f}%")
        c5.metric("Fraud F1",        f"{report['1']['f1-score']*100:.1f}%")

        st.markdown("---")
        col_a, col_b = st.columns(2)

        with col_a:
            cm = res['cm']
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm, x=['Normal','Fraud'], y=['Normal','Fraud'],
                colorscale=[[0,'#020510'],[0.5,'#1e4976'],[1,'#38bdf8']],
                showscale=False,
                text=[[str(v) for v in row] for row in cm],
                texttemplate='<b>%{text}</b>',
                textfont=dict(size=26, family='Space Mono')
            ))
            fig_cm.update_layout(
                **plotly_dark_layout(),
                title=dict(text='Confusion Matrix', font=dict(family='Syne',size=18,color='#e2e8f0')),
                xaxis=dict(title='Predicted', gridcolor='#0d1f35'),
                yaxis=dict(title='Actual', gridcolor='#0d1f35', autorange='reversed'),
                height=380
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_b:
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(
                x=res['fpr'], y=res['tpr'],
                name=f"AUC = {res['auc']:.4f}",
                fill='tozeroy', fillcolor='rgba(56,189,248,0.08)',
                line=dict(color='#38bdf8', width=3)
            ))
            fig_roc.add_trace(go.Scatter(
                x=[0,1], y=[0,1], name='Random',
                line=dict(color='#475569', dash='dot', width=1.5)
            ))
            fig_roc.update_layout(
                **plotly_dark_layout(),
                title=dict(text='ROC Curve', font=dict(family='Syne',size=18,color='#e2e8f0')),
                xaxis=dict(title='False Positive Rate', gridcolor='#0d1f35'),
                yaxis=dict(title='True Positive Rate', gridcolor='#0d1f35'),
                legend=dict(font=dict(family='Space Mono')),
                height=380
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            h = res['history']
            ep = list(range(1, len(h['loss'])+1))
            fig_cv = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                    subplot_titles=['Loss','Accuracy'], vertical_spacing=0.1)
            fig_cv.add_trace(go.Scatter(x=ep, y=h['loss'],         name='Train Loss', line=dict(color='#38bdf8',width=2)), row=1,col=1)
            fig_cv.add_trace(go.Scatter(x=ep, y=h['val_loss'],     name='Val Loss',   line=dict(color='#ef4444',width=2,dash='dot')), row=1,col=1)
            fig_cv.add_trace(go.Scatter(x=ep, y=h['accuracy'],     name='Train Acc',  line=dict(color='#38bdf8',width=2), showlegend=False), row=2,col=1)
            fig_cv.add_trace(go.Scatter(x=ep, y=h['val_accuracy'], name='Val Acc',    line=dict(color='#10b981',width=2,dash='dot'), showlegend=False), row=2,col=1)
            fig_cv.update_layout(
                **plotly_dark_layout(),
                title=dict(text='Training History', font=dict(family='Syne',size=18,color='#e2e8f0')),
                legend=dict(font=dict(family='Space Mono',size=11)),
                height=420
            )
            st.plotly_chart(fig_cv, use_container_width=True)

        with col_d:
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(
                x=res['rec_c'], y=res['prec_c'],
                fill='tozeroy', fillcolor='rgba(99,102,241,0.08)',
                line=dict(color='#818cf8',width=3), name='PR Curve'
            ))
            fig_pr.update_layout(
                **plotly_dark_layout(),
                title=dict(text='Precision-Recall Curve', font=dict(family='Syne',size=18,color='#e2e8f0')),
                xaxis=dict(title='Recall', gridcolor='#0d1f35'),
                yaxis=dict(title='Precision', gridcolor='#0d1f35'),
                height=420
            )
            st.plotly_chart(fig_pr, use_container_width=True)

        # Probability Distribution
        st.markdown("##### Fraud Probability Score Distribution")
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=res['y_prob'][res['y_test']==0], name='Normal',
            nbinsx=60, opacity=0.7,
            marker=dict(color='#1e4976', line=dict(color='#020510',width=1))
        ))
        fig_hist.add_trace(go.Histogram(
            x=res['y_prob'][res['y_test']==1], name='Fraud',
            nbinsx=60, opacity=0.7,
            marker=dict(color='#ef4444', line=dict(color='#020510',width=1))
        ))
        fig_hist.update_layout(
            **plotly_dark_layout(),
            barmode='overlay',
            xaxis=dict(title='Predicted Probability of Fraud', gridcolor='#0d1f35'),
            yaxis=dict(title='Count', gridcolor='#0d1f35'),
            legend=dict(font=dict(family='Space Mono')),
            height=280
        )
        fig_hist.add_vline(
            x=0.5, line=dict(color='#f59e0b',dash='dash',width=2),
            annotation_text="Threshold = 0.5",
            annotation_font=dict(family='Space Mono',color='#f59e0b')
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Classification Report Table
        st.markdown("##### Full Classification Report")
        cr_data = {
            'Class':     ['Normal (0)', 'Fraud (1)', 'Macro Avg', 'Weighted Avg'],
            'Precision': [f"{report['0']['precision']:.4f}", f"{report['1']['precision']:.4f}",
                          f"{report['macro avg']['precision']:.4f}", f"{report['weighted avg']['precision']:.4f}"],
            'Recall':    [f"{report['0']['recall']:.4f}", f"{report['1']['recall']:.4f}",
                          f"{report['macro avg']['recall']:.4f}", f"{report['weighted avg']['recall']:.4f}"],
            'F1-Score':  [f"{report['0']['f1-score']:.4f}", f"{report['1']['f1-score']:.4f}",
                          f"{report['macro avg']['f1-score']:.4f}", f"{report['weighted avg']['f1-score']:.4f}"],
            'Support':   [str(int(report['0']['support'])), str(int(report['1']['support'])), '—', '—'],
        }
        st.dataframe(pd.DataFrame(cr_data), use_container_width=True, hide_index=True)


# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center;font-family:Space Mono;font-size:0.7rem;color:#334155;">'
    'UPI Fraud Detection · ANN Hyperparameter Lab · Streamlit + TensorFlow + Plotly'
    '</p>',
    unsafe_allow_html=True
)