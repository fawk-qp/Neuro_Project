import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

try:
    from analytics import EEGInterpreter, EEGRhythmAnalyzer, generate_synthetic_eeg
    ANALYTICS_AVAILABLE = True
except ImportError:
    ANALYTICS_AVAILABLE = False

CSV_SOURCE = "CSV dataset"
SYNTHETIC_SOURCE = "Synthetic EEG sandbox"
DEMO_QUERY_PARAM = "demo"
DEMO_QUERY_VALUE = "1"
LOCAL_DATASET = "mental-state.csv"
MODEL_FEATURE_COUNT = 989
CLASSIFICATION_DISABLED_MESSAGE = (
    "Classification is disabled in the synthetic sandbox: the trained model "
    "expects 989 engineered features derived from the CSV dataset, and raw "
    "synthetic EEG channels are never sent to the classifier. Use the CSV "
    "dataset source to run state classification."
)

st.set_page_config(
    page_title="EEG Analysis: Mental State Classification",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; }
    [data-testid="stAppViewContainer"] { background-color: #FFFFFF !important; }
    .main .block-container { background-color: #FFFFFF !important; padding-top: 1.5rem; }

    .kaggle-title { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 2.2rem; font-weight: 700; color: #1A1A1A; letter-spacing: -0.02em; margin-bottom: 0.2rem; }
    .kaggle-subtitle { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 1rem; color: #666666; margin-bottom: 1.5rem; }
    .kaggle-section { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 1.3rem; font-weight: 600; color: #1A1A1A; margin-top: 1.5rem; margin-bottom: 0.75rem; padding-bottom: 0.4rem; border-bottom: 1px solid #E0E0E0; }
    .kaggle-caption { font-size: 0.8rem; color: #888888; margin-top: 0.25rem; }
    .metric-card { background: #FFFFFF; border: 1px solid #E0E0E0; border-radius: 8px; padding: 1.25rem; transition: box-shadow 0.2s ease; }
    .metric-card:hover { box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
    .metric-value { font-size: 1.7rem; font-weight: 700; color: #1A1A1A; line-height: 1.2; }
    .metric-label { font-size: 0.75rem; color: #888888; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.25rem; font-weight: 600; }

    .badge { display: inline-block; padding: 0.35rem 0.75rem; border-radius: 9999px; font-size: 0.8rem; font-weight: 600; }
    .badge-focus { background: #E8F4FD; color: #0066CC; }
    .badge-normal { background: #E6F7ED; color: #0D7A3E; }
    .badge-fatigue { background: #FDEBEB; color: #C41E3A; }
    .badge-neutral { background: #F0F0F0; color: #555555; }

    .info-block { background: #F8F9FA; border-left: 4px solid #20BEFF; padding: 1rem 1.25rem; border-radius: 0 6px 6px 0; margin: 1rem 0; color: #333; }
    .info-block-fatigue { border-left-color: #C41E3A; background: #FDF5F5; }
    .info-block-focus { border-left-color: #0066CC; background: #F0F7FF; }
    .info-block-normal { border-left-color: #0D7A3E; background: #F0F9F4; }

    .stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid #E0E0E0; }
    .stTabs [data-baseweb="tab"] { padding: 0.75rem 1.25rem; font-weight: 500; color: #666; border-bottom: 2px solid transparent; }
    .stTabs [aria-selected="true"] { color: #1A1A1A !important; border-bottom: 2px solid #20BEFF !important; font-weight: 600; }

    .stButton>button { background-color: #20BEFF; color: #FFF; border: none; border-radius: 6px; padding: 0.6rem 1.5rem; font-weight: 600; }
    .stButton>button:hover { background-color: #0EA5E9; box-shadow: 0 2px 8px rgba(32,190,255,0.3); }

    [data-testid="stSidebar"] { background-color: #F8F9FA !important; border-right: 1px solid #E0E0E0; }

    /* Feature group cards */
    .feature-group { background: #F8F9FA; border: 1px solid #E0E0E0; border-radius: 6px; padding: 0.75rem 1rem; margin: 0.25rem 0; }
    .feature-group-title { font-weight: 600; color: #1A1A1A; font-size: 0.9rem; }
    .feature-group-desc { color: #666; font-size: 0.8rem; }
    .feature-list { color: #888; font-size: 0.75rem; margin-top: 0.25rem; }
</style>
""", unsafe_allow_html=True)


# ─── CACHED DATA LOADING ─────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_csv_data(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load an uploaded CSV without keeping the file object in the cache key."""
    _ = filename
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def load_local_dataset(path: str, modified_ns: int) -> pd.DataFrame:
    """Load the bundled dataset and invalidate the cache when it changes."""
    _ = modified_ns
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_synthetic_data(
    duration_s: float,
    fs: int,
    state: str,
    noise: float,
    seed: int,
) -> pd.DataFrame:
    """Build a reproducible sandbox capture through the shared generator."""
    return generate_synthetic_eeg(
        duration_s=duration_s,
        fs=fs,
        state=state,
        noise=noise,
        seed=seed,
    )


def request_prediction(api_url: str, features_list: list[float]) -> requests.Response:
    """Send engineered features to the prediction API.

    Only the CSV classification path calls this helper. Synthetic raw channels
    never reach the model.
    """
    return requests.post(
        f"{api_url}/predict",
        json={"features": features_list},
        timeout=5,
    )


# ─── HEADER ──────────────────────────────────────────────────────────────────
hc, lc = st.columns([5, 1])
with hc:
    st.markdown('<div class="kaggle-title">EEG Data Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="kaggle-subtitle">Mental state classification and spectral analysis</div>', unsafe_allow_html=True)
with lc:
    st.markdown('<div style="text-align:right; padding-top:0.5rem;"><span style="font-size:0.75rem; color:#888; font-weight:500;">ITMO Stars</span><br><span style="font-size:0.7rem; color:#AAA;">Research project</span></div>', unsafe_allow_html=True)

st.markdown("<hr style='margin:0.5rem 0 1.5rem 0; border-color:#E0E0E0;'>", unsafe_allow_html=True)

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    default_api_url = os.getenv("API_URL", "http://127.0.0.1:8000")
    api_url = st.text_input("API address:", default_api_url)
    st.markdown("---")
    st.markdown("### 📊 Analysis parameters")

    demo_requested = st.query_params.get(DEMO_QUERY_PARAM) == DEMO_QUERY_VALUE
    source_options = [CSV_SOURCE, SYNTHETIC_SOURCE]
    default_source_index = source_options.index(SYNTHETIC_SOURCE) if demo_requested else 0
    data_source = st.selectbox(
        "Data source",
        source_options,
        index=default_source_index,
        help="The sandbox generates raw EEG channels; the CSV dataset contains engineered features.",
    )
    synthetic_mode = data_source == SYNTHETIC_SOURCE

    if synthetic_mode:
        state_name = st.selectbox(
            "Mental state",
            ["Relax", "Concentration", "Fatigue"],
            index=0,
        )
        state_key = state_name.lower()
        duration_s = st.slider(
            "Duration (s)",
            min_value=2.0,
            max_value=10.0,
            value=4.0,
            step=0.5,
        )
        fs = st.number_input(
            "Sampling rate (Hz)",
            min_value=64,
            max_value=256,
            value=128,
            step=8,
        )
        noise = st.slider(
            "Noise level (RMS fraction)",
            min_value=0.0,
            max_value=0.5,
            value=0.25,
            step=0.05,
        )
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2_147_483_647,
            value=42,
            step=1,
        )
    else:
        fs = st.number_input(
            "Sampling rate (Hz):",
            min_value=1,
            max_value=2048,
            value=128,
        )

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.caption("This software is intended for research purposes. Dataset: EEG brainwave data (Bird et al., IEEE 2018).")

# ─── DATA LOADING ────────────────────────────────────────────────────────────
uploaded_file = None
if not synthetic_mode:
    uploaded_file = st.file_uploader("📁 Upload an EEG file (CSV):", type=["csv"])

df = None
if synthetic_mode:
    if ANALYTICS_AVAILABLE:
        df = load_synthetic_data(
            float(duration_s),
            int(fs),
            state_key,
            float(noise),
            int(seed),
        )
        st.success(
            f"✅ Synthetic EEG capture generated: **{df.shape[0]}** samples × "
            f"**{df.shape[1]}** columns ({state_name}, {duration_s:g} s at {int(fs)} Hz)"
        )
    else:
        st.error("❌ The analytics module is unavailable, so the synthetic sandbox cannot start.")
elif uploaded_file is not None:
    df = load_csv_data(uploaded_file.getvalue(), uploaded_file.name)
    st.success(f"✅ File loaded: **{df.shape[0]}** rows × **{df.shape[1]}** columns")
elif os.path.exists(LOCAL_DATASET):
    df = load_local_dataset(LOCAL_DATASET, int(os.path.getmtime(LOCAL_DATASET)))
    st.info(f"📂 Local dataset found: {LOCAL_DATASET} — **{df.shape[0]}** records")


# ─── FEATURE GROUPING UTILS ──────────────────────────────────────────────────
def get_feature_groups(columns: list[str]) -> dict[str, dict]:
    """Group feature columns by type and attach a description."""
    groups = {}
    for col in columns:
        if col.lower() in ['label', 'id', 'unnamed: 0']:
            continue
        parts = col.split('_')
        if len(parts) > 1 and parts[-1].isdigit():
            base = '_'.join(parts[:-1])
            idx = parts[-1]
        else:
            base = col
            idx = '0'

        if base not in groups:
            groups[base] = {'cols': [], 'indices': [], 'desc': _describe_feature(base)}
        groups[base]['cols'].append(col)
        groups[base]['indices'].append(idx)
    return groups


def _describe_feature(base: str) -> str:
    """Return a human-readable description for an engineered feature."""
    descs = {
        'lag1_mean': 'Signal mean (lag=1)',
        'lag1_mean_d_h2h1': 'Difference of means between hemispheres (h2−h1)',
        'lag1_mean_d_n2n1': 'Difference of means between zones (n2−n1)',
        'lag1_mean_q1': '1st quartile (25th percentile)',
        'lag1_mean_q2': 'Median (50th percentile)',
        'lag1_mean_q3': '3rd quartile (75th percentile)',
        'lag1_mean_d_q1q2': 'Interquartile range Q1−Q2',
        'lag1_mean_d_q1q3': 'Interquartile range Q1−Q3 (IQR)',
        'lag1_mean_d_q1q4': 'Full range Q1−Q4',
        'lag1_mean_d_q2q3': 'Interquartile range Q2−Q3',
        'lag1_std': 'Standard deviation (lag=1)',
        'lag1_min': 'Minimum value (lag=1)',
        'lag1_max': 'Maximum value (lag=1)',
    }
    return descs.get(base, f'Feature: {base}')


def fallback_clinical_report(state_name: str) -> dict:
    """Fallback report generator used when analytics.py is unavailable."""
    state_lower = str(state_name).lower()
    if 'concentration' in state_lower or 'focus' in state_lower or '1' in state_lower:
        return {
            'status_ru': 'Concentration',
            'color': 'focus',
            'summary': 'Sustained beta activity is observed. This is a state of pronounced mental effort and task solving.',
            'recommendations': [
                'This is an ideal moment for complex analytical tasks.',
                'Take a short break after 25-30 minutes to prevent overfatigue.'
            ]
        }
    elif 'fatigue' in state_lower or '2' in state_lower:
        return {
            'status_ru': 'Mental fatigue',
            'color': 'fatigue',
            'summary': 'Slowed rhythms (theta/delta) dominate. There are signs of reduced cognitive resources and exhaustion.',
            'recommendations': [
                'A 15-20 minute break is recommended.',
                'Change the activity type or perform breathing exercises.'
            ]
        }
    else:
        return {
            'status_ru': 'Relaxation / Neutral',
            'color': 'normal',
            'summary': 'Stable alpha activity. A resting state without high cognitive load.',
            'recommendations': [
                'This state is optimal for learning new information and resting.',
                'Maintain a comfortable working atmosphere.'
            ]
        }


# ─── MAIN ────────────────────────────────────────────────────────────────────
if df is not None:
    st.markdown('<div class="kaggle-section">📋 Data preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(12), width="stretch", height=280)
    st.markdown(f'<div class="kaggle-caption">First 12 of {len(df)} rows</div>', unsafe_allow_html=True)

    st.markdown("---")
    tab_vis, tab_analys, tab_rhythms = st.tabs([
        "📊 Signal distribution",
        "⚙️ State classification",
        "🧠 Spectral analysis"
    ])

    # ─── TAB 1: SIGNALS ────────────────────────────────────────────────────
    with tab_vis:
        st.markdown('<div class="kaggle-section">Dataset metrics</div>', unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        clean_channels = [c for c in numerical_cols if c.lower() not in ['label', 'id', 'unnamed: 0']]
        entity_label = "Channels" if synthetic_mode else "Features"

        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{df.shape[0]:,}</div><div class="metric-label">Total samples</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{len(clean_channels)}</div><div class="metric-label">{entity_label}</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{int(fs)}</div><div class="metric-label">Sampling rate (Hz)</div></div>', unsafe_allow_html=True)
        with m4:
            duration = len(df) / fs if fs > 0 else 0
            st.markdown(f'<div class="metric-card"><div class="metric-value">{duration:.1f}s</div><div class="metric-label">Duration</div></div>', unsafe_allow_html=True)

        if synthetic_mode:
            st.markdown('<div class="kaggle-section">Raw EEG channels</div>', unsafe_allow_html=True)
            st.info(
                "This sandbox generates raw synthetic EEG channels, not the engineered "
                "feature table required by the classifier. Explore the signal below and "
                "use the spectral analysis tab for rhythm metrics."
            )

            if clean_channels:
                selected_channels = st.multiselect(
                    "Select channels to display:",
                    clean_channels,
                    default=clean_channels,
                )

                if selected_channels:
                    fig, ax = plt.subplots(figsize=(14, 4.5))
                    time_axis = np.arange(len(df)) / max(int(fs), 1)
                    for channel in selected_channels:
                        ax.plot(
                            time_axis,
                            df[channel].to_numpy(),
                            label=channel,
                            linewidth=1.0,
                            alpha=0.9,
                        )

                    ax.set_title(
                        f"Synthetic EEG capture ({duration_s:g} s at {int(fs)} Hz)",
                        fontsize=13,
                        fontweight='bold',
                        pad=12,
                        color='#1A1A1A',
                    )
                    ax.set_xlabel("Time (s)", fontsize=10, color='#555')
                    ax.set_ylabel("Amplitude (µV)", fontsize=10, color='#555')
                    ax.legend(loc='upper right', frameon=True, fancybox=False, fontsize=8,
                              title="Channels", title_fontsize=9)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_color('#CCC')
                    ax.spines['bottom'].set_color('#CCC')
                    ax.tick_params(colors='#555')
                    ax.set_facecolor('#FFFFFF')
                    fig.patch.set_facecolor('#FFFFFF')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                    st.markdown(
                        f'<div class="kaggle-caption">State: {state_name} · noise: {noise:.2f} · seed: {int(seed)}</div>',
                        unsafe_allow_html=True,
                    )
        else:
            feature_groups = get_feature_groups(clean_channels)

            st.markdown('<div class="kaggle-section">Feature structure</div>', unsafe_allow_html=True)
            st.info("""
            **About the dataset:** these are not raw EEG signals but **statistical features** extracted with the method of Jordan Bird et al. (IEEE 2018).
            Each column is an aggregated characteristic for one epoch.
            """)

            with st.expander("📖 Feature descriptions (click to expand)", expanded=False):
                for base, info in feature_groups.items():
                    cols_str = ', '.join(info['cols'][:4])
                    if len(info['cols']) > 4:
                        cols_str += f' ... and {len(info["cols"]) - 4} more'
                    st.markdown(
                        f'<div class="feature-group">'
                        f'<div class="feature-group-title">{base}</div>'
                        f'<div class="feature-group-desc">{info["desc"]}</div>'
                        f'<div class="feature-list">Columns: {cols_str}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

            st.markdown('<div class="kaggle-section">Feature visualization</div>', unsafe_allow_html=True)

            group_names = list(feature_groups.keys())
            if group_names:
                selected_group = st.selectbox(
                    "Select a feature group:",
                    group_names,
                    format_func=lambda x: f"{x} — {feature_groups[x]['desc'][:50]}..."
                )

                if selected_group:
                    group_info = feature_groups[selected_group]
                    available_cols = group_info['cols']

                    st.caption(f"**{group_info['desc']}** — {len(available_cols)} features available")

                    selected_features = st.multiselect(
                        "Select specific features to display:",
                        available_cols,
                        default=available_cols[:min(4, len(available_cols))],
                        help="You can choose any number of features"
                    )

                    if selected_features:
                        fig, ax = plt.subplots(figsize=(14, 5))
                        sns.set_theme(style="ticks")
                        colors = plt.cm.tab10(np.linspace(0, 1, len(selected_features)))

                        for i, (col, color) in enumerate(zip(selected_features, colors)):
                            offset = i * 3
                            values = df[col][:min(200, len(df))].values
                            ax.plot(values + offset, label=col, linewidth=1.5, alpha=0.85, color=color)

                        ax.set_title(f"{group_info['desc']} (200-sample epoch)",
                                    fontsize=13, fontweight='bold', pad=12, color='#1A1A1A')
                        ax.set_xlabel("Epoch number", fontsize=10, color='#555')
                        ax.set_ylabel("Feature value + offset", fontsize=10, color='#555')
                        ax.legend(loc='upper right', frameon=True, fancybox=False, fontsize=8,
                                 title="Features", title_fontsize=9)
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        ax.spines['left'].set_color('#CCC')
                        ax.spines['bottom'].set_color('#CCC')
                        ax.tick_params(colors='#555')
                        ax.set_facecolor('#FFFFFF')
                        fig.patch.set_facecolor('#FFFFFF')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                        st.markdown(f'<div class="kaggle-caption">Group: {selected_group} — {group_info["desc"]}</div>', unsafe_allow_html=True)

    # ─── TAB 2: CLASSIFICATION ─────────────────────────────────────────────
    with tab_analys:
        st.markdown('<div class="kaggle-section">Machine classification</div>', unsafe_allow_html=True)

        if synthetic_mode:
            st.info(CLASSIFICATION_DISABLED_MESSAGE)
        else:
            st.write("The system draws a random record from the data and sends the feature vector to the classifier.")

            col_btn, _ = st.columns([1, 3])
            with col_btn:
                classify_btn = st.button("▶ Run classification", width="stretch")

            if classify_btn:
                rand_idx = np.random.randint(0, len(df))
                row = df.iloc[rand_idx]
                # Drop only the target label (Label / label).
                features_series = row.drop(['Label', 'label'], errors='ignore')
                features_list = [float(val) for val in features_series.values]

                # Guarantee exactly MODEL_FEATURE_COUNT features for the model.
                if len(features_list) < MODEL_FEATURE_COUNT:
                    features_list.extend([0.0] * (MODEL_FEATURE_COUNT - len(features_list)))
                elif len(features_list) > MODEL_FEATURE_COUNT:
                    features_list = features_list[:MODEL_FEATURE_COUNT]

                mean_val = float(np.mean(features_list))
                std_val = float(np.std(features_list))

                with st.spinner("Querying the classifier..."):
                    try:
                        response = request_prediction(api_url, features_list)

                        if response.status_code == 200:
                            res = response.json()
                            pred_state = res.get("prediction", "Unknown")
                            confidence = res.get("confidence", 0.0)
                            model_used = res.get("model_used", "ML Model")
                            class_idx = res.get("class_index", 0)
                            probabilities = res.get("probabilities", {})

                            if ANALYTICS_AVAILABLE and hasattr(EEGInterpreter, 'get_clinical_report'):
                                report = EEGInterpreter.get_clinical_report(pred_state)
                            else:
                                report = fallback_clinical_report(pred_state)

                            badge_class = f"badge-{report.get('color', 'neutral')}"
                            block_class = f"info-block-{report.get('color', 'normal')}"

                            st.markdown("---")

                            col_res1, col_res2 = st.columns([1, 2])

                            with col_res1:
                                st.markdown('<div class="kaggle-section">Result</div>', unsafe_allow_html=True)
                                st.markdown(f'<span class="badge {badge_class}">{report["status_ru"]}</span>', unsafe_allow_html=True)
                                st.write("")

                                st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#20BEFF;">{confidence*100:.2f}%</div><div class="metric-label">Model confidence</div></div>', unsafe_allow_html=True)

                                st.write("")
                                st.markdown("**Sample metrics:**")
                                st.markdown(f"- Model: `{model_used}`")
                                st.markdown(f"- Class index: `{class_idx}`")
                                st.markdown(f"- Vector mean: `{mean_val:.4f}`")
                                st.markdown(f"- Vector standard deviation: `{std_val:.4f}`")

                                if probabilities:
                                    st.write("")
                                    st.markdown("**Probability distribution:**")
                                    for k, v in probabilities.items():
                                        st.progress(float(v), text=f"{k}: {v*100:.1f}%")

                            with col_res2:
                                st.markdown('<div class="kaggle-section">Clinical interpretation</div>', unsafe_allow_html=True)
                                st.markdown(f'<div class="info-block {block_class}"><strong>Physiological summary:</strong><br>{report["summary"]}</div>', unsafe_allow_html=True)

                                st.markdown("**Recommendations:**")
                                for rec in report.get("recommendations", []):
                                    st.markdown(f"- {rec}")

                        else:
                            st.error(f"Server error: HTTP {response.status_code} — {response.text}")
                    except requests.exceptions.ConnectionError:
                        st.error("🔌 Connection error. Make sure api.py is running.")
                    except requests.exceptions.Timeout:
                        st.error("⏱ Request timed out.")

    # ─── TAB 3: RHYTHMS ────────────────────────────────────────────────────
    with tab_rhythms:
        st.markdown('<div class="kaggle-section">Spectral rhythm analysis</div>', unsafe_allow_html=True)
        st.write("Estimates spectral power density in standard frequency bands (Welch method).")

        col_btn2, _ = st.columns([1, 3])
        with col_btn2:
            rhythm_btn = st.button("▶ Compute rhythms", key="calc_rhythms", width="stretch")

        if rhythm_btn:
            if not ANALYTICS_AVAILABLE:
                st.warning("⚠️ The analytics.py module was not found. A simplified spectrum demonstration is shown.")
            else:
                with st.spinner("Computing spectral power..."):
                    try:
                        rhythm_df = EEGRhythmAnalyzer.analyze_channels(df, fs=fs)
                        mean_rhythms = EEGRhythmAnalyzer.get_mean_rhythms(df, fs=fs)
                        summary = EEGRhythmAnalyzer.get_rhythm_summary(df, fs=fs)

                        st.markdown("---")
                        st.markdown('<div class="kaggle-section">Power by band</div>', unsafe_allow_html=True)

                        r1, r2, r3, r4, r5 = st.columns(5)
                        rhythm_data = [
                            ('Delta', 'delta', '0.5–4 Hz', '#8B5CF6'),
                            ('Theta', 'theta', '4–8 Hz', '#6366F1'),
                            ('Alpha', 'alpha', '8–13 Hz', '#10B981'),
                            ('Beta', 'beta', '13–30 Hz', '#3B82F6'),
                            ('Gamma', 'gamma', '30–45 Hz', '#F59E0B'),
                        ]

                        for col, (label, key, band, color) in zip([r1, r2, r3, r4, r5], rhythm_data):
                            with col:
                                val = mean_rhythms.get(key, 0.0)
                                st.markdown(f'<div class="metric-card" style="border-top: 3px solid {color};"><div style="font-size:0.75rem; color:#666; font-weight:700; text-transform:uppercase; letter-spacing:0.05em;">{label}</div><div style="font-size:0.65rem; color:#999; margin-bottom:0.5rem;">{band}</div><div class="metric-value" style="font-size:1.5rem;">{val:.4f}</div><div class="metric-label">µV²/Hz</div></div>', unsafe_allow_html=True)

                        st.write("")

                        dom = str(summary.get('dominant_rhythm', 'N/A')).upper()
                        dom_val = summary.get('dominant_value', 0.0)
                        total = summary.get('total_power', 0.0)
                        st.markdown(f'<div class="info-block" style="background:#F0F7FF; border-left-color:#3B82F6;"><strong>Dominant rhythm:</strong> <span style="font-size:1.1rem; font-weight:700; color:#1E40AF;">{dom}</span> (power {dom_val} µV²/Hz) · Total power: <strong>{total:.4f}</strong> µV²/Hz</div>', unsafe_allow_html=True)

                        st.markdown("---")

                        st.markdown('<div class="kaggle-section">Power by channel</div>', unsafe_allow_html=True)
                        st.dataframe(rhythm_df.style.format("{:.6f}").background_gradient(cmap='YlGnBu', axis=1), width="stretch", height=350)

                        st.markdown("---")

                        st.markdown('<div class="kaggle-section">Mean spectral power</div>', unsafe_allow_html=True)
                        fig2, ax2 = plt.subplots(figsize=(10, 4.5))
                        fig2.patch.set_facecolor('#FFFFFF')
                        ax2.set_facecolor('#FFFFFF')
                        labels = [r[0] for r in rhythm_data]
                        values = [mean_rhythms.get(r[1], 0.0) for r in rhythm_data]
                        colors = [r[3] for r in rhythm_data]

                        bars = ax2.bar(labels, values, color=colors, edgecolor='white', linewidth=1.5, width=0.6)
                        ax2.set_ylabel("Power (µV²/Hz)", fontsize=10, color='#555')
                        ax2.set_title("Mean spectral power across all channels", fontsize=12, fontweight='bold', pad=10, color='#1A1A1A')
                        ax2.spines['top'].set_visible(False)
                        ax2.spines['right'].set_visible(False)
                        ax2.spines['left'].set_color('#CCC')
                        ax2.spines['bottom'].set_color('#CCC')
                        ax2.tick_params(colors='#555')
                        ax2.grid(axis='y', alpha=0.3, color='#E0E0E0')

                        for bar in bars:
                            height = bar.get_height()
                            ax2.annotate(f'{height:.4f}', xy=(bar.get_x() + bar.get_width()/2, height), xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold', color='#333')

                        plt.tight_layout()
                        st.pyplot(fig2)
                        plt.close(fig2)

                        st.markdown('<div class="kaggle-section">Heatmap</div>', unsafe_allow_html=True)
                        fig3, ax3 = plt.subplots(figsize=(10, max(4, len(rhythm_df)*0.45)))
                        fig3.patch.set_facecolor('#FFFFFF')
                        ax3.set_facecolor('#FFFFFF')
                        sns.heatmap(rhythm_df, annot=True, fmt=".4f", cmap="YlGnBu", ax=ax3, cbar_kws={'label': 'µV²/Hz', 'shrink': 0.8}, linewidths=0.5, linecolor='#E0E0E0')
                        ax3.set_title("Spectral power: channels × frequency bands", fontsize=12, fontweight='bold', pad=12, color='#1A1A1A')
                        ax3.set_xlabel("Frequency band", fontsize=10, color='#555')
                        ax3.set_ylabel("EEG channel", fontsize=10, color='#555')
                        ax3.tick_params(colors='#555')
                        plt.tight_layout()
                        st.pyplot(fig3)
                        plt.close(fig3)

                    except Exception as e:
                        st.error(f"Analysis error: {str(e)}")
                        st.exception(e)

else:
    st.markdown('<div style="text-align:center; padding:4rem 2rem; color:#888;"><div style="font-size:3rem; margin-bottom:1rem;">📂</div><div style="font-size:1.2rem; font-weight:600; color:#555; margin-bottom:0.5rem;">No data loaded</div><div style="font-size:0.9rem;">Upload a CSV file or place mental-state.csv in the project folder.</div></div>', unsafe_allow_html=True)
