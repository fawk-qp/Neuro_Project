import io
import os
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import seaborn as sns
import streamlit as st
from matplotlib.figure import Figure
from plotly.subplots import make_subplots
from scipy import signal

from telemetry_style import (
    ACCENT,
    BAND_SHADES,
    BORDER,
    GRID,
    INTENSITY,
    SERIES,
    SURFACE,
    TICKS,
    TRACE_NAVY,
    TRACE_SLATE,
    TRACE_TEAL,
    ALERT,
    apply_plot_theme,
    apply_plotly_theme,
    style_calibration_axes,
)

try:
    from analytics import EEGInterpreter, EEGRhythmAnalyzer, generate_synthetic_eeg

    ANALYTICS_AVAILABLE = True
except ImportError:
    ANALYTICS_AVAILABLE = False

ROOT = Path(__file__).resolve().parent
CSV_SOURCE = "CSV dataset"
SYNTHETIC_SOURCE = "Synthetic EEG sandbox"
DEMO_QUERY_PARAM = "demo"
DEMO_QUERY_VALUE = "1"
LOCAL_DATASET = "mental-state.csv"
MODEL_FEATURE_COUNT = 989
CLASSIFICATION_DISABLED_MESSAGE = (
    "Inference disabled for synthetic EEG. The classifier requires 989 engineered features."
)

st.set_page_config(
    page_title="Neuro Workstation — Clinical EEG Telemetry",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.html(f"<style>{(ROOT / '.streamlit/telemetry.css').read_text(encoding='utf-8')}</style>")
apply_plot_theme()


@st.cache_data(show_spinner=False)
def load_csv_data(file_bytes: bytes, filename: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def load_local_dataset(path: str, modified_ns: int) -> pd.DataFrame:
    """Include the modification time in the cache key."""
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_synthetic_data(
    duration_s: float, fs: int, state: str, noise: float, seed: int
) -> pd.DataFrame:
    return generate_synthetic_eeg(
        duration_s=duration_s, fs=fs, state=state, noise=noise, seed=seed
    )


@st.cache_data(show_spinner=False)
def compute_band_power_tables(
    frame: pd.DataFrame, rate: int
) -> tuple[pd.DataFrame, dict[str, float], dict[str, object]]:
    rhythms = EEGRhythmAnalyzer.analyze_channels(frame, fs=rate)
    means = EEGRhythmAnalyzer.get_mean_rhythms(frame, fs=rate)
    summary = EEGRhythmAnalyzer.get_rhythm_summary(frame, fs=rate)
    return rhythms, means, summary


def request_prediction(api_url: str, features_list: list[float]) -> requests.Response:
    return requests.post(f"{api_url}/predict", json={"features": features_list}, timeout=5)


def readout(items: dict[str, str]) -> None:
    cells = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
        for label, value in items.items()
    )
    st.html(f'<dl class="readout">{cells}</dl>')


def semantic_badge_variant(state_label: str) -> str:
    lowered = state_label.lower()
    if "fatigue" in lowered or "alert" in lowered or "elevated" in lowered:
        return "alert"
    if "concentration" in lowered or "focus" in lowered or "watch" in lowered:
        return "watch"
    if "relax" in lowered or "normal" in lowered or "baseline" in lowered:
        return "normal"
    return "info"


def render_clinical_header(
    *,
    synthetic_mode: bool,
    state_label: str,
    last_prediction: dict | None,
) -> None:
    if synthetic_mode:
        mode_badge = '<span class="clinical-badge clinical-badge--info">SANDBOX · RAW EEG</span>'
        variant = semantic_badge_variant(state_label)
        state_badge = (
            f'<span class="clinical-badge clinical-badge--{variant}">'
            f"PRESET · {escape(state_label.upper())}</span>"
        )
        subtitle = "Deterministic 4-channel microvolt waveform capture and Welch spectral monitor"
    else:
        mode_badge = '<span class="clinical-badge clinical-badge--info">CSV · 989-DIM VECTOR</span>'
        if last_prediction:
            pred_name = str(last_prediction.get("prediction", "Unknown"))
            conf = float(last_prediction.get("confidence", 0.0))
            variant = semantic_badge_variant(pred_name)
            state_badge = (
                f'<span class="clinical-badge clinical-badge--{variant}">'
                f"{escape(pred_name.upper())} · {conf:.1%}</span>"
            )
        else:
            state_badge = '<span class="clinical-badge clinical-badge--normal">MODEL · XGBOOST READY</span>'
        subtitle = "Engineered EEG feature telemetry, FastAPI state inference, and CV diagnostics"

    st.html(
        '<header class="clinical-header">'
        '  <div class="clinical-header-title">'
        '    <div class="eyebrow">NEURO WORKSTATION // DIGITAL EEG REVIEW</div>'
        "    <h1>EEG Telemetry</h1>"
        f'    <p class="clinical-sub">{escape(subtitle)}</p>'
        "  </div>"
        f'  <div class="clinical-badges">{mode_badge}{state_badge}</div>'
        "</header>"
    )


def panel_heading(title: str, meta: str) -> None:
    st.html(
        '<div class="panel-header">'
        f"<h3>{escape(title)}</h3>"
        f'<span class="panel-meta">{escape(meta)}</span>'
        "</div>"
    )


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for column in columns:
        base, sep, index = column.rpartition("_")
        groups.setdefault(base if sep and index.isdigit() else column, []).append(column)
    return groups


def feature_description(base: str) -> str:
    return {
        "lag1_mean": "Signal mean (lag 1)",
        "lag1_mean_d_h2h1": "Hemispheric mean difference",
        "lag1_mean_d_n2n1": "Zonal mean difference",
        "lag1_mean_q1": "First quartile",
        "lag1_mean_q2": "Median",
        "lag1_mean_q3": "Third quartile",
        "lag1_mean_d_q1q2": "Quartile difference Q1-Q2",
        "lag1_mean_d_q1q3": "Quartile difference Q1-Q3",
        "lag1_mean_d_q1q4": "Quartile difference Q1-Q4",
        "lag1_mean_d_q2q3": "Quartile difference Q2-Q3",
        "lag1_std": "Standard deviation (lag 1)",
        "lag1_min": "Minimum (lag 1)",
        "lag1_max": "Maximum (lag 1)",
    }.get(base, base)


def fallback_clinical_report(state_name: str) -> dict:
    """Keep the bundled interpretation available if the spectral module is absent."""
    state = str(state_name).lower()
    if "concentration" in state or "focus" in state or "1" in state:
        return {
            "status_ru": "Concentration",
            "summary": "Sustained beta activity is observed. This is a state of pronounced mental effort and task solving.",
            "recommendations": [
                "This is an ideal moment for complex analytical tasks.",
                "Take a short break after 25-30 minutes to prevent overfatigue.",
            ],
        }
    if "fatigue" in state or "2" in state:
        return {
            "status_ru": "Mental fatigue",
            "summary": "Slowed rhythms (theta/delta) dominate. There are signs of reduced cognitive resources and exhaustion.",
            "recommendations": [
                "A 15-20 minute break is recommended.",
                "Change the activity type or perform breathing exercises.",
            ],
        }
    return {
        "status_ru": "Relaxation / Neutral",
        "summary": "Stable alpha activity. A resting state without high cognitive load.",
        "recommendations": [
            "This state is optimal for learning new information and resting.",
            "Maintain a comfortable working atmosphere.",
        ],
    }


def show_waveforms_plotly(frame: pd.DataFrame, channels: list[str], rate: int) -> None:
    """Interactive stacked clinical EEG lanes with shared time and microvolt calibration grids."""
    n_channels = len(channels)
    time_axis = np.arange(len(frame), dtype=float) / rate
    fig = make_subplots(
        rows=n_channels,
        cols=1,
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0.035 if n_channels > 1 else 0.0,
    )

    for idx, channel in enumerate(channels, start=1):
        color = SERIES[(idx - 1) % len(SERIES)]
        values = frame[channel].to_numpy(dtype=float)
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=values,
                mode="lines",
                name=channel,
                line={"color": color, "width": 1.35},
                hovertemplate=(
                    f"<b>{escape(channel)}</b><br>"
                    "t = %{x:.3f} s<br>"
                    "Amp = %{y:.2f} µV<extra></extra>"
                ),
                showlegend=False,
            ),
            row=idx,
            col=1,
        )
        fig.update_yaxes(
            title_text=f"{channel} (µV)",
            title_standoff=8,
            row=idx,
            col=1,
        )

    fig.update_xaxes(title_text="Time (s)", row=n_channels, col=1)
    apply_plotly_theme(
        fig,
        height=max(260, 115 * n_channels + 60),
        margin={"l": 72, "r": 18, "t": 16, "b": 44},
    )
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, width="stretch", theme=None)


def show_channel_amplitude_table(frame: pd.DataFrame, channels: list[str]) -> None:
    rows = []
    for ch in channels:
        arr = frame[ch].to_numpy(dtype=float)
        rows.append(
            {
                "Channel": ch,
                "Mean (µV)": float(np.mean(arr)),
                "SD (µV)": float(np.std(arr)),
                "RMS (µV)": float(np.sqrt(np.mean(np.square(arr)))),
                "Peak-to-Peak (µV)": float(np.max(arr) - np.min(arr)),
            }
        )
    summary_df = pd.DataFrame(rows)
    st.dataframe(
        summary_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Channel": st.column_config.TextColumn("Channel"),
            "Mean (µV)": st.column_config.NumberColumn("Mean (µV)", format="%.2f"),
            "SD (µV)": st.column_config.NumberColumn("SD (µV)", format="%.2f"),
            "RMS (µV)": st.column_config.NumberColumn("RMS (µV)", format="%.2f"),
            "Peak-to-Peak (µV)": st.column_config.NumberColumn("Peak-to-Peak (µV)", format="%.2f"),
        },
    )


def show_feature_traces(frame: pd.DataFrame, columns: list[str]) -> None:
    fig = Figure(figsize=(12, 3.6), layout="constrained")
    ax = fig.subplots()
    for i, col in enumerate(columns):
        color = SERIES[i % len(SERIES)]
        ax.plot(
            frame[col].iloc[:200].to_numpy() + i * 3,
            label=col,
            linewidth=1.15,
            color=color,
        )
    style_calibration_axes(ax)
    ax.set(xlabel="Epoch index", ylabel="Feature value + offset")
    ax.legend(fontsize=8, loc="upper right", ncol=min(4, len(columns)))
    ax.margins(x=0)
    st.pyplot(fig)
    plt.close(fig)


def show_welch_spectrum_plotly(
    frame: pd.DataFrame, channels: list[str], rate: int, log_scale: bool
) -> None:
    """Continuous Welch PSD spectrum across 0.5-45 Hz with clinical EEG band overlays."""
    fig = go.Figure()
    max_freq = min(45.0, rate / 2.0)

    for band, lo, hi, tint in BAND_SHADES:
        if lo >= max_freq:
            continue
        clipped_hi = min(hi, max_freq)
        fig.add_vrect(
            x0=lo,
            x1=clipped_hi,
            fillcolor=tint,
            line_width=0,
            annotation_text=band.title(),
            annotation_position="top left",
            annotation_font={"size": 10, "color": TICKS},
        )

    for idx, ch in enumerate(channels):
        arr = frame[ch].dropna().to_numpy(dtype=float)
        if len(arr) < 8:
            continue
        nperseg = min(256, len(arr))
        freqs, psd = signal.welch(arr, rate, nperseg=nperseg, window="hann")
        mask = (freqs >= 0.5) & (freqs <= max_freq)
        y_vals = 10.0 * np.log10(np.maximum(psd[mask], 1e-12)) if log_scale else psd[mask]
        fig.add_trace(
            go.Scatter(
                x=freqs[mask],
                y=y_vals,
                mode="lines",
                name=ch,
                line={"color": SERIES[idx % len(SERIES)], "width": 1.6},
                hovertemplate=(
                    f"<b>{escape(ch)}</b><br>"
                    "f = %{x:.2f} Hz<br>"
                    + ("PSD = %{y:.2f} dB<extra></extra>" if log_scale else "PSD = %{y:.3f} µV²/Hz<extra></extra>")
                ),
            )
        )

    fig.update_xaxes(title_text="Frequency (Hz)", range=[0.5, max_freq])
    fig.update_yaxes(
        title_text="Power Spectral Density (dB re 1 µV²/Hz)" if log_scale else "Power Spectral Density (µV²/Hz)"
    )
    apply_plotly_theme(fig, height=320, margin={"l": 64, "r": 18, "t": 34, "b": 44})
    fig.update_layout(
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "left", "x": 0.0},
    )
    st.plotly_chart(fig, width="stretch", theme=None)


def show_band_power(frame: pd.DataFrame, rate: int, raw: bool, selected_channels: list[str] | None = None) -> None:
    target_frame = frame[selected_channels] if (raw and selected_channels) else frame
    rhythms, means, summary = compute_band_power_tables(target_frame, rate)
    if rhythms.empty:
        st.info("No numeric channel data.")
        return

    unit = "µV²" if raw else "feature units²"
    bands = list(EEGRhythmAnalyzer.RHYTHMS)
    readout({
        f"{band.title()} ({lo:g}-{hi:g} Hz)": f"{means[band]:.4f}"
        for band, (lo, hi) in EEGRhythmAnalyzer.RHYTHMS.items()
    })
    dominant = str(summary["dominant_rhythm"]) if any(means.values()) else "none"
    st.caption(
        f"Integrated Welch PSD · `{unit}` · Dominant band: `{dominant}` "
        f"· Total power: `{float(summary['total_power']):.4f}`"
    )
    if rate / 2 < max(hi for _, hi in EEGRhythmAnalyzer.RHYTHMS.values()):
        st.caption(
            f"Nominal band limits shown. Nyquist ceiling at `{rate / 2:g} Hz`."
        )

    if raw:
        scale_choice = st.segmented_control(
            "PSD spectrum scale",
            ["Linear (µV²/Hz)", "Logarithmic (dB)"],
            default="Linear (µV²/Hz)",
            key="psd_scale_mode",
        )
        psd_channels = selected_channels or [
            c for c in target_frame.select_dtypes(include=[np.number]).columns
            if c.lower() not in ("label", "id", "unnamed: 0")
        ]
        show_welch_spectrum_plotly(
            target_frame,
            psd_channels,
            rate,
            log_scale=(scale_choice == "Logarithmic (dB)"),
        )

    col_bar, col_heat = st.columns([1, 1.15])
    with col_bar:
        fig = Figure(figsize=(6.4, 3.4), layout="constrained")
        ax = fig.subplots()
        bar_colors = [
            TRACE_TEAL if band == dominant else TRACE_NAVY for band in bands
        ]
        bars = ax.bar(bands, [means[b] for b in bands], color=bar_colors, edgecolor=BORDER, width=0.52)
        style_calibration_axes(ax, minor_x=False, minor_y=True)
        ax.xaxis.grid(False)
        ax.set(xlabel="EEG frequency band", ylabel=f"Mean power ({unit})", title="Band Power Distribution")
        ax.set_xticks(
            range(len(bands)),
            [f"{b.title()}\n{lo:g}-{hi:g} Hz" for b, (lo, hi) in EEGRhythmAnalyzer.RHYTHMS.items()],
        )
        max_val = max([means[b] for b in bands] or [1.0])
        ax.set_ylim(0, max_val * 1.18 if max_val > 0 else 1.0)
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + max_val * 0.025,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=TICKS,
            )
        st.pyplot(fig)
        plt.close(fig)

    with col_heat:
        visible = rhythms.head(16)
        fig = Figure(figsize=(6.8, max(3.4, 1.1 + 0.36 * len(visible))), layout="constrained")
        ax = fig.subplots()
        sns.heatmap(
            visible,
            annot=True,
            fmt=".3g",
            cmap=INTENSITY,
            ax=ax,
            linewidths=0.6,
            linecolor=BORDER,
            cbar_kws={"label": unit},
            annot_kws={"size": 8},
        )
        ax.set(
            xlabel="Frequency band",
            ylabel="Channel" if raw else "Feature",
            title="Channel × Band Matrix" if raw else "Feature × Band Matrix (Top 16)",
        )
        st.pyplot(fig)
        plt.close(fig)

    st.caption(f"Matrix displays `{len(visible)}` of `{len(rhythms)}` series.")
    with st.expander("Full spectral power matrix"):
        st.dataframe(
            rhythms,
            width="stretch",
            column_config={
                band: st.column_config.NumberColumn(band.title(), format="%.4f")
                for band in rhythms.columns
            },
        )


def render_prediction_result(result: dict, features_list: list[float], row_idx: int) -> None:
    state = str(result["prediction"])
    confidence = float(result.get("confidence", 0.0))
    variant = semantic_badge_variant(state)
    st.html(
        f'<div class="clinical-header" style="margin-top:0.25rem;">'
        f'  <div class="clinical-header-title">'
        f'    <div class="eyebrow">INFERENCE OUTPUT · ROW #{row_idx}</div>'
        f'    <h1 style="font-size:1.2rem;">{escape(state)}</h1>'
        f"  </div>"
        f'  <div class="clinical-badges">'
        f'    <span class="clinical-badge clinical-badge--{variant}">CONFIDENCE · {confidence:.2%}</span>'
        f"  </div>"
        f"</div>"
    )
    readout({
        "Confidence": f"{confidence:.2%}",
        "Class index": str(result.get("class_index", 0)),
        "Vector mean": f"{np.mean(features_list):.4f}",
        "Vector SD": f"{np.std(features_list):.4f}",
    })
    st.caption(f"Model: `{result.get('model_used', 'Unknown')}` · Source row: `{row_idx}`")

    probabilities = result.get("probabilities", {})
    if probabilities:
        labels = list(probabilities.keys())
        values = [float(probabilities[k]) * 100.0 for k in labels]
        bar_colors = []
        for lbl in labels:
            v = semantic_badge_variant(lbl)
            bar_colors.append(
                ALERT if v == "alert" else (TRACE_NAVY if v == "watch" else TRACE_TEAL)
            )
        fig = go.Figure(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker={"color": bar_colors, "line": {"color": BORDER, "width": 1}},
                text=[f"{v:.2f}%" for v in values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>",
            )
        )
        fig.update_xaxes(title_text="Posterior Probability (%)", range=[0, 112])
        fig.update_yaxes(title_text="", autorange="reversed")
        apply_plotly_theme(fig, height=205, margin={"l": 125, "r": 36, "t": 14, "b": 38})
        st.plotly_chart(fig, width="stretch", theme=None)

    report = (
        EEGInterpreter.get_clinical_report(state)
        if ANALYTICS_AVAILABLE and hasattr(EEGInterpreter, "get_clinical_report")
        else fallback_clinical_report(state)
    )
    recs_html = "".join(f"<li>{escape(rec)}</li>" for rec in report["recommendations"])
    st.html(
        '<div class="protocol-card">'
        f'<h4>Clinical interpretation · {escape(str(report["status_ru"]))}</h4>'
        f'<p>{escape(str(report["summary"]))}</p>'
        f"<ul>{recs_html}</ul>"
        "</div>"
    )


def show_prediction(frame: pd.DataFrame, endpoint: str, row_idx: int) -> None:
    row = frame.iloc[row_idx]
    features_series = row.drop(["Label", "label"], errors="ignore")
    try:
        features_list = [float(val) for val in features_series.values]
    except (ValueError, TypeError):
        st.error("Inference requires a numeric feature row.")
        return
    if len(features_list) < MODEL_FEATURE_COUNT:
        features_list.extend([0.0] * (MODEL_FEATURE_COUNT - len(features_list)))
    elif len(features_list) > MODEL_FEATURE_COUNT:
        features_list = features_list[:MODEL_FEATURE_COUNT]

    with st.spinner("Requesting inference"):
        try:
            response = request_prediction(endpoint, features_list)
        except requests.Timeout:
            st.error("Inference request timed out.")
            return
        except requests.RequestException:
            st.error("Inference request failed. Check the API endpoint.")
            return
    if response.status_code != 200:
        st.error(f"Inference failed: HTTP {response.status_code}.")
        return

    try:
        result = response.json()
    except ValueError:
        st.error("Invalid prediction response.")
        return
    if not isinstance(result, dict) or not isinstance(result.get("prediction"), str):
        st.error("Prediction missing from API response.")
        return

    st.session_state["last_prediction"] = result
    st.session_state["last_prediction_row"] = row_idx
    st.session_state["last_prediction_features"] = features_list
    st.rerun()


with st.sidebar:
    st.html('<div class="rail-title">Acquisition & Input</div>')
    source_options = [CSV_SOURCE, SYNTHETIC_SOURCE]
    demo_requested = st.query_params.get(DEMO_QUERY_PARAM) == DEMO_QUERY_VALUE
    data_source = st.selectbox("Source", source_options, index=1 if demo_requested else 0)
    synthetic_mode = data_source == SYNTHETIC_SOURCE
    if synthetic_mode:
        state_name = st.selectbox("Signal state", ["Relax", "Concentration", "Fatigue"])
        fs = st.number_input("Sampling rate (Hz)", 64, 256, 128, step=8)
        duration_s = st.slider("Duration (s)", 2.0, 10.0, 4.0, 0.5)
        noise = st.slider("Noise (RMS fraction)", 0.0, 0.5, 0.25, 0.05)
        seed = st.number_input("Random seed", 0, 2_147_483_647, 42)
        api_url = os.getenv("API_URL", "http://127.0.0.1:8000")
    else:
        uploaded_file = st.file_uploader("Feature table (CSV)", type=["csv"])
        fs = st.number_input("Sampling rate (Hz)", 1, 2048, 128)
        with st.expander("Inference endpoint"):
            api_url = st.text_input("API address", os.getenv("API_URL", "http://127.0.0.1:8000"))

df = None
if synthetic_mode:
    if ANALYTICS_AVAILABLE:
        df = load_synthetic_data(
            float(duration_s), int(fs), state_name.lower(), float(noise), int(seed)
        )
    else:
        st.error("Synthetic generator unavailable.")
elif uploaded_file is not None:
    try:
        df = load_csv_data(uploaded_file.getvalue(), uploaded_file.name)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("Cannot read feature table. Supply a UTF-8 CSV with a header and data rows.")
        st.stop()
elif (ROOT / LOCAL_DATASET).is_file():
    dataset = ROOT / LOCAL_DATASET
    df = load_local_dataset(str(dataset), dataset.stat().st_mtime_ns)

last_prediction = None if synthetic_mode else st.session_state.get("last_prediction")
render_clinical_header(
    synthetic_mode=synthetic_mode,
    state_label=state_name if synthetic_mode else "CSV",
    last_prediction=last_prediction,
)

if df is None or df.empty:
    st.info("No records loaded. Select a synthetic capture or supply a CSV feature table.")
    st.stop()

channels = [
    c
    for c in df.select_dtypes(include=[np.number])
    if c.lower() not in ("label", "id", "unnamed: 0")
]

if synthetic_mode:
    readout({
        "Source mode": "Synthetic EEG",
        "Sampling rate": f"{int(fs)} Hz",
        "Window": f"{len(df) / fs:.1f} s · {len(df):,} smp",
        "Active model": "Standby (Raw EEG)",
        "Classification": f"Preset: {state_name}",
        "Confidence": "—",
    })
else:
    active_model = str(last_prediction.get("model_used", "XGBoost")) if last_prediction else "XGBoost · 98.06%"
    pred_text = str(last_prediction.get("prediction", "Awaiting run")) if last_prediction else "Awaiting run"
    conf_text = f"{float(last_prediction.get('confidence', 0.0)):.2%}" if last_prediction else "—"
    readout({
        "Source mode": "CSV feature table",
        "Sampling rate": f"{int(fs)} Hz",
        "Records": f"{len(df):,} × {len(channels)}",
        "Active model": active_model,
        "Classification": pred_text,
        "Confidence": conf_text,
    })

st.sidebar.html('<div class="rail-title">Channel & Feature Rail</div>')
selected_channels: list[str] = []
selected_group: str | None = None
feature_group_map: dict[str, list[str]] = {}
if synthetic_mode:
    selected_channels = st.sidebar.multiselect("Visible channels", channels, default=channels)
else:
    feature_group_map = feature_groups(channels)
    if feature_group_map:
        selected_group = st.sidebar.selectbox("Feature group", list(feature_group_map))
        selected_channels = st.sidebar.multiselect(
            "Visible features",
            feature_group_map[selected_group],
            default=feature_group_map[selected_group][:4],
        )

st.sidebar.html('<div class="rail-title">Clinical Protocol</div>')
st.sidebar.caption("Research & evaluation workstation. Not a diagnostic medical device.")

signal_tab, psd_tab, inference_tab, diag_tab = st.tabs([
    "EEG Trace Viewer",
    "Spectral Band Power (PSD)",
    "Inference & Confidence",
    "Validation Diagnostics",
])

with signal_tab:
    if synthetic_mode:
        panel_heading(
            "EEG Trace Viewer",
            f"Synthetic {state_name} · {len(selected_channels)} ch · {int(fs)} Hz · Shared µV scale",
        )
        if selected_channels:
            with st.container(border=True):
                show_waveforms_plotly(df, selected_channels, int(fs))
            with st.container(border=True):
                panel_heading("Channel Amplitude Summary", "Microvolt statistics across active window")
                show_channel_amplitude_table(df, selected_channels)
        else:
            st.info("Select at least one channel in the Channel & Feature Rail.")
    else:
        panel_heading(
            "EEG Trace Viewer",
            f"Engineered feature epochs · {len(selected_channels)} series · Offset 3.0",
        )
        st.caption("Engineered features plotted by epoch row; not a raw microvolt EEG waveform.")
        if feature_group_map:
            if selected_channels:
                with st.container(border=True):
                    show_feature_traces(df, selected_channels)
                if selected_group:
                    st.caption(
                        f"{feature_description(selected_group)} · `{min(200, len(df))}` epochs · "
                        "Vertical offset: `3` units per series"
                    )
            else:
                st.info("Select at least one feature in the Channel & Feature Rail.")
            with st.expander("Feature schema index"):
                st.dataframe(
                    pd.DataFrame([
                        {"Group": base, "Measure": feature_description(base), "Columns": ", ".join(cols)}
                        for base, cols in feature_group_map.items()
                    ]),
                    hide_index=True,
                    width="stretch",
                )

    with st.expander("Acquisition data preview"):
        st.dataframe(df.head(12), width="stretch")

with psd_tab:
    panel_heading(
        "Spectral Band Power (PSD)",
        f"Welch periodogram · Hann window · {int(fs)} Hz",
    )
    st.caption(
        "Welch PSD estimate integrated across clinical frequency bands (Delta, Theta, Alpha, Beta, Gamma)."
        if synthetic_mode
        else "Welch spectral estimate across engineered feature columns; not physiological EEG power."
    )
    if ANALYTICS_AVAILABLE:
        if synthetic_mode:
            if selected_channels:
                show_band_power(df, int(fs), raw=True, selected_channels=selected_channels)
            else:
                st.info("Select at least one channel in the Channel & Feature Rail.")
        else:
            if st.button("Compute band power", key="calc_rhythms", type="primary"):
                st.session_state["csv_psd_ready"] = True
            if st.session_state.get("csv_psd_ready"):
                show_band_power(df, int(fs), raw=False)
    else:
        st.info("Spectral analyzer unavailable.")

with inference_tab:
    panel_heading("Inference & Confidence", "FastAPI POST /predict · 989-feature contract")
    if synthetic_mode:
        st.info(CLASSIFICATION_DISABLED_MESSAGE)
        st.caption(
            "Raw 4-channel synthetic signals remain isolated in the spectral sandbox and are never routed to the 989-feature classifier."
        )
    else:
        st.caption("Submits one CSV feature epoch (zero-padded to 989 features if needed) to the FastAPI inference endpoint.")
        ctrl_left, ctrl_right = st.columns([1.2, 2.8], vertical_alignment="bottom")
        with ctrl_left:
            selection_mode = st.segmented_control(
                "Epoch selection",
                ["Random epoch", "Row index"],
                default="Random epoch",
                key="inference_row_mode",
            )
        with ctrl_right:
            if selection_mode == "Row index":
                target_row = int(
                    st.number_input("Epoch row index", 0, max(0, len(df) - 1), 0, step=1)
                )
            else:
                target_row = int(np.random.randint(0, len(df)))
                st.caption(f"Next run samples a random row from `0` to `{len(df) - 1}`.")

        if st.button("Classify epoch", type="primary"):
            show_prediction(df, api_url, target_row)

        if st.session_state.get("last_prediction"):
            render_prediction_result(
                st.session_state["last_prediction"],
                st.session_state.get("last_prediction_features", []),
                int(st.session_state.get("last_prediction_row", 0)),
            )

with diag_tab:
    panel_heading(
        "Validation Diagnostics",
        "XGBoost · 98.06% mean accuracy · Row-level 5-fold StratifiedKFold",
    )
    readout({
        "Primary Classifier": "XGBoost",
        "CV Mean Accuracy": "98.06%",
        "CV Protocol": "5-Fold StratifiedKFold (seed=42)",
        "Feature Schema": f"{MODEL_FEATURE_COUNT} features",
        "Split Scope": "Row-level (no subject IDs)",
    })
    st.caption(
        "Validation folds are stratified across rows (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), "
        "not subject-held-out because `mental-state.csv` contains no subject identifiers."
    )

    if st.checkbox("Show SHAP Feature Attribution", value=True):
        st.caption("Archived global XGBoost SHAP attribution figures from `output/` (not per-input explanations).")
        left, right = st.columns(2)
        for panel, name, label in [
            (left, "05_shap_importance.png", "SHAP Feature Attribution — Global Importance"),
            (right, "06_shap_summary.png", "SHAP Feature Attribution — Class Polarity"),
        ]:
            path = ROOT / "output" / name
            if path.is_file():
                panel.image(str(path), caption=label)
            else:
                panel.caption(f"{label}: export unavailable.")

    with st.expander("EDA & Benchmark Diagnostic Figures"):
        eda_left, eda_right = st.columns(2)
        for panel, name, label in [
            (eda_left, "01_eda_overview.png", "EDA Overview (Correlation, PCA, t-SNE, Variance)"),
            (eda_right, "02_feature_distributions.png", "Class Feature Distributions (Top 6)"),
            (eda_left, "03_model_comparison.png", "5-Fold CV Model Comparison & Confusion Matrices"),
            (eda_right, "04_feature_importance.png", "Tree-Based Feature Importance (RF vs XGBoost)"),
        ]:
            path = ROOT / "output" / name
            if path.is_file():
                panel.image(str(path), caption=label)
            else:
                panel.caption(f"{label}: export unavailable.")
