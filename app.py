import hashlib
import json
import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import config
from src.preprocessing import load_audio
from src.predict import best_name, load_artifacts, predict

st.set_page_config("Speech Emotion AI", "🎙️", layout="wide")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Figtree:wght@400;600&display=swap');
:root{--ink:#100F24;--panel:#1B1934;--line:#322F59;--text:#F1EFFF;--soft:#B4B0D6;--lilac:#B7A6FF}
.stApp{background:var(--ink)}
.stApp,.stApp p,.stApp label,.stApp button{font-family:Figtree,sans-serif}
.stApp h1,.stApp h2,.stApp h3{font-family:'Bricolage Grotesque',sans-serif;letter-spacing:-.025em}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1120px;padding-top:3.5rem}
section[data-testid="stSidebar"]{background:var(--panel);border-right:1px solid var(--line)}
section[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:.6rem .9rem;border-radius:12px;margin:2px 0}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:var(--line)}
section[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child{display:none}
section[data-testid="stSidebar"] label:focus-within{outline:2px solid var(--lilac)}
.stButton button{border-radius:999px;padding:.6rem 2rem;font-weight:600}
[data-testid="stFileUploaderDropzone"]{background:var(--panel);border:2px dashed var(--line);border-radius:20px;padding:2rem}
[data-testid="stMetric"]{border-top:2px solid var(--line);padding-top:.8rem}
.hero h1{font-size:clamp(2.8rem,8vw,6rem);line-height:.95;margin:0;padding:0}
.hero p,.sub{color:var(--soft);font-size:1.1rem;max-width:36rem}
.wave{display:flex;align-items:center;gap:3px;height:200px;margin:1.5rem 0 .6rem}
.wave i{flex:1;border-radius:9px;animation:talk 1.4s ease-out both}
@keyframes talk{from{transform:scaleY(.04)}}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:2.5rem}
.chips span{display:flex;align-items:center;gap:8px;padding:.35rem .9rem;border:1px solid var(--line);border-radius:999px}
.chips b{width:10px;height:10px;border-radius:50%}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:1.5rem;counter-reset:s;margin-bottom:2rem}
.steps div{counter-increment:s;border-top:2px solid var(--line);padding-top:.8rem;color:var(--soft)}
.steps strong{display:block;color:var(--text);font:600 1.2rem 'Bricolage Grotesque'}
.steps strong:before{content:counter(s) ". ";color:var(--lilac)}
.result{display:flex;flex-wrap:wrap;gap:2rem;align-items:center;border-radius:32px;padding:2rem;color:#100F24;margin:1.2rem 0}
.ring{width:150px;height:150px;border-radius:50%;display:grid;place-items:center}
.ring span{width:116px;height:116px;border-radius:50%;background:var(--ink);color:var(--text);display:grid;place-items:center;font:600 1.6rem 'Bricolage Grotesque'}
.result strong{display:block;font:800 clamp(2.6rem,7vw,4.6rem)/1 'Bricolage Grotesque';margin:.2rem 0}
@media(prefers-reduced-motion:reduce){.wave i{animation:none}}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

def html(text):
    st.markdown(text, unsafe_allow_html=True)

def header(title, text):
    st.title(title)
    html(f'<p class="sub">{text}</p>')

def style(fig, height=320):
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=20, r=20, t=40, b=20),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_family="Figtree")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

@st.cache_resource(show_spinner="Loading model")
def artifacts(stamp):
    return load_artifacts()

def go_to(page):
    st.session_state.page = page

def home():
    colors = list(config.COLORS.values())
    bars = "".join(
        f'<i style="height:{12 + 88 * abs(np.sin(i * .37) * np.sin(i * .11 + .6)):.0f}%;background:{colors[i // 9]};animation-delay:{i * 12}ms"></i>'
        for i in range(72))
    chips = "".join(f'<span><b style="background:{c}"></b>{e.title()}</span>' for e, c in config.COLORS.items())
    html(f'<div class="hero"><h1>Hear how it was said</h1><p>Speech Emotion AI listens to a short clip and estimates which of eight emotions is in the voice.</p></div><div class="wave" aria-hidden="true">{bars}</div><div class="chips">{chips}</div>')
    st.button("Try your voice", type="primary", on_click=go_to, args=("Detect emotion",))
    st.subheader("How it works")
    html('<div class="steps"><div><strong>Add audio</strong>Upload a WAV file or record a sentence.</div><div><strong>Extract features</strong>MFCC, delta and delta-delta values describe the sound.</div><div><strong>Read the result</strong>The selected network scores all eight emotions.</div></div>')
    for col, (label, value) in zip(st.columns(4), [("RAVDESS speech clips", "1,440"), ("Actors", "24"), ("Networks compared", "3"), ("Features per frame", "120")]):
        col.metric(label, value)

def detect():
    header("Detect emotion", "Speak or upload one sentence, about three seconds long.")
    left, right = st.columns(2, gap="large")
    f = left.file_uploader("Upload a WAV file", type=["wav"])
    r = right.audio_input("Or record with your microphone") if hasattr(st, "audio_input") else None
    clip = f or r
    if f and r:
        clip = r if st.radio("Which clip should be analyzed?", ["Uploaded file", "Recording"], horizontal=True) == "Recording" else f
    if not clip:
        st.info("Add a file or a recording to start.")
        return
    st.audio(clip)
    clip.seek(0)
    try:
        y = load_audio(clip)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.session_state.audio = y
    key = hashlib.md5(clip.getvalue()).hexdigest()
    if st.button("Analyze audio", type="primary"):
        try:
            best_name()
            stamp = (config.MODEL_DIR / "best_model.txt").stat().st_mtime
            with st.spinner("Analyzing your clip"):
                st.session_state.result = (key, predict(y, artifacts(stamp)))
        except FileNotFoundError as exc:
            st.error(str(exc))
            return
        except OSError as exc:
            st.error(f"Could not load trained model artifacts: {exc}")
            return
    saved = st.session_state.get("result")
    if saved and saved[0] == key:
        show_result(saved[1])

def show_result(probs):
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    (top, p), (second, q) = ranked[:2]
    color = config.COLORS[top]
    note = f"Close call with {second} ({q:.0%})." if p - q < .15 else f"Next closest is {second} ({q:.0%})."
    html(f'<div class="result" style="background:{color}"><div class="ring" style="background:conic-gradient(#100F24 {p * 360:.0f}deg,#ffffff88 0)"><span>{p:.0%}</span></div><div>Detected emotion<strong>{top.title()}</strong>{note}</div></div>')
    names = [e.title() for e in config.EMOTIONS]
    values = [probs[e] for e in config.EMOTIONS]
    left, right = st.columns(2, gap="large")
    with left:
        radar = go.Figure(go.Scatterpolar(r=values + values[:1], theta=names + names[:1], fill="toself", line_color=color))
        radar.update_layout(title="Emotion shape", polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, max(values) * 1.1], showticklabels=False)))
        style(radar, 400)
    with right:
        bar = go.Figure(go.Bar(x=values[::-1], y=names[::-1], orientation="h", marker_color=list(config.COLORS.values())[::-1],
                               text=[f"{v:.1%}" for v in values[::-1]], textposition="outside", cliponaxis=False))
        bar.update_layout(title="All eight scores", xaxis=dict(visible=False, range=[0, 1.15]))
        style(bar, 400)

def visualize():
    header("Audio visualization", "See the shape and frequencies of your latest clip.")
    y = st.session_state.get("audio")
    if y is None:
        st.info("There is no clip yet.")
        st.button("Add audio", type="primary", on_click=go_to, args=("Detect emotion",))
        return
    a, b = st.columns(2)
    a.metric("Duration after trimming", f"{len(y) / config.SR:.2f} s")
    b.metric("Sampling rate", f"{config.SR:,} Hz")
    step = max(1, len(y) // 4000)
    wave = go.Figure(go.Scatter(x=np.arange(0, len(y), step) / config.SR, y=y[::step], line_color="#B7A6FF"))
    style(wave.update_layout(title="Waveform", xaxis_title="Seconds"))
    mfcc = librosa.feature.mfcc(y=y, sr=config.SR, n_mfcc=config.N_MFCC, hop_length=config.HOP)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=config.SR, hop_length=config.HOP), ref=np.max)
    for tab, data in zip(st.tabs(["MFCC heatmap", "Mel spectrogram (dB)"]), (mfcc, mel)):
        with tab:
            style(px.imshow(data, aspect="auto", origin="lower", color_continuous_scale="Magma", labels=dict(x="Frame", y="Band")), 420)

def performance():
    header("Model performance", "Scores on actors the models never heard during training.")
    path = config.REPORT_DIR / "metrics.json"
    if not path.exists():
        st.info("No results yet. Train the models, then run: python -m src.evaluate")
        return
    df = pd.DataFrame(json.loads(path.read_text())).T
    chosen = config.MODEL_DIR / "best_model.txt"
    for col, name in zip(st.columns(len(df)), df.index):
        used = chosen.exists() and chosen.read_text().strip() == name
        col.metric(name.upper().replace("_", "-") + (" (used by app)" if used else ""), f"{df.loc[name, 'f1']:.1%}", help="Macro F1 score")
    style(px.bar(df, barmode="group", range_y=[0, 1], color_discrete_sequence=["#B7A6FF", "#5ED3C6", "#FFCF5C", "#FF8FC7"]))
    st.dataframe(df.style.format("{:.1%}"), use_container_width=True)
    name = st.selectbox("Model details", list(df.index))
    files = [config.CM_DIR / f"{name}.png", config.GRAPH_DIR / f"{name}_accuracy.png", config.GRAPH_DIR / f"{name}_loss.png"]
    for tab, p in zip(st.tabs(["Confusion matrix", "Accuracy", "Loss"]), files):
        if p.exists():
            tab.image(str(p))
    report = config.REPORT_DIR / f"{name}_report.txt"
    if report.exists():
        with st.expander("Classification report"):
            st.code(report.read_text())

def about():
    header("About the project", "Eight emotions from speech, built with Python, Librosa, TensorFlow and Streamlit.")
    st.subheader("Data")
    st.write("RAVDESS speech audio. Actors 1–16 train, 17–20 validate and 21–24 test, so no speaker is shared.")
    st.subheader("Models")
    st.write("CNN, LSTM and CNN-LSTM networks. The app uses the one with the best validation macro F1.")
    st.subheader("Limitations")
    st.write("The training speech is acted English from 24 people. Real conversations, noise and other languages will be less accurate, and a score is not a guarantee.")
    st.subheader("Next steps")
    st.write("Data augmentation, TESS and EMO-DB support, and attention layers.")

PAGES = {"Home": home, "Detect emotion": detect, "Audio visualization": visualize, "Model performance": performance, "About": about}
st.sidebar.header("Speech Emotion AI")
page = st.sidebar.radio("Pages", list(PAGES), key="page", label_visibility="collapsed")
PAGES[page]()