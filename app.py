"""X-ray-only knee osteoarthritis severity and progression workspace."""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import streamlit as st

from alignment_estimation import estimate_knee_alignment
from xray_inference import load_trained_xray_checkpoint, predict_from_xray


ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "outputs" / "oai_kg_graph_transformer_metrics.json"

st.set_page_config(
    page_title="KneeGraph AI | KOA severity and progression",
    page_icon=":material/radiology:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_trained_xray_checkpoint()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=32)
def analyze_cached(image_bytes: bytes):
    """Avoid repeated CNN work when the same image is analyzed again."""
    model, metadata = get_model()
    return predict_from_xray(image_bytes, model, metadata)


@st.cache_data(show_spinner=False, max_entries=64)
def assess_image_quality(image_bytes: bytes) -> dict[str, float | int | str]:
    """Return technical, non-diagnostic upload quality indicators."""
    image = Image.open(BytesIO(image_bytes)).convert("L")
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    resized = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0
    sharpness = float((np.abs(np.diff(resized, axis=0)).mean() + np.abs(np.diff(resized, axis=1)).mean()) / 2)
    contrast = float(pixels.std())
    if min(image.size) >= 224 and contrast >= 0.12 and sharpness >= 0.025:
        status = "Optimal"
    elif min(image.size) >= 128 and contrast >= 0.07:
        status = "Usable"
    else:
        status = "Limited"
    return {"width": image.width, "height": image.height, "contrast": contrast, "sharpness": sharpness, "status": status}


@st.cache_data(show_spinner=False, max_entries=64)
def alignment_cached(image_bytes: bytes) -> dict[str, float | str]:
    """Estimate image-plane alignment without changing the trained model."""
    return estimate_knee_alignment(image_bytes)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
    :root { --navy:#071c2d; --ink:#102a43; --muted:#718799; --teal:#18b9aa; --line:#dce8ed; }
    .stApp {
        background: radial-gradient(circle at 88% 8%, rgba(52,211,170,.15), transparent 30rem), #f5fafb;
        background-size:140% 140%; animation:ambientShift 14s ease-in-out infinite;
        color: var(--ink); font-family:"DM Sans",sans-serif;
    }
    .stApp::before { content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.24;background-image:linear-gradient(rgba(8,127,159,.055) 1px,transparent 1px),linear-gradient(90deg,rgba(8,127,159,.055) 1px,transparent 1px);background-size:44px 44px;mask-image:linear-gradient(to bottom,black,transparent 72%);animation:gridDrift 18s linear infinite; }
    [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#071b2b 0%,#0a2a3e 100%);
        border-right:1px solid rgba(255,255,255,.07);
    }
    [data-testid="stSidebar"] * { color:#e9f4f6; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#7797a7 !important; }
    [data-testid="stExpandSidebarButton"] { position:fixed!important;left:.72rem!important;top:.72rem!important;z-index:9999!important;display:grid!important;place-items:center!important;width:2.7rem!important;min-width:2.7rem!important;height:2.45rem!important;padding:0!important;border:1px solid #64d8c8!important;border-radius:.68rem!important;background:linear-gradient(135deg,#082f43,#0b6970)!important;color:#efffff!important;box-shadow:0 8px 22px rgba(4,44,61,.28)!important;transition:transform .2s ease,box-shadow .2s ease,background .2s ease!important; }
    [data-testid="stSidebarCollapseButton"] button { display:grid!important;place-items:center!important;width:2.7rem!important;min-width:2.7rem!important;height:2.45rem!important;padding:0!important;border:1px solid #64d8c8!important;border-radius:.68rem!important;background:linear-gradient(135deg,#082f43,#0b6970)!important;color:#efffff!important;box-shadow:0 8px 22px rgba(4,44,61,.28)!important;transition:transform .2s ease,box-shadow .2s ease,background .2s ease!important; }
    [data-testid="stExpandSidebarButton"] > span,
    [data-testid="stSidebarCollapseButton"] button > span { display:none!important; }
    [data-testid="stExpandSidebarButton"]::after { content:">>";position:static;background:none;transform:none;color:#efffff;font:900 1rem Manrope,sans-serif;letter-spacing:-.12em; }
    [data-testid="stSidebarCollapseButton"] button::after { content:"<<";position:static;background:none;transform:none;color:#efffff;font:900 1rem Manrope,sans-serif;letter-spacing:-.12em; }
    [data-testid="stExpandSidebarButton"]:hover,
    [data-testid="stSidebarCollapseButton"] button:hover { transform:translateY(-2px) scale(1.05)!important;background:linear-gradient(135deg,#0a4960,#0c8580)!important;box-shadow:0 12px 28px rgba(4,80,88,.38),0 0 0 4px rgba(32,200,181,.11)!important; }
    [data-testid="stHeader"] { background:transparent; }
    .block-container { max-width:1320px; padding:1.5rem 3rem 4rem; }
    h1,h2,h3 { font-family:"Manrope",sans-serif !important; letter-spacing:-.035em; }
    .brand { display:flex;align-items:center;gap:.65rem;font:700 1.05rem Manrope;margin:1rem 0 2.1rem; }
    .brand-mark { display:grid;place-items:center;width:2rem;height:2rem;border-radius:.65rem;background:#20c8b5;color:#063043;animation:brandPulse 2.8s ease-in-out infinite; }
    .side-rule { height:1px;background:rgba(255,255,255,.1);margin:1.4rem 0; }
    .side-label { color:#7596a6;font-size:.66rem;font-weight:700;letter-spacing:.12em;margin-bottom:.8rem; }
    .system-grid { display:grid;gap:.65rem; }
    .system-card { border:1px solid rgba(135,224,213,.22);border-radius:.78rem;background:linear-gradient(135deg,rgba(255,255,255,.10),rgba(32,200,181,.07));padding:.78rem .85rem;box-shadow:inset 0 1px 0 rgba(255,255,255,.06); }
    .system-card span { display:block;color:#81a3b2!important;font-size:.61rem;font-weight:800;letter-spacing:.12em;margin-bottom:.25rem; }
    .system-card strong { display:block;color:#f3ffff!important;font:800 1.08rem Manrope;letter-spacing:-.02em;line-height:1.2; }
    .system-card small { display:block;color:#9bb8c3!important;font-size:.68rem;line-height:1.35;margin-top:.16rem; }
    .pipe { display:grid;grid-template-columns:1.4rem 1fr;gap:.45rem;font-size:.82rem;font-weight:600;margin:.9rem 0; }
    .pipe span { color:#93acb8; }
    .hero { position:relative;isolation:isolate;overflow:hidden;margin:.2rem 0 1.4rem;padding:1.25rem 1.4rem;border:1px solid rgba(190,229,226,.72);border-radius:1rem;background:linear-gradient(120deg,rgba(255,255,255,.78),rgba(224,251,246,.58));box-shadow:0 16px 38px rgba(24,95,108,.06);animation:heroReveal .7s cubic-bezier(.2,.8,.2,1) both; }
    .hero::before { content:"";position:absolute;z-index:-1;width:17rem;height:17rem;border-radius:50%;right:-5rem;top:-8rem;background:conic-gradient(from 90deg,rgba(25,196,179,.36),rgba(10,130,168,.08),rgba(76,230,194,.32));filter:blur(10px);animation:auroraOrbit 9s linear infinite; }
    .hero::after { content:"";position:absolute;z-index:-1;inset:0;background:linear-gradient(105deg,transparent 20%,rgba(255,255,255,.72) 45%,transparent 68%);transform:translateX(-130%);animation:heroSweep 6s 1.2s ease-in-out infinite; }
    .tech-orbit { position:absolute;right:2.2rem;top:50%;width:7rem;height:7rem;transform:translateY(-50%);border:1px solid rgba(17,174,164,.34);border-radius:50%;animation:orbitSpin 9s linear infinite; }
    .tech-orbit::before,.tech-orbit::after { content:"";position:absolute;border-radius:50%;background:#20c8b5;box-shadow:0 0 18px rgba(32,200,181,.8); }
    .tech-orbit::before { width:.65rem;height:.65rem;left:50%;top:-.35rem; }
    .tech-orbit::after { width:.45rem;height:.45rem;right:-.22rem;top:50%; }
    .tech-core { position:absolute;inset:1.4rem;border:1px dashed rgba(8,127,159,.45);border-radius:50%;display:grid;place-items:center;color:#078f8a;font:800 .68rem Manrope;letter-spacing:.1em;animation:orbitReverse 6s linear infinite; }
    .eyebrow { color:#078f8a;font-size:.69rem;font-weight:800;letter-spacing:.13em;text-transform:uppercase; }
    .hero h1 { font-size:2.25rem;margin:.35rem 0 .35rem;color:#102a43; }
    .hero p { color:#6f8596;max-width:700px;margin:0; }
    .upload-shell { border:1px solid var(--line);border-radius:1rem;background:rgba(255,255,255,.72);padding:1rem 1.15rem;box-shadow:0 10px 28px rgba(23,66,89,.05); }
    .result-banner { position:relative;overflow:hidden;border:1px solid #cceee8;border-radius:1rem;background:linear-gradient(110deg,#ecfcf8,#f2fbfb);padding:1.25rem 1.5rem;margin:1rem 0;animation:resultReveal .65s cubic-bezier(.2,.8,.2,1) both; }
    .result-banner::after { content:"";position:absolute;inset:-60% auto -60% -30%;width:20%;background:linear-gradient(90deg,transparent,rgba(255,255,255,.8),transparent);transform:skewX(-18deg);animation:resultShine 2.2s .4s ease-out 1; }
    .result-banner .small { color:#078e87;font-size:.66rem;font-weight:800;letter-spacing:.13em; }
    .result-banner .big { color:#102a43;font:800 2.15rem Manrope;margin:.25rem 0;letter-spacing:-.045em;text-shadow:0 8px 22px rgba(8,127,159,.10); }
    .signal { border-left:2px solid #20c4b3;background:rgba(255,255,255,.72);border-radius:.65rem;padding:.72rem .85rem;margin:.55rem 0;color:#60798b;font-size:.82rem;animation:signalSlide .5s cubic-bezier(.2,.8,.2,1) both;transition:transform .2s ease,box-shadow .2s ease; }
    .signal:hover { transform:translateX(5px);box-shadow:0 8px 20px rgba(25,150,140,.10); }
    .signal b { color:#0b8f88;margin-right:.7rem; }
    [data-testid="stMetric"] { border:1px solid var(--line);background:rgba(255,255,255,.84);padding:1rem;border-radius:.85rem;box-shadow:0 8px 20px rgba(25,69,90,.04);animation:metricRise .55s cubic-bezier(.2,.8,.2,1) both;transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease; }
    [data-testid="stMetric"]:hover { transform:translateY(-4px);box-shadow:0 14px 28px rgba(25,105,110,.11);border-color:#bce5df; }
    [data-testid="stMetricLabel"] { color:#718799; }
    [data-testid="stMetricLabel"] p { font-size:.88rem!important;font-weight:600!important;letter-spacing:.01em; }
    [data-testid="stMetricValue"] { color:#142e43;font-family:"Manrope",sans-serif;font-size:2rem!important;font-weight:800!important;letter-spacing:-.04em;line-height:1.12; }
    [data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] { animation-delay:.08s; }
    [data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] { animation-delay:.16s; }
    [data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] { animation-delay:.24s; }
    .notice { border:1px solid #eddcae;background:#fffaf0;color:#7a6533;padding:.85rem 1rem;border-radius:.75rem;font-size:.78rem;margin-top:1rem; }
    .analysis-loader { position:relative;overflow:hidden;border:1px solid #bfe9e3;border-radius:1rem;padding:1.2rem 1.35rem;margin:1rem 0;background:linear-gradient(110deg,#eefbf9,#f8ffff,#e7f8f6);background-size:220% 100%;color:#087f87;font:700 1rem Manrope;box-shadow:0 14px 34px rgba(16,150,145,.10);animation:loaderBreathe 1.7s ease-in-out infinite,loaderGradient 2.2s linear infinite; }
    .analysis-loader::before { content:"";display:inline-block;width:.72rem;height:.72rem;margin-right:.7rem;border-radius:50%;background:#20c8b5;box-shadow:0 0 0 0 rgba(32,200,181,.45);animation:loaderPulse 1.25s ease-out infinite; }
    .analysis-loader::after { content:"";position:absolute;inset:0;transform:translateX(-125%);background:linear-gradient(100deg,transparent 30%,rgba(255,255,255,.88) 50%,transparent 70%);animation:loaderShimmer 1.35s ease-in-out infinite; }
    .quality-grid { display:grid;grid-template-columns:repeat(2,1fr);gap:.65rem;margin-top:.75rem; }
    .quality-chip { position:relative;overflow:hidden;border:1px solid #d5ebe8;border-radius:.7rem;background:rgba(255,255,255,.8);padding:.7rem .78rem;animation:metricRise .5s ease both; }
    .quality-chip { transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease; }
    .quality-chip:hover { transform:translateY(-4px) scale(1.015);border-color:#80d8cc;box-shadow:0 13px 25px rgba(15,126,130,.12); }
    .quality-chip::after { content:"";position:absolute;inset:auto 0 0;height:2px;background:linear-gradient(90deg,#087f9f,#20c8b5,#86f0db);animation:qualityFlow 2.5s linear infinite;background-size:200% 100%; }
    .quality-chip small { display:block;color:#78909f;font-size:.65rem;text-transform:uppercase;letter-spacing:.08em; }
    .quality-chip strong { display:block;color:#17384b;font:800 1rem Manrope;margin-top:.18rem; }
    .risk-panel { display:grid;grid-template-columns:10.5rem 1fr;gap:1.35rem;align-items:center;border:1px solid #cdece7;border-radius:1rem;background:linear-gradient(120deg,rgba(255,255,255,.9),rgba(232,252,248,.78));padding:1rem 1.25rem;margin:.75rem 0 1.1rem;box-shadow:0 16px 35px rgba(15,126,130,.07);animation:resultReveal .65s ease both; }
    .risk-ring { --risk:0%;position:relative;width:8.5rem;height:8.5rem;border-radius:50%;display:grid;place-items:center;background:conic-gradient(#20c8b5 var(--risk),#dceceb 0);animation:ringReveal 1.1s cubic-bezier(.2,.8,.2,1) both,ringGlow 2.4s 1.1s ease-in-out infinite; }
    .risk-ring::before { content:"";position:absolute;inset:.65rem;border-radius:50%;background:#f9ffff;box-shadow:inset 0 0 22px rgba(20,174,163,.08); }
    .risk-ring strong { position:relative;z-index:1;color:#102f42;font:800 1.55rem Manrope; }
    .risk-copy .tag { color:#078f8a;font-size:.67rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase; }
    .risk-copy h3 { margin:.25rem 0 .3rem;font-size:1.45rem; }
    .risk-copy p { margin:0;color:#698292;font-size:.86rem; }
    .model-live { display:inline-flex;align-items:center;gap:.48rem;border:1px solid #bdeae3;border-radius:999px;background:#effcf9;color:#087f83;padding:.38rem .68rem;font-size:.72rem;font-weight:700; }
    .model-live::before { content:"";width:.46rem;height:.46rem;border-radius:50%;background:#20c8b5;animation:livePulse 1.5s ease-out infinite; }
    .analysis-stage { position:relative;overflow:hidden;border:1px solid #9de0d5;border-radius:1rem;background:radial-gradient(circle at 85% 10%,rgba(44,229,199,.22),transparent 35%),linear-gradient(120deg,#ecfffb,#f7ffff);padding:1.05rem 1.2rem;margin:.8rem 0 .65rem;box-shadow:0 18px 42px rgba(12,133,139,.13);animation:stageEnter .42s cubic-bezier(.2,.8,.2,1) both,stageGlow 1.8s ease-in-out infinite; }
    .analysis-stage::after { content:"";position:absolute;inset:0;background:linear-gradient(105deg,transparent 28%,rgba(255,255,255,.92) 48%,transparent 68%);transform:translateX(-130%);animation:loaderShimmer 1.25s ease-in-out infinite; }
    .analysis-stage .stage-kicker { color:#078f8a;font-size:.64rem;font-weight:800;letter-spacing:.13em; }
    .analysis-stage .stage-title { color:#102f42;font:800 1.12rem Manrope;margin:.28rem 0 .18rem; }
    .analysis-stage .stage-copy { color:#6b8493;font-size:.78rem; }
    [data-testid="stProgress"] > div > div { background:linear-gradient(90deg,#087f9f,#24d1bb,#83f4df)!important;background-size:200% 100%;animation:buttonFlow 1.4s linear infinite; }
    .footer { color:#89a0ad;text-align:center;font-size:.7rem;margin-top:2rem;padding-top:1rem;border-top:1px solid var(--line); }
    .model-map { margin:1rem 0;border:1px solid #bfe5df;border-radius:1rem;background:linear-gradient(145deg,#fbffff,#ebfaf7);padding:1rem;box-shadow:0 14px 34px rgba(13,91,105,.09);overflow:hidden; }
    .model-map svg { width:100%;height:auto;display:block; }
    .model-map .stage { fill:#fff;stroke:#8fd6cb;stroke-width:2;filter:drop-shadow(0 5px 7px rgba(13,91,105,.08)); }
    .model-map .stage-title { fill:#12384b;font:800 15px Manrope; }
    .model-map .stage-copy { fill:#66818e;font:600 10px "DM Sans"; }
    .model-map .flow { fill:none;stroke:#13a99f;stroke-width:3;stroke-linecap:round;marker-end:url(#flowArrow);stroke-dasharray:10 7;animation:graphFlow 2.1s linear infinite; }
    .model-map .graph-edge { stroke:#27aaa0;stroke-width:3;opacity:.8; }
    .model-map .attention-edge { stroke:#7c65d7;stroke-width:2;stroke-dasharray:5 4;opacity:.7;animation:attentionPulse 2s ease-in-out infinite; }
    .model-map .graph-node { fill:#e8fffa;stroke:#078f88;stroke-width:3;filter:drop-shadow(0 4px 5px rgba(7,143,136,.18)); }
    .model-map .node-number { fill:#075a67;font:800 13px Manrope;text-anchor:middle;dominant-baseline:middle; }
    .model-map .node-label { fill:#35596a;font:700 9px "DM Sans";text-anchor:middle; }
    .model-map .cls-node { fill:#f1edff;stroke:#7058c5;stroke-width:3; }
    .model-map .legend { display:flex;flex-wrap:wrap;gap:.55rem 1.2rem;margin-top:.7rem;color:#4e6e7c;font-size:.72rem;font-weight:700; }
    .model-map .legend span { display:flex;align-items:center;gap:.38rem; }
    .model-map .legend i { width:1.4rem;border-top:3px solid #27aaa0; }
    .model-map .legend i.attn { border-top:2px dashed #7c65d7; }
    .model-map .legend b { display:inline-grid;place-items:center;width:1rem;height:1rem;border:2px solid #078f88;border-radius:50%;background:#e8fffa;color:#075a67;font-size:.55rem; }
    .graph-explain { display:grid;grid-template-columns:repeat(4,1fr);gap:.65rem;margin:.75rem 0 1rem; }
    .graph-explain div { border:1px solid #d2e9e5;border-radius:.75rem;background:rgba(255,255,255,.86);padding:.72rem;transition:transform .2s ease,box-shadow .2s ease; }
    .graph-explain div:hover { transform:translateY(-3px);box-shadow:0 10px 24px rgba(13,116,121,.12); }
    .graph-explain strong { display:block;color:#0a7f7b;font:800 .75rem Manrope;margin-bottom:.2rem; }
    .graph-explain span { color:#607b89;font-size:.68rem;line-height:1.35; }
    [data-testid="stFileUploader"] { transition:transform .25s ease,filter .25s ease; }
    [data-testid="stFileUploader"]:hover { transform:translateY(-2px);filter:drop-shadow(0 10px 18px rgba(15,137,141,.10)); }
    [data-testid="stFileUploader"] button { background:linear-gradient(135deg,#eafffb,#d4f7f0)!important;color:#075663!important;border:1px solid #72d4c6!important;border-radius:.68rem!important;font-weight:800!important;box-shadow:0 6px 16px rgba(13,122,125,.13)!important; }
    [data-testid="stFileUploader"] button:hover { background:linear-gradient(135deg,#d9fff7,#bff3e8)!important;color:#043e49!important;border-color:#32bbaa!important;box-shadow:0 9px 20px rgba(13,122,125,.20)!important;transform:translateY(-1px); }
    [data-testid="stFileUploader"] button p { color:inherit!important;font-weight:800!important; }
    [data-testid="stDownloadButton"] button { background:linear-gradient(90deg,#e8fffa,#c9f5eb)!important;color:#064f5a!important;border:1px solid #58caba!important;border-radius:.7rem!important;font-weight:800!important;box-shadow:0 8px 20px rgba(8,127,159,.14)!important;transition:transform .2s ease,box-shadow .2s ease,background .2s ease!important; }
    [data-testid="stDownloadButton"] button:hover { background:linear-gradient(90deg,#d4fff6,#aeeadd)!important;color:#033b45!important;border-color:#22aa9b!important;transform:translateY(-2px);box-shadow:0 12px 25px rgba(8,127,159,.23)!important; }
    [data-testid="stDownloadButton"] button p,[data-testid="stDownloadButton"] button span { color:inherit!important;font-weight:800!important; }
    [data-testid="stImage"] { position:relative;overflow:hidden;border-radius:.85rem;animation:imageReveal .6s cubic-bezier(.2,.8,.2,1) both;box-shadow:0 16px 34px rgba(9,50,70,.13); }
    [data-testid="stVegaLiteChart"] { border:1px solid #d6ebe8;border-radius:1rem;background:rgba(255,255,255,.78);padding:.45rem;box-shadow:0 10px 26px rgba(13,91,105,.06);transition:transform .25s ease,box-shadow .25s ease,border-color .25s ease;animation:chartReveal .65s .12s ease both; }
    [data-testid="stVegaLiteChart"]:hover { transform:translateY(-4px);border-color:#8bd9ce;box-shadow:0 18px 36px rgba(13,116,121,.14); }
    .precision-chart { position:relative;overflow:hidden;border:1px solid #cce9e5;border-radius:1rem;background:linear-gradient(145deg,rgba(255,255,255,.96),rgba(235,253,249,.9));padding:1.05rem 1.1rem 1rem;box-shadow:0 14px 32px rgba(13,91,105,.08);animation:chartReveal .65s .1s ease both;transition:transform .25s ease,box-shadow .25s ease; }
    .precision-chart:hover { transform:translateY(-4px);box-shadow:0 20px 42px rgba(13,116,121,.15); }
    .chart-scale { display:flex;justify-content:space-between;color:#8297a4;font-size:.62rem;margin:0 0 .7rem 8.4rem; }
    .probability-row { display:grid;grid-template-columns:7.6rem 1fr 3.6rem;gap:.7rem;align-items:center;margin:.9rem 0; }
    .probability-row .row-label { color:#39576a;font-size:.75rem;font-weight:700;line-height:1.15; }
    .probability-track { position:relative;height:1.35rem;border-radius:999px;background:repeating-linear-gradient(90deg,#e8f2f2 0,#e8f2f2 calc(20% - 1px),#cfdfe1 calc(20% - 1px),#cfdfe1 20%);box-shadow:inset 0 2px 5px rgba(10,68,78,.08);overflow:visible; }
    .probability-track::after { content:"";position:absolute;z-index:3;left:35%;top:-.34rem;width:2px;height:2.03rem;background:#e29a32;box-shadow:0 0 0 3px rgba(226,154,50,.12); }
    .probability-fill { position:absolute;z-index:2;left:0;top:0;bottom:0;width:var(--value);border-radius:999px;transform-origin:left;animation:barGrow 1.25s cubic-bezier(.18,.82,.24,1) both,barGlow 2.6s 1.25s ease-in-out infinite; }
    .probability-fill.current { background:linear-gradient(90deg,#076f91,#17a6b1); }
    .probability-fill.future { background:linear-gradient(90deg,#0eaa9c,#52ddc8);animation-delay:.16s,1.4s; }
    .probability-value { color:#113649;font:800 .88rem Manrope;text-align:right; }
    .threshold-key { display:flex;align-items:center;gap:.42rem;margin:.35rem 0 0 8.3rem;color:#8d642c;font-size:.65rem;font-weight:700; }
    .threshold-key i { width:1.1rem;border-top:2px dashed #e29a32; }
    .chart-summary { display:grid;grid-template-columns:repeat(2,1fr);gap:.55rem;margin-top:.9rem; }
    .chart-summary div { border:1px solid #d9ece9;border-radius:.65rem;background:rgba(255,255,255,.7);padding:.62rem .7rem;color:#6d8492;font-size:.68rem; }
    .chart-summary strong { display:block;color:#123a4d;font:800 .9rem Manrope;margin-top:.12rem; }
    .trajectory-card { display:grid;grid-template-columns:10.5rem 1fr;gap:1rem;align-items:center;position:relative;overflow:hidden;border:1px solid #c6e9e3;border-radius:1rem;background:radial-gradient(circle at 8% 10%,rgba(32,200,181,.16),transparent 32%),linear-gradient(145deg,#fbffff,#eafaf7);padding:1rem;box-shadow:0 16px 36px rgba(13,91,105,.09);animation:chartReveal .65s .1s ease both;transition:transform .25s ease,box-shadow .25s ease; }
    .trajectory-card:hover { transform:translateY(-4px);box-shadow:0 22px 46px rgba(13,116,121,.16); }
    .gauge-side { text-align:center; }
    .forecast-gauge { --gauge:0%;position:relative;width:8.4rem;height:8.4rem;margin:auto;border-radius:50%;display:grid;place-items:center;background:conic-gradient(from -90deg,#17b9aa 0 var(--gauge),#d9e9e8 var(--gauge) 100%);animation:gaugeReveal 1.15s cubic-bezier(.18,.82,.24,1) both,gaugeAura 2.8s 1.15s ease-in-out infinite; }
    .forecast-gauge::before { content:"";position:absolute;inset:.72rem;border-radius:50%;background:linear-gradient(145deg,#fff,#effaf8);box-shadow:inset 0 0 18px rgba(14,135,137,.08); }
    .gauge-value { position:relative;z-index:2;color:#102f42;font:800 1.48rem Manrope;line-height:1; }
    .gauge-value small { display:block;color:#73909c;font:700 .58rem "DM Sans";letter-spacing:.08em;margin-top:.38rem; }
    .gauge-risk { display:inline-block;margin-top:.65rem;border:1px solid #bde7df;border-radius:999px;background:#f3fffc;color:#087f83;padding:.28rem .56rem;font-size:.66rem;font-weight:800; }
    .timeline-side { min-width:0; }
    .timeline-heading { display:flex;align-items:flex-end;justify-content:space-between;gap:.7rem;margin-bottom:.35rem; }
    .timeline-heading strong { color:#18394c;font:800 .92rem Manrope; }
    .timeline-heading span { color:#078f88;font-size:.67rem;font-weight:800; }
    .trajectory-svg { display:block;width:100%;height:auto;min-height:12rem;overflow:visible; }
    .trajectory-svg .grid { stroke:#dcebea;stroke-width:1;stroke-dasharray:3 5; }
    .trajectory-svg .axis-label { fill:#8298a4;font:600 10px "DM Sans"; }
    .trajectory-svg .risk-zone { fill:rgba(226,154,50,.075); }
    .trajectory-svg .threshold { stroke:#e29a32;stroke-width:2;stroke-dasharray:7 6; }
    .trajectory-svg .threshold-label { fill:#9a6725;font:700 10px "DM Sans"; }
    .trajectory-svg .trajectory-area { fill:url(#trajectoryFill);opacity:0;animation:areaReveal .8s .65s ease forwards; }
    .trajectory-svg .trajectory-line { fill:none;stroke:url(#trajectoryStroke);stroke-width:5;stroke-linecap:round;stroke-dasharray:700;stroke-dashoffset:700;animation:drawTrajectory 1.35s .25s cubic-bezier(.2,.8,.2,1) forwards;filter:drop-shadow(0 5px 6px rgba(19,173,164,.22)); }
    .trajectory-svg .node { stroke:#fff;stroke-width:4;transform-box:fill-box;transform-origin:center;animation:nodePop .55s 1.25s cubic-bezier(.2,1.5,.3,1) both; }
    .trajectory-svg .node.future { animation-delay:1.42s; }
    .trajectory-svg .node-label { fill:#17384b;font:800 11px Manrope;opacity:0;animation:labelReveal .45s 1.48s ease forwards; }
    .trajectory-svg .time-label { fill:#607b89;font:700 10px "DM Sans"; }
    .trajectory-footer { display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;margin-top:.25rem; }
    .trajectory-footer div { border:1px solid #d8ebe8;border-radius:.62rem;background:rgba(255,255,255,.72);padding:.5rem .58rem;color:#708793;font-size:.62rem; }
    .trajectory-footer strong { display:block;color:#163b4d;font:800 .78rem Manrope;margin-top:.1rem; }
    .alignment-card { min-height:7.4rem;border:1px solid #d7e7eb;border-radius:1rem;background:rgba(255,255,255,.9);padding:1rem 1.15rem;box-shadow:0 8px 22px rgba(12,70,86,.04); }
    .alignment-card .metric-label { color:#71899a;font-size:.78rem;font-weight:700;margin-bottom:.5rem; }
    .alignment-card .metric-value { color:#102f42;font:800 clamp(1.18rem,2vw,1.65rem) Manrope;line-height:1.15;white-space:normal;overflow-wrap:anywhere; }
    .chart-zoom-note { color:#718995;font-size:.62rem;font-weight:700;margin:.1rem 0 .25rem;text-align:right; }
    .people-chart { position:relative;overflow:hidden;border:1px solid #c6e9e3;border-radius:1rem;background:radial-gradient(circle at 50% -10%,rgba(32,200,181,.18),transparent 44%),linear-gradient(145deg,#fbffff,#eafaf7);padding:1rem 1.05rem;box-shadow:0 16px 36px rgba(13,91,105,.09);animation:chartReveal .65s ease both;transition:transform .25s ease,box-shadow .25s ease; }
    .people-chart:hover { transform:translateY(-4px);box-shadow:0 22px 46px rgba(13,116,121,.16); }
    .plain-guide { display:flex;align-items:center;justify-content:center;gap:.45rem;border:1px solid #cfeae5;border-radius:999px;background:rgba(255,255,255,.82);color:#496876;padding:.4rem .7rem;margin:0 auto .9rem;width:max-content;max-width:100%;font-size:.7rem;font-weight:700; }
    .plain-guide b { color:#078f88; }
    .bar-comparison { display:grid;grid-template-columns:1fr 6.2rem 1fr;gap:.7rem;align-items:end;position:relative;min-height:15.8rem; }
    .simple-bar-card { text-align:center;min-width:0; }
    .simple-value { color:#12364a;font:800 1.45rem Manrope;margin-bottom:.35rem; }
    .simple-stage { position:relative;width:5.4rem;height:10.5rem;margin:auto;border:1px solid #d3e7e5;border-radius:.85rem .85rem .45rem .45rem;background:repeating-linear-gradient(to top,#edf5f4 0,#edf5f4 calc(25% - 1px),#dbe9e8 calc(25% - 1px),#dbe9e8 25%);overflow:hidden;box-shadow:inset 0 4px 10px rgba(13,76,87,.05); }
    .simple-fill { position:absolute;left:.45rem;right:.45rem;bottom:0;height:var(--height);border-radius:.55rem .55rem .18rem .18rem;transform-origin:bottom;animation:growColumn 1.25s cubic-bezier(.18,.82,.24,1) both;box-shadow:0 0 20px rgba(15,155,159,.2);overflow:hidden; }
    .simple-fill::after { content:"";position:absolute;inset:0;background:linear-gradient(105deg,transparent 20%,rgba(255,255,255,.55) 48%,transparent 72%);transform:translateX(-130%);animation:columnShine 2.2s 1.1s ease-in-out infinite; }
    .simple-fill.now { background:linear-gradient(to top,#076f91,#28b3ba); }
    .simple-fill.future { background:linear-gradient(to top,var(--future-dark),var(--future-light));animation-delay:.18s; }
    .simple-label { color:#173b4d;font:800 .82rem Manrope;margin-top:.48rem; }
    .simple-sublabel { color:#7a919d;font-size:.64rem;margin-top:.1rem; }
    .change-center { align-self:center;text-align:center;animation:changePop .65s 1.1s cubic-bezier(.2,1.5,.3,1) both; }
    .change-arrow { color:#0b958d;font:900 2.25rem Manrope;line-height:1;animation:arrowFloat 1.9s 1.7s ease-in-out infinite; }
    .change-center strong { display:block;color:#163b4d;font:800 .76rem Manrope;margin-top:.28rem; }
    .change-center small { display:block;color:#78909d;font-size:.59rem;line-height:1.25;margin-top:.16rem; }
    .simple-threshold { position:absolute;z-index:4;left:0;right:0;bottom:calc(2.08rem + 3.675rem);border-top:2px dashed #e29a32;pointer-events:none; }
    .simple-threshold span { position:absolute;right:0;bottom:.24rem;border-radius:.35rem;background:#fff8ec;color:#95631f;padding:.16rem .35rem;font-size:.57rem;font-weight:800; }
    .plain-result { display:flex;align-items:center;justify-content:center;gap:.45rem;margin-top:.8rem;color:#486976;font-size:.7rem;text-align:center; }
    .plain-result strong { color:#123b4e; }
    .easy-line-card { position:relative;overflow:hidden;border:1px solid #c6e9e3;border-radius:1rem;background:radial-gradient(circle at 85% 5%,rgba(32,200,181,.18),transparent 38%),linear-gradient(145deg,#fbffff,#eafaf7);padding:.85rem .9rem .75rem;box-shadow:0 16px 36px rgba(13,91,105,.09);animation:chartReveal .65s ease both;transition:transform .25s ease,box-shadow .25s ease; }
    .easy-line-card:hover { transform:translateY(-4px);box-shadow:0 22px 46px rgba(13,116,121,.16); }
    .easy-line-guide { display:flex;justify-content:space-between;align-items:center;gap:.6rem;color:#66818f;font-size:.66rem;margin:0 .25rem .25rem; }
    .easy-line-guide strong { color:#087f83;font-size:.72rem; }
    .easy-line-svg { display:block;width:100%;height:auto;min-height:14rem;overflow:visible; }
    .easy-line-svg .easy-grid { stroke:#d9e9e8;stroke-width:1;stroke-dasharray:3 6; }
    .easy-line-svg .easy-axis { fill:#8298a4;font:600 10px "DM Sans"; }
    .easy-line-svg .easy-zone { fill:rgba(226,154,50,.075); }
    .easy-line-svg .easy-threshold { stroke:#e29a32;stroke-width:2;stroke-dasharray:7 6; }
    .easy-line-svg .easy-threshold-text { fill:#966520;font:800 10px "DM Sans"; }
    .easy-line-svg .easy-area { fill:url(#easyArea);opacity:0;animation:areaReveal .7s .75s ease forwards; }
    .easy-line-svg .easy-line { fill:none;stroke:url(#easyStroke);stroke-width:6;stroke-linecap:round;stroke-dasharray:600;stroke-dashoffset:600;animation:drawTrajectory 1.25s .25s cubic-bezier(.2,.8,.2,1) forwards;filter:drop-shadow(0 6px 7px rgba(18,165,157,.26)); }
    .easy-line-svg .easy-point { stroke:#fff;stroke-width:5;transform-box:fill-box;transform-origin:center;animation:nodePop .55s 1.15s cubic-bezier(.2,1.5,.3,1) both;filter:drop-shadow(0 5px 7px rgba(11,110,122,.25)); }
    .easy-line-svg .easy-point.future { animation-delay:1.35s; }
    .easy-line-svg .easy-value { fill:#12384b;font:800 14px Manrope;opacity:0;animation:labelReveal .4s 1.5s ease forwards; }
    .easy-line-svg .easy-time { fill:#496976;font:800 11px "DM Sans"; }
    .easy-change-pill { display:flex;align-items:center;justify-content:center;gap:.4rem;width:max-content;max-width:100%;margin:.1rem auto .55rem;border:1px solid #bde7df;border-radius:999px;background:rgba(255,255,255,.86);color:#436673;padding:.38rem .62rem;font-size:.67rem;animation:changePop .6s 1.1s cubic-bezier(.2,1.5,.3,1) both; }
    .easy-change-pill b { color:#0b8f88;font:800 .76rem Manrope; }
    [data-baseweb="tab"] { transition:color .2s ease,background .2s ease,transform .2s ease!important;border-radius:.55rem .55rem 0 0; }
    [data-baseweb="tab"]:hover { color:#078f8a!important;background:rgba(32,200,181,.08)!important;transform:translateY(-2px); }
    [data-testid="stImage"]::after { content:"";position:absolute;pointer-events:none;left:0;right:0;height:3px;top:-8%;background:linear-gradient(90deg,transparent,#45f5d4 18%,#d8fff8 50%,#45f5d4 82%,transparent);box-shadow:0 0 18px 5px rgba(69,245,212,.38);animation:xrayScan 3.2s ease-in-out infinite; }
    [data-testid="stSkeleton"] { border-radius:1rem!important;overflow:hidden;filter:hue-rotate(125deg) saturate(1.25);box-shadow:0 14px 34px rgba(16,150,145,.10); }
    .stButton > button { border-radius:.7rem;font-weight:700;min-height:2.8rem;transition:transform .2s ease,box-shadow .2s ease,filter .2s ease; }
    .stButton > button { position:relative;overflow:hidden; }
    .stButton > button::after { content:"";position:absolute;inset:0;background:linear-gradient(110deg,transparent 25%,rgba(255,255,255,.36) 50%,transparent 75%);transform:translateX(-125%);transition:transform .6s ease; }
    .stButton > button:hover::after { transform:translateX(125%); }
    .stButton > button[kind="primary"] { border:0;background:linear-gradient(90deg,#087f9f,#16b9aa,#087f9f);background-size:200% auto;animation:buttonFlow 4s linear infinite;box-shadow:0 8px 20px rgba(8,127,159,.18); }
    .stButton > button[kind="primary"]:hover { transform:translateY(-2px);box-shadow:0 13px 26px rgba(8,127,159,.27);filter:saturate(1.08); }
    @keyframes ambientShift { 0%,100%{background-position:0% 0%}50%{background-position:100% 35%} }
    @keyframes gridDrift { to{background-position:44px 44px} }
    @keyframes auroraOrbit { to{transform:rotate(360deg) scale(1.08)} }
    @keyframes heroSweep { 0%,45%{transform:translateX(-130%)}70%,100%{transform:translateX(130%)} }
    @keyframes orbitSpin { to{transform:translateY(-50%) rotate(360deg)} }
    @keyframes orbitReverse { to{transform:rotate(-360deg)} }
    @keyframes heroReveal { from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none} }
    @keyframes brandPulse { 0%,100%{box-shadow:0 0 0 0 rgba(32,200,181,.12)}50%{box-shadow:0 0 0 7px rgba(32,200,181,0)} }
    @keyframes imageReveal { from{opacity:0;transform:scale(.975);filter:blur(3px)}to{opacity:1;transform:none;filter:none} }
    @keyframes xrayScan { 0%{top:-8%;opacity:0}12%{opacity:1}82%{opacity:.9}100%{top:108%;opacity:0} }
    @keyframes resultReveal { from{opacity:0;transform:translateY(18px) scale(.985)}to{opacity:1;transform:none} }
    @keyframes resultShine { to{left:125%} }
    @keyframes metricRise { from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none} }
    @keyframes signalSlide { from{opacity:0;transform:translateX(-12px)}to{opacity:1;transform:none} }
    @keyframes buttonFlow { to{background-position:200% center} }
    @keyframes loaderBreathe { 50%{box-shadow:0 18px 42px rgba(16,190,174,.18);transform:translateY(-2px)} }
    @keyframes loaderGradient { to{background-position:220% center} }
    @keyframes loaderPulse { to{box-shadow:0 0 0 12px rgba(32,200,181,0)} }
    @keyframes loaderShimmer { to{transform:translateX(125%)} }
    @keyframes qualityFlow { to{background-position:200% center} }
    @keyframes ringReveal { from{clip-path:circle(0 at 50% 50%);transform:rotate(-35deg) scale(.8)}to{clip-path:circle(75% at 50% 50%);transform:none} }
    @keyframes ringGlow { 50%{box-shadow:0 0 0 7px rgba(32,200,181,.08),0 0 34px rgba(32,200,181,.22)} }
    @keyframes livePulse { to{box-shadow:0 0 0 10px rgba(32,200,181,0)} }
    @keyframes stageEnter { from{opacity:0;transform:translateY(12px) scale(.985)}to{opacity:1;transform:none} }
    @keyframes stageGlow { 50%{box-shadow:0 20px 46px rgba(21,191,175,.22),0 0 0 4px rgba(32,200,181,.05)} }
    @keyframes chartReveal { from{opacity:0;transform:translateY(14px) scale(.985)}to{opacity:1;transform:none} }
    @keyframes barGrow { from{width:0;filter:saturate(.6)}to{width:var(--value);filter:saturate(1)} }
    @keyframes barGlow { 50%{filter:brightness(1.08);box-shadow:0 0 18px rgba(32,200,181,.32)} }
    @keyframes gaugeReveal { from{clip-path:circle(0 at 50% 50%);transform:rotate(-30deg) scale(.8)}to{clip-path:circle(75% at 50% 50%);transform:none} }
    @keyframes gaugeAura { 50%{box-shadow:0 0 0 8px rgba(32,200,181,.07),0 0 30px rgba(32,200,181,.2)} }
    @keyframes drawTrajectory { to{stroke-dashoffset:0} }
    @keyframes areaReveal { to{opacity:1} }
    @keyframes nodePop { from{opacity:0;transform:scale(0)}to{opacity:1;transform:scale(1)} }
    @keyframes labelReveal { from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none} }
    @keyframes growColumn { from{height:0;filter:saturate(.6)}to{height:var(--height);filter:saturate(1)} }
    @keyframes columnShine { to{transform:translateX(130%)} }
    @keyframes changePop { from{opacity:0;transform:scale(.6)}to{opacity:1;transform:scale(1)} }
    @keyframes arrowFloat { 50%{transform:translateY(-5px);text-shadow:0 8px 16px rgba(18,170,159,.25)} }
    @keyframes graphFlow { to { stroke-dashoffset:-34; } }
    @keyframes attentionPulse { 0%,100%{opacity:.35}50%{opacity:.95} }
    @media(max-width:800px){.block-container{padding:1rem}.hero h1{font-size:1.8rem}.tech-orbit{display:none}.quality-grid{grid-template-columns:1fr}.risk-panel,.trajectory-card{grid-template-columns:1fr;text-align:center}.risk-ring{margin:auto}.timeline-heading{text-align:left}.trajectory-footer{text-align:left}.graph-explain{grid-template-columns:1fr 1fr}}
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">KG</span>KneeGraph AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">RESEARCH WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown("### OA severity intelligence")
    st.caption("Graph-Transformer X-ray assessment trained with radiographic grades and longitudinal OAI clinical outcomes.")
    st.markdown('<div class="side-rule"></div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">PIPELINE</div>', unsafe_allow_html=True)
    for number, label in (("01","Radiographic features"),("02","Graph relationships"),("03","Multi-task assessment"),("04","Progression proxy")):
        st.markdown(f'<div class="pipe"><span>{number}</span>{label}</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-rule"></div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">SYSTEM</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="system-grid">'
        '<div class="system-card"><span>MODEL</span><strong>GT-KOA</strong><small>Graph Transformer for KOA analysis</small></div>'
        '<div class="system-card"><span>INPUT MODE</span><strong>X-ray only</strong><small>Automated image inference</small></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption("Research prototype · Image-only inference")

try:
    model, metadata = get_model()
except (FileNotFoundError, RuntimeError, ValueError) as error:
    st.error("The trained X-ray checkpoint could not be loaded.", icon=":material/error:")
    st.code(str(error), language="text")
    st.stop()

future_horizon_months = int(metadata.get("future_horizon_months", 24))

st.markdown(
    '<section class="hero"><div class="eyebrow">X-ray-only osteoarthritis intelligence</div>'
    '<h1>Graph Transformer for KOA Severity Analysis using Medical Images</h1>'
    '<p>Upload one knee radiograph for image-only OA severity assessment and a clinically supervised progression-risk proxy.</p>'
    '<div class="tech-orbit"><div class="tech-core">AI CORE</div></div></section>',
    unsafe_allow_html=True,
)

workspace, model_info = st.tabs(["Analysis workspace", "Model intelligence"])

with workspace:
    st.markdown('<div class="eyebrow">Step 01 • Imaging</div>', unsafe_allow_html=True)
    st.subheader("Knee X-ray")
    st.caption("Upload a cropped, single-knee AP/PA radiograph similar to the OAI training images.")
    with st.container(border=True):
        xray = st.file_uploader(
            "Knee X-ray image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            accept_multiple_files=False,
            label_visibility="collapsed",
            key="knee_xray_upload",
        )
        if xray is None:
            st.session_state.pop("xray_prediction", None)
            st.session_state.pop("prediction_image_signature", None)
        else:
            image_bytes = xray.getvalue()
            image_signature = hashlib.sha256(image_bytes).hexdigest()
            if st.session_state.get("prediction_image_signature") != image_signature:
                st.session_state.pop("xray_prediction", None)
        if xray is not None:
            preview, status = st.columns([1.15, 1], gap="large", vertical_alignment="center")
            with preview:
                st.image(xray, caption=xray.name, width="stretch")
            with status:
                quality = assess_image_quality(image_bytes)
                st.markdown('<span class="model-live">X-ray intelligence ready</span>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="quality-grid">'
                    f'<div class="quality-chip"><small>Technical quality</small><strong>{quality["status"]}</strong></div>'
                    f'<div class="quality-chip"><small>Contrast index</small><strong>{quality["contrast"]:.2f}</strong></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.caption("Automatic technical image check · not a diagnostic quality assessment")
        analyze = st.button(
            "Run OA analysis",
            type="primary",
            icon=":material/analytics:",
            disabled=xray is None,
            width="stretch",
        )

    loading_slot = st.empty()
    if analyze:
        try:
            stages = (
                (12, "Validating radiograph", "Checking contrast and image structure"),
                (38, "Encoding anatomical regions", "Extracting spatial knee features from the X-ray"),
                (68, "Propagating graph knowledge", "Connecting learned anatomical and clinical relationships"),
                (92, "Estimating OA progression", "Applying Transformer attention and multi-task assessment heads"),
            )
            with loading_slot.container():
                stage_card = st.empty()
                progress = st.progress(0, text="Initializing KneeGraph intelligence…")
                for percent, title, copy in stages:
                    stage_card.markdown(
                        f'<div class="analysis-stage"><div class="stage-kicker">ANALYSIS PHASE · {percent}%</div>'
                        f'<div class="stage-title">{title}</div><div class="stage-copy">{copy}</div></div>',
                        unsafe_allow_html=True,
                    )
                    progress.progress(percent, text=title)
                    time.sleep(0.28)
                st.session_state["xray_prediction"] = analyze_cached(image_bytes)
                st.session_state["prediction_image_signature"] = image_signature
                progress.progress(100, text="Analysis complete")
                stage_card.markdown(
                    '<div class="analysis-stage"><div class="stage-kicker">ANALYSIS COMPLETE · 100%</div>'
                    '<div class="stage-title">OA assessment ready</div>'
                    '<div class="stage-copy">Severity, alignment, pain, and progression-proxy outputs are ready.</div></div>',
                    unsafe_allow_html=True,
                )
                time.sleep(0.35)
            loading_slot.empty()
            st.toast("X-ray analysis complete", icon=":material/check_circle:")
        except Exception as error:
            loading_slot.empty()
            st.session_state.pop("xray_prediction", None)
            st.error(f"Prediction failed: {error}")

    result = st.session_state.get("xray_prediction")
    if result is not None:
        st.markdown("## Analysis result")
        severity_names = {
            0: "No radiographic OA",
            1: "Doubtful OA",
            2: "Mild OA",
            3: "Moderate OA",
            4: "Severe OA",
        }
        oa_severity = severity_names[result.estimated_kl_grade]
        progression_probability = result.future_effusion_probability
        progression_level = (
            "High" if progression_probability >= 0.65 else
            "Moderate" if progression_probability >= 0.35 else "Low"
        )
        st.markdown(
            f'<div class="result-banner"><div class="small">RADIOGRAPHIC OA SEVERITY</div>'
            f'<div class="big">{oa_severity}</div><div style="color:#698393;font-size:.8rem">'
            f'Image-only inference • estimated KL grade {result.estimated_kl_grade}/4</div></div>',
            unsafe_allow_html=True,
        )

        risk_percent = progression_probability * 100
        st.markdown(
            f'<div class="risk-panel"><div class="risk-ring" style="--risk:{risk_percent:.1f}%">'
            f'<strong>{risk_percent:.1f}%</strong></div><div class="risk-copy">'
            f'<div class="tag">Longitudinal clinical proxy</div><h3>{progression_level} progression signal</h3>'
            f'<p>The clinically supervised {future_horizon_months}-month proxy is {risk_percent:.1f}%. '
            f'Estimated pain trajectory: {result.pain_trajectory.lower()}.</p></div></div>',
            unsafe_allow_html=True,
        )

        first = st.columns(3)
        first[0].metric("Current KL grade", f"{result.estimated_kl_grade} / 4")
        first[1].metric("Current OA severity", oa_severity)
        first[2].metric(
            f"{future_horizon_months}-month progression proxy",
            f"{progression_probability:.1%}",
            help="A research proxy from the checkpoint's longitudinal clinical-effusion head; it is not a directly trained future KL-grade probability.",
        )
        second = st.columns(2)
        second[0].metric("Pain trajectory", result.pain_trajectory)
        second[1].metric("Suggested pathway", result.suggested_pathway)
        third = st.columns(2)
        third[0].metric("Latest pain score", f"{result.estimated_pain_score:.1f} / 10", help="Image-derived estimate.")
        third[1].metric("Progression-risk level", progression_level)
        effusion_cards = st.columns(3)
        effusion_cards[0].metric(
            "Current effusion probability",
            f"{result.current_effusion_probability:.1%}",
            help="Image-derived probability trained against same-visit OAI clinical effusion-presence labels.",
        )
        effusion_cards[1].metric(
            f"Future effusion probability · {future_horizon_months} months",
            f"{result.future_effusion_probability:.1%}",
            help="Longitudinal risk estimate trained against matched OAI clinical effusion-presence labels.",
        )
        effusion_cards[2].metric(
            "Ensemble agreement",
            result.ensemble_agreement,
            help=(
                f"Current fold spread ±{result.current_effusion_uncertainty:.1%}; "
                f"future fold spread ±{result.future_effusion_uncertainty:.1%}. "
                "Agreement measures consistency among ensemble members, not clinical certainty."
            ),
        )

        try:
            alignment = alignment_cached(image_bytes)
            alignment_cards = st.columns(3)
            alignment_cards[0].metric(
                "Estimated knee alignment angle",
                f'{alignment["alignment_deviation_degrees"]:.1f}°',
                help="Absolute difference between estimated femoral and tibial shaft centrelines in this cropped X-ray.",
            )
            alignment_cards[1].markdown(
                '<div class="alignment-card"><div class="metric-label">Alignment screening</div>'
                f'<div class="metric-value">{alignment["alignment_category"]}</div></div>',
                unsafe_allow_html=True,
            )
            alignment_cards[2].metric("Alignment confidence", alignment["technical_confidence"])
            st.caption(
                f'Image-plane direction: {alignment["image_direction"]}. This is a non-diagnostic cropped-image estimate, '
                "not a clinical hip–knee–ankle, varus/valgus, or rotational measurement."
            )
        except Exception as error:
            alignment = None
            st.warning(f"Knee alignment estimate unavailable: {error}")

        # Keep the chart full-width so its axis, labels and movement remain readable
        # on ordinary laptop screens as well as wide desktop displays.
        chart_col = st.container()
        signal_col = st.container()
        with chart_col:
            st.markdown("### Clinical progression-proxy timeline")
            st.caption(f"Change in the model's clinically supervised signal from now to {future_horizon_months} months")
            current_pct = max(0.0, min(100.0, result.current_effusion_probability * 100))
            future_pct = max(0.0, min(100.0, result.future_effusion_probability * 100))
            signed_change = future_pct - current_pct
            direction = "increase" if signed_change > 0 else "decrease" if signed_change < 0 else "no change"
            threshold_distance = future_pct - 35.0
            threshold_position = "above" if threshold_distance >= 0 else "below"
            future_dark, future_light = (
                ("#c85f37", "#f3a057") if future_pct >= 65
                else ("#c78c25", "#f1ca55") if future_pct >= 35
                else ("#0e9b90", "#50dfc9")
            )
            change_symbol = "↑" if signed_change > 0 else "↓" if signed_change < 0 else "→"
            line_action = "rises" if signed_change > 0 else "falls" if signed_change < 0 else "stays level"
            future_position = "above" if future_pct >= 35 else "below"
            # Use a clearly labelled adaptive axis so small but real changes remain visible.
            # The underlying probability values are unchanged; only the chart viewport is zoomed.
            spread = abs(future_pct - current_pct)
            chart_padding = max(8.0, spread * 0.75)
            axis_low = max(0.0, min(current_pct, future_pct) - chart_padding)
            axis_high = min(100.0, max(current_pct, future_pct) + chart_padding)
            if axis_high - axis_low < 20.0:
                centre = (axis_high + axis_low) / 2.0
                axis_low = max(0.0, centre - 10.0)
                axis_high = min(100.0, centre + 10.0)
            axis_span = max(axis_high - axis_low, 1.0)
            chart_y = lambda value: 220.0 - ((value - axis_low) / axis_span) * 180.0
            current_y = chart_y(current_pct)
            future_y = chart_y(future_pct)
            midpoint_pct = (current_pct + future_pct) / 2.0
            midpoint_y = chart_y(midpoint_pct)
            tick_values = [axis_high - (axis_span * index / 4.0) for index in range(5)]
            chart_token = image_signature[:8]
            st.markdown(
                '<div class="trajectory-card">'
                '<div class="gauge-side">'
                f'<div class="forecast-gauge" style="--gauge:{future_pct:.3f}%;background:conic-gradient(from -90deg,{future_dark} 0 {future_pct:.3f}%,#d9e9e8 {future_pct:.3f}% 100%)">'
                f'<div class="gauge-value">{future_pct:.1f}%<small>{future_horizon_months}-MONTH RISK</small></div></div>'
                f'<div class="gauge-risk">{result.risk_level} risk</div></div>'
                '<div class="timeline-side"><div class="timeline-heading"><strong>OA progression-proxy timeline</strong>'
                f'<span>{change_symbol} {abs(signed_change):.1f} points</span></div>'
                f'<div class="chart-zoom-note">Adaptive view: {axis_low:.1f}% to {axis_high:.1f}% • values are not altered</div>'
                '<svg class="trajectory-svg" viewBox="0 0 500 250" role="img" aria-label="Current and future clinical progression proxy timeline">'
                f'<defs><linearGradient id="trajectoryStroke-{chart_token}" x1="0" x2="1"><stop offset="0" stop-color="#087f9f"/><stop offset="1" stop-color="{future_dark}"/></linearGradient>'
                f'<linearGradient id="trajectoryFill-{chart_token}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{future_light}" stop-opacity=".28"/><stop offset="1" stop-color="{future_light}" stop-opacity="0"/></linearGradient></defs>'
                '<rect class="risk-zone" x="54" y="40" width="420" height="117" rx="8"/>'
                '<line class="grid" x1="54" y1="40" x2="474" y2="40"/><line class="grid" x1="54" y1="85" x2="474" y2="85"/>'
                '<line class="grid" x1="54" y1="130" x2="474" y2="130"/><line class="grid" x1="54" y1="175" x2="474" y2="175"/><line class="grid" x1="54" y1="220" x2="474" y2="220"/>'
                f'<text class="axis-label" x="19" y="44">{tick_values[0]:.1f}%</text><text class="axis-label" x="19" y="89">{tick_values[1]:.1f}%</text><text class="axis-label" x="19" y="134">{tick_values[2]:.1f}%</text><text class="axis-label" x="19" y="179">{tick_values[3]:.1f}%</text><text class="axis-label" x="19" y="224">{tick_values[4]:.1f}%</text>'
                + (f'<line class="threshold" x1="54" y1="{chart_y(35.0):.2f}" x2="474" y2="{chart_y(35.0):.2f}"/><text class="threshold-label" x="315" y="{chart_y(35.0)-6:.2f}">35% risk guide</text>' if axis_low <= 35.0 <= axis_high else '') +
                f'<path class="trajectory-area" style="fill:url(#trajectoryFill-{chart_token})" d="M90 {current_y:.2f} Q264 {midpoint_y:.2f} 438 {future_y:.2f} L438 220 L90 220 Z"/>'
                f'<path class="trajectory-line" style="stroke:url(#trajectoryStroke-{chart_token})" d="M90 {current_y:.2f} Q264 {midpoint_y:.2f} 438 {future_y:.2f}"/>'
                f'<circle class="node" cx="90" cy="{current_y:.2f}" r="9" fill="#087f9f"/><circle class="node future" cx="438" cy="{future_y:.2f}" r="10" fill="{future_dark}"/>'
                f'<text class="node-label" x="70" y="{current_y - 16:.2f}">{current_pct:.1f}%</text><text class="node-label" x="416" y="{future_y - 17:.2f}">{future_pct:.1f}%</text>'
                f'<text class="time-label" x="68" y="242">CURRENT</text><text class="time-label" x="392" y="242">{future_horizon_months} MONTHS</text></svg>'
                '<div class="trajectory-footer">'
                f'<div>Forecast movement<strong>{line_action.title()} · {signed_change:+.1f} points</strong></div>'
                f'<div>Risk-guide position<strong>{abs(threshold_distance):.1f} points {future_position}</strong></div>'
                '</div></div></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "The orange dashed guide helps explain the model output; it is not a medical diagnosis or treatment boundary."
            )
        with signal_col:
            st.markdown("### Contributing signals")
            st.caption("Image-derived estimates learned from matched X-rays and OAI records")
            signals = [
                f"Estimated radiographic KL grade is {result.estimated_kl_grade}/4",
                f"Current clinical-risk signal is {result.current_effusion_probability:.1%}",
                f"Estimated pain score is {result.estimated_pain_score:.1f}/10",
                f"Estimated {future_horizon_months}-month pain change is {result.estimated_pain_change:+.1f}",
            ]
            for index, signal in enumerate(signals, 1):
                st.markdown(f'<div class="signal"><b>{index:02d}</b>{signal}</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="notice"><strong>Clinical safety notice:</strong> These are research estimates, not a diagnosis. '
            'The checkpoint predicts current KL grade and uses a longitudinal clinical-effusion outcome as a progression proxy; it was not trained on future KL-grade labels. '
            'Do not use the output for diagnosis or treatment.</div>',
            unsafe_allow_html=True,
        )

        report = {
            "project_title": "Graph Transformer for KOA Severity Analysis using Medical Images",
            "model": "KneeGraph AI graph Transformer",
            "current_kl_grade_0_to_4": result.estimated_kl_grade,
            "current_oa_severity": oa_severity,
            "progression_proxy_probability_24_months": round(progression_probability, 6),
            "progression_proxy_level": progression_level,
            "progression_target_disclosure": "Longitudinal clinical-effusion proxy; not a future KL-grade target",
            "future_horizon_months": future_horizon_months,
            "pain_trajectory": result.pain_trajectory,
            "suggested_pathway": result.suggested_pathway,
            "estimated_pain_score_0_to_10": round(result.estimated_pain_score, 3),
            "estimated_pain_change_24_months": round(result.estimated_pain_change, 3),
            "current_clinical_risk_signal": round(result.current_effusion_probability, 6),
            "current_effusion_probability": round(result.current_effusion_probability, 6),
            "future_effusion_probability_24_months": round(result.future_effusion_probability, 6),
            "current_ensemble_standard_deviation": round(result.current_effusion_uncertainty, 6),
            "future_ensemble_standard_deviation": round(result.future_effusion_uncertainty, 6),
            "ensemble_agreement": result.ensemble_agreement,
            "research_only": True,
            "xray_alignment_screening": alignment,
        }
        st.download_button(
            "Download OA assessment report",
            data=json.dumps(report, indent=2),
            file_name="kneegraph_oa_assessment.json",
            mime="application/json",
            icon=":material/download:",
            width="content",
        )

with model_info:
    st.markdown("## Model intelligence")
    st.caption("Transparent training and validation summary")
    st.markdown("### How the graph Transformer reads the knee")
    st.caption("Follow the arrows from the uploaded X-ray to the final predictions. Solid green lines are local graph connections; dashed purple lines are global Transformer attention.")
    st.image(str(ROOT / "assets" / "detailed_graph_transformer.svg"), width="stretch")
    st.html(
        """
        <div class="model-map">
          <svg viewBox="0 0 1180 430" role="img" aria-label="Detailed graph Transformer processing architecture">
            <defs>
              <marker id="flowArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#13a99f"/></marker>
            </defs>

            <rect class="stage" x="20" y="105" rx="18" width="170" height="190"/>
            <text class="stage-title" x="105" y="140" text-anchor="middle">1  Knee X-ray</text>
            <text class="stage-copy" x="105" y="165" text-anchor="middle">Single AP/PA radiograph</text>
            <rect x="70" y="185" width="70" height="82" rx="8" fill="#e4efef" stroke="#adcaca"/>
            <path d="M84 198 Q105 220 126 198 M88 252 Q105 232 122 252" fill="none" stroke="#527482" stroke-width="7"/>

            <path class="flow" d="M190 200 H245"/>
            <rect class="stage" x="245" y="105" rx="18" width="180" height="190"/>
            <text class="stage-title" x="335" y="140" text-anchor="middle">2  ResNet18</text>
            <text class="stage-copy" x="335" y="165" text-anchor="middle">Extracts local X-ray patterns</text>
            <rect x="280" y="190" width="38" height="60" rx="5" fill="#b9eee5"/><rect x="310" y="180" width="45" height="80" rx="5" fill="#69d2c5"/><rect x="347" y="168" width="48" height="104" rx="5" fill="#169f9b"/>
            <text class="stage-copy" x="335" y="284" text-anchor="middle">512-channel feature map</text>

            <path class="flow" d="M425 200 H475"/>
            <rect class="stage" x="475" y="35" rx="18" width="255" height="330"/>
            <text class="stage-title" x="602" y="68" text-anchor="middle">3  Anatomical spatial graph</text>
            <text class="stage-copy" x="602" y="89" text-anchor="middle">2 × 2 pooled regions become four nodes</text>
            <line class="graph-edge" x1="545" y1="155" x2="660" y2="155"/><line class="graph-edge" x1="545" y1="155" x2="545" y2="255"/><line class="graph-edge" x1="660" y1="155" x2="660" y2="255"/><line class="graph-edge" x1="545" y1="255" x2="660" y2="255"/>
            <circle class="graph-node" cx="545" cy="155" r="27"/><circle class="graph-node" cx="660" cy="155" r="27"/><circle class="graph-node" cx="545" cy="255" r="27"/><circle class="graph-node" cx="660" cy="255" r="27"/>
            <text class="node-number" x="545" y="155">1</text><text class="node-number" x="660" y="155">2</text><text class="node-number" x="545" y="255">3</text><text class="node-number" x="660" y="255">4</text>
            <text class="node-label" x="545" y="198">Upper-left region</text><text class="node-label" x="660" y="198">Upper-right region</text><text class="node-label" x="545" y="301">Lower-left region</text><text class="node-label" x="660" y="301">Lower-right region</text>
            <text class="stage-copy" x="602" y="338" text-anchor="middle">Neighbouring regions exchange information</text>

            <path class="flow" d="M730 200 H780"/>
            <rect class="stage" x="780" y="35" rx="18" width="205" height="330"/>
            <text class="stage-title" x="882" y="68" text-anchor="middle">4  Transformer</text>
            <text class="stage-copy" x="882" y="89" text-anchor="middle">Global self-attention</text>
            <line class="attention-edge" x1="830" y1="150" x2="935" y2="150"/><line class="attention-edge" x1="830" y1="150" x2="830" y2="255"/><line class="attention-edge" x1="830" y1="150" x2="935" y2="255"/><line class="attention-edge" x1="935" y1="150" x2="830" y2="255"/><line class="attention-edge" x1="935" y1="150" x2="935" y2="255"/><line class="attention-edge" x1="830" y1="255" x2="935" y2="255"/>
            <circle class="graph-node" cx="830" cy="150" r="18"/><circle class="graph-node" cx="935" cy="150" r="18"/><circle class="graph-node" cx="830" cy="255" r="18"/><circle class="graph-node" cx="935" cy="255" r="18"/><circle class="cls-node" cx="882" cy="203" r="25"/>
            <text class="node-number" x="882" y="203">CLS</text>
            <text class="stage-copy" x="882" y="315" text-anchor="middle">2 layers • 4 attention heads</text>
            <text class="stage-copy" x="882" y="337" text-anchor="middle">Combines the complete knee</text>

            <path class="flow" d="M985 200 H1030"/>
            <rect class="stage" x="1030" y="82" rx="18" width="130" height="238"/>
            <text class="stage-title" x="1095" y="116" text-anchor="middle">5  Outputs</text>
            <text class="stage-copy" x="1095" y="150" text-anchor="middle">KL grade 0–4</text>
            <text class="stage-copy" x="1095" y="180" text-anchor="middle">OA severity</text>
            <text class="stage-copy" x="1095" y="210" text-anchor="middle">Effusion risk</text>
            <text class="stage-copy" x="1095" y="240" text-anchor="middle">Pain estimate</text>
            <text class="stage-copy" x="1095" y="270" text-anchor="middle">Progression proxy</text>
          </svg>
          <div class="legend"><span><b>N</b>One image-region node</span><span><i></i>Neighbour message passing</span><span><i class="attn"></i>All-to-all Transformer attention</span></div>
        </div>
        <div class="graph-explain">
          <div><strong>1. Local evidence</strong><span>ResNet18 detects joint-space, bone-edge, osteophyte and texture patterns.</span></div>
          <div><strong>2. Graph reasoning</strong><span>Each region receives information from its horizontal and vertical neighbours.</span></div>
          <div><strong>3. Global attention</strong><span>The Transformer compares every region and creates one whole-knee representation.</span></div>
          <div><strong>4. Multitask output</strong><span>Shared features feed separate heads for KL grade, risk and pain-related estimates.</span></div>
        </div>
        """
    )
    st.caption("Important: these are fixed spatial image regions—not automatically segmented anatomical landmarks. The diagram explains the implemented computation without claiming anatomical segmentation.")
    metrics = get_metrics().get("results", {})
    test = metrics.get("test", {})
    current_metrics = metrics.get("current_effusion", {})
    future_metrics = metrics.get("future_effusion", {})
    cards = st.columns(4)
    cards[0].metric("Matched X-rays", f"{metrics.get('matched_samples', 0):,}")
    cards[1].metric("Matched patients", f"{metrics.get('matched_patients', 0):,}")
    cards[2].metric(
        "Validated future-effusion AUROC",
        f"{future_metrics.get('auroc', test.get('future_effusion_auc', float('nan'))):.3f}",
    )
    cards[3].metric("Validated pain MAE", f"{metrics.get('pain_mae', test.get('pain_mae', float('nan'))):.2f} / 10")
    if future_metrics:
        validation_cards = st.columns(4)
        validation_cards[0].metric("Current-effusion AUROC", f"{current_metrics.get('auroc', float('nan')):.3f}")
        validation_cards[1].metric("Future precision–recall AUC", f"{future_metrics.get('average_precision', float('nan')):.3f}")
        validation_cards[2].metric("Future sensitivity", f"{future_metrics.get('sensitivity', float('nan')):.1%}")
        validation_cards[3].metric("Future specificity", f"{future_metrics.get('specificity', float('nan')):.1%}")
        st.caption(metrics.get("validation_method", "Patient-grouped validation"))
    st.info(
        "The improved model uses a pretrained 224px ResNet encoder, anatomical graph mixing, Transformer self-attention, patient-grouped cross-validation, probability calibration, and ensemble inference. The 24-month score is a clinical effusion-risk proxy, not a future KL-grade measurement. Prediction uses only the uploaded X-ray.",
        icon=":material/model_training:",
    )

st.markdown('<div class="footer">Graph Transformer for KOA Severity Analysis using Medical Images • X-ray research prototype</div>', unsafe_allow_html=True)
