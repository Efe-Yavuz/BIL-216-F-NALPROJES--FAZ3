"""
BIL216 – Emo-Challenge 2026
Faz 3 | Gerçek Zamanlı Canlı Demo
Kullanım: streamlit run app.py
"""

import streamlit as st
import joblib
import numpy as np
import librosa
import warnings
import tempfile
import os
import time
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# Model yolu: Faz 3 → Faz 2 → Faz 1 öncelik sırası
for _p in ["results/faz3_model.pkl",
           "results/faz2_model.pkl",
           "results/faz1_model.pkl"]:
    if os.path.exists(_p):
        MODEL_PATH = _p
        break
else:
    MODEL_PATH = "results/faz3_model.pkl"   # hata mesajı gösterilecek

FAZ_LABEL = (
    "Faz 3" if "faz3" in MODEL_PATH else
    "Faz 2" if "faz2" in MODEL_PATH else
    "Faz 1"
)

# ── Sayfa Ayarları ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emo-Challenge 2026 | Grup 20",
    page_icon="🎙️",
    layout="centered",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1,h2,h3 { font-family: 'Space Mono', monospace !important; }

.hero-title{font-family:'Space Mono',monospace;font-size:2rem;font-weight:700;
  color:#E6EDF3;letter-spacing:-1px;margin-bottom:0;}
.hero-sub{font-family:'DM Sans',sans-serif;font-size:1rem;color:#7D8590;
  margin-top:4px;margin-bottom:24px;}
.tag{display:inline-block;background:#1C2128;border:1px solid #30363D;
  border-radius:20px;padding:2px 12px;font-size:.75rem;color:#58A6FF;
  font-family:'Space Mono',monospace;margin-right:6px;}
.tag-orange{color:#FF7B00!important;border-color:#6D3000!important;}
.tag-green{color:#3FB950!important;border-color:#1B4F23!important;}

.section-title{font-family:'Space Mono',monospace;font-size:.78rem;color:#7D8590;
  text-transform:uppercase;letter-spacing:2px;margin:26px 0 10px;}
.result-box{background:linear-gradient(135deg,#161B22 0%,#1C2128 100%);
  border:1px solid #30363D;border-radius:12px;padding:28px 32px;
  margin-top:20px;text-align:center;}
.result-label{font-family:'Space Mono',monospace;font-size:.75rem;color:#7D8590;
  text-transform:uppercase;letter-spacing:2px;margin-bottom:6px;}
.result-value{font-family:'Space Mono',monospace;font-size:2.4rem;font-weight:700;
  color:#FF7B00;letter-spacing:-1px;}
.result-conf{font-family:'DM Sans',sans-serif;font-size:.9rem;color:#7D8590;margin-top:6px;}

.metric-card{background:#161B22;border:1px solid #21262D;border-radius:8px;
  padding:14px 18px;margin-bottom:10px;}
.metric-label{font-family:'Space Mono',monospace;font-size:.68rem;color:#7D8590;
  text-transform:uppercase;letter-spacing:1.5px;}
.metric-value{font-family:'DM Sans',sans-serif;font-size:1.05rem;color:#E6EDF3;
  font-weight:600;margin-top:2px;}
.metric-card-f2{border-color:#6D3000!important;}
.metric-label-f2{color:#FF7B00!important;}

.rt-badge{display:inline-block;background:#1B4F23;border:1px solid #2EA043;
  border-radius:20px;padding:3px 14px;font-size:.72rem;color:#3FB950;
  font-family:'Space Mono',monospace;}
.error-box{background:#1C1617;border:1px solid #6E3030;border-radius:8px;
  padding:16px 20px;color:#F85149;font-family:'Space Mono',monospace;font-size:.85rem;}
.info-box{background:#131D2E;border:1px solid #1F4068;border-radius:8px;
  padding:14px 18px;color:#58A6FF;font-family:'DM Sans',sans-serif;font-size:.88rem;}

.stButton>button{width:100%;background:#238636!important;color:white!important;
  border:1px solid #2EA043!important;border-radius:8px!important;
  font-family:'Space Mono',monospace!important;font-size:.88rem!important;
  font-weight:700!important;padding:12px!important;transition:all .2s!important;}
.stButton>button:hover{background:#2EA043!important;border-color:#3FB950!important;}
.divider{border:none;border-top:1px solid #21262D;margin:24px 0;}
footer{visibility:hidden;} #MainMenu{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ── Öznitelik Çıkarımı ────────────────────────────────────────────────────────

def extract_features(file_path: str, sr: int = 22050):
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=5.0)
        y, _  = librosa.effects.trim(y, top_db=25)
        if len(y) < sr * 0.1:
            return None

        features = {}

        # FAZ 1
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features["zcr_mean"] = np.mean(zcr); features["zcr_std"] = np.std(zcr)
        rms = librosa.feature.rms(y=y)[0]
        features["rms_mean"] = np.mean(rms); features["rms_std"] = np.std(rms)

        f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=400, sr=sr, frame_length=2048)
        f0_voiced = f0[voiced_flag] if voiced_flag is not None else np.array([])
        features["pitch_mean"] = float(np.nanmean(f0_voiced)) if len(f0_voiced) > 0 else 0.0
        features["pitch_std"]  = float(np.nanstd(f0_voiced))  if len(f0_voiced) > 0 else 0.0

        mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        delta  = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        for i in range(40):
            features[f"mfcc{i+1}_mean"]         = np.mean(mfcc[i])
            features[f"mfcc{i+1}_std"]          = np.std(mfcc[i])
            features[f"mfcc_delta{i+1}_mean"]   = np.mean(delta[i])
            features[f"mfcc_delta2_{i+1}_mean"] = np.mean(delta2[i])

        sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spec_centroid_mean"] = np.mean(sc)
        sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features["spec_bandwidth_mean"] = np.mean(sb)
        mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        features["mel_mean"] = np.mean(mel_db)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features["chroma_mean"] = np.mean(chroma); features["chroma_std"] = np.std(chroma)

        # FAZ 2
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
        for b in range(7):
            features[f"spec_contrast_b{b}_mean"] = np.mean(contrast[b])
            features[f"spec_contrast_b{b}_std"]  = np.std(contrast[b])

        harmonic = librosa.effects.harmonic(y)
        tonnetz  = librosa.feature.tonnetz(y=harmonic, sr=sr)
        for t in range(6):
            features[f"tonnetz_{t}_mean"] = np.mean(tonnetz[t])
            features[f"tonnetz_{t}_std"]  = np.std(tonnetz[t])

        rolloff  = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
        features["spec_rolloff_mean"] = np.mean(rolloff)
        features["spec_rolloff_std"]  = np.std(rolloff)
        flatness = librosa.feature.spectral_flatness(y=y)[0]
        features["spec_flatness_mean"] = np.mean(flatness)
        features["spec_flatness_std"]  = np.std(flatness)

        y_harm, y_perc = librosa.effects.hpss(y)
        features["harmonic_rms_mean"]   = np.mean(librosa.feature.rms(y=y_harm)[0])
        features["harmonic_rms_std"]    = np.std(librosa.feature.rms(y=y_harm)[0])
        features["percussive_rms_mean"] = np.mean(librosa.feature.rms(y=y_perc)[0])
        features["percussive_rms_std"]  = np.std(librosa.feature.rms(y=y_perc)[0])
        harm_e = np.sum(y_harm ** 2) + 1e-10
        perc_e = np.sum(y_perc ** 2) + 1e-10
        features["harm_perc_ratio"] = harm_e / (harm_e + perc_e)

        S      = np.abs(librosa.stft(y))
        S_norm = S / (S.sum(axis=0, keepdims=True) + 1e-10)
        entropy = -np.sum(S_norm * np.log(S_norm + 1e-10), axis=0)
        features["spec_entropy_mean"] = np.mean(entropy)
        features["spec_entropy_std"]  = np.std(entropy)

        fft_mag = np.abs(np.fft.rfft(y))
        freqs   = np.fft.rfftfreq(len(y), d=1.0 / sr)
        total_e = np.sum(fft_mag ** 2) + 1e-10
        features["energy_low_band"]  = np.sum(fft_mag[freqs < 500] ** 2) / total_e
        features["energy_mid_band"]  = np.sum(fft_mag[(freqs >= 500) & (freqs < 2000)] ** 2) / total_e
        features["energy_high_band"] = np.sum(fft_mag[freqs >= 2000] ** 2) / total_e

        viz = {
            "y": y, "sr": sr,
            "contrast": contrast,
            "tonnetz": tonnetz,
            "fft_mag": fft_mag,
            "freqs": freqs,
        }
        return features, viz

    except Exception as e:
        st.error(f"Öznitelik çıkarma hatası: {e}")
        return None

# ── Model Yükleme ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        data = joblib.load(MODEL_PATH)
        return data["model"], data["label_encoder"], data["feature_cols"], data.get("results")
    except FileNotFoundError:
        return None, None, None, None

# ── Renk Teması ───────────────────────────────────────────────────────────────
DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Space Mono", color="#C9D1D9"),
    margin=dict(l=10, r=20, t=40, b=10),
)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🎙️ Emo-Challenge 2026</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="hero-sub">BIL216 İşaretler ve Sistemler · Grup 20 · {FAZ_LABEL} Gerçek Zamanlı Demo</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<span class="tag">Voting Ensemble</span>'
    '<span class="tag">XGBoost</span>'
    '<span class="tag">SelectKBest</span>'
    '<span class="tag tag-orange">★ Faz 2: Frekans Düzlemi</span>'
    '<span class="tag tag-green">🚀 Faz 3: Gerçek Zamanlı</span>',
    unsafe_allow_html=True,
)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Model Yükleme Durumu ──────────────────────────────────────────────────────
model, le, feat_cols, train_results = load_model()

if model is None:
    st.markdown("""
    <div class="error-box">
    ⚠ Model bulunamadı.<br>
    Önce <code>python faz3_main.py</code> komutunu çalıştırın ve<br>
    <code>results/faz3_model.pkl</code> dosyasının oluştuğundan emin olun.
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Başarı oranı rozeti (eğer bilgi mevcutsa)
if train_results:
    best_entry = max(train_results.items(), key=lambda x: x[1]["test_acc"])
    best_model_name, best_r = best_entry
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">En İyi Model</div>
            <div class="metric-value">{best_model_name}</div>
        </div>""", unsafe_allow_html=True)
    with col_b:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Nihai Başarı Oranı</div>
            <div class="metric-value" style="color:#3FB950;">%{best_r['test_acc']*100:.2f}</div>
        </div>""", unsafe_allow_html=True)
    with col_c:
        inf_ms = best_r.get("inf_mean_ms", 0)
        rt_color = "#3FB950" if inf_ms < 300 else "#E74C3C"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Ortalama Çıkarım</div>
            <div class="metric-value" style="color:{rt_color};">{inf_ms:.1f} ms</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Giriş Sekmesi: Mikrofon | Dosya Yükleme ───────────────────────────────────
st.markdown('<div class="section-title">🎤 Ses Girişi</div>', unsafe_allow_html=True)

tab_mic, tab_file = st.tabs(["🎤 Mikrofon ile Kayıt", "📂 Dosya Yükleme"])

audio_bytes = None
audio_source_name = None

# ── Mikrofon Sekmesi ──────────────────────────────────────────────────────────
with tab_mic:
    st.markdown("""
    <div class="info-box">
    🎙️ <b>Gerçek Zamanlı Mod:</b> Aşağıdaki butona tıklayarak konuşmaya başlayın.
    Kaydı durdurunca analiz otomatik başlar. En iyi sonuç için <b>2–5 saniye</b> konuşun.
    </div>
    """, unsafe_allow_html=True)

    mic_audio = st.audio_input(
        label="Mikrofonu başlatmak için tıklayın",
        key="mic_input",
    )

    if mic_audio is not None:
        audio_bytes = mic_audio.read()
        audio_source_name = "mikrofon_kaydi.wav"
        st.success("✓ Kayıt alındı — analiz için aşağıdaki butona tıklayın.")

# ── Dosya Yükleme Sekmesi ─────────────────────────────────────────────────────
with tab_file:
    uploaded = st.file_uploader(
        "WAV / MP3 / FLAC / OGG ses dosyası yükleyin",
        type=["wav", "mp3", "flac", "ogg"],
        help="Yalnızca ilk 5 saniye kullanılır.",
    )
    if uploaded is not None:
        audio_bytes = uploaded.read()
        audio_source_name = uploaded.name
        st.markdown(f"""
        <div style="background:#161B22;border:1px solid #2D6AA0;border-radius:8px;
                    padding:10px 16px;margin-bottom:10px;display:flex;align-items:center;gap:10px;">
            <span style="font-size:1.2rem;">📂</span>
            <div>
                <div style="font-family:Space Mono,monospace;font-size:.7rem;color:#58A6FF;
                            text-transform:uppercase;letter-spacing:1.5px;">Yüklenen Dosya</div>
                <div style="font-family:Space Mono,monospace;font-size:.95rem;color:#E6EDF3;
                            font-weight:700;margin-top:2px;">{uploaded.name}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Ses Oynatıcı + Analiz Butonu ─────────────────────────────────────────────
if audio_bytes is not None:
    st.audio(audio_bytes, format="audio/wav")

    if st.button("▶  Duyguyu Analiz Et"):
        # Geçici dosyaya kaydet
        suffix = os.path.splitext(audio_source_name)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        with st.spinner("Öznitelikler çıkarılıyor..."):
            t0     = time.perf_counter()
            result = extract_features(tmp_path)
            feat_time_ms = (time.perf_counter() - t0) * 1000

        os.unlink(tmp_path)

        if result is None:
            st.markdown(
                '<div class="error-box">⚠ Öznitelik çıkarılamadı. '
                'Ses dosyasını kontrol edin.</div>',
                unsafe_allow_html=True,
            )
        else:
            features, viz = result

            # ── Tahmin + Süre ─────────────────────────────────────────────
            X = np.array([[features.get(c, 0.0) for c in feat_cols]])

            t0 = time.perf_counter()
            pred_idx   = model.predict(X)[0]
            inf_time_ms = (time.perf_counter() - t0) * 1000

            pred_label = le.inverse_transform([pred_idx])[0]
            probs      = model.predict_proba(X)[0]
            confidence = probs[pred_idx]
            total_time = feat_time_ms + inf_time_ms
            rt_ok      = total_time < 300

            # ── Sonuç Kutusu ─────────────────────────────────────────────
            rt_badge = (
                '<span class="rt-badge">✓ RT-UYUMLU</span>'
                if rt_ok else
                '<span class="rt-badge" style="background:#4A1B1B;border-color:#6E3030;color:#F85149;">✗ Yavaş</span>'
            )
            st.markdown(f"""
            <div class="result-box">
                <div class="result-label">Kaynak</div>
                <div style="font-family:Space Mono,monospace;font-size:.9rem;color:#58A6FF;
                            margin-bottom:14px;padding:5px 12px;background:#0D1117;
                            border-radius:6px;display:inline-block;">{audio_source_name}</div>
                <div class="result-label" style="margin-top:6px;">Tahmin Edilen Duygu</div>
                <div class="result-value">{pred_label.upper()}</div>
                <div class="result-conf">
                    Güven: <span style="color:#FFB347;font-weight:700;">%{confidence*100:.1f}</span>
                    &nbsp;·&nbsp; Toplam latency: <span style="color:#FFB347;font-weight:700;">{total_time:.1f} ms</span>
                    &nbsp;·&nbsp; {rt_badge}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Süre detayı
            st.markdown(f"""
            <div style="display:flex;gap:10px;margin-top:10px;">
                <div class="metric-card" style="flex:1">
                    <div class="metric-label">Öznitelik Çıkarım</div>
                    <div class="metric-value">{feat_time_ms:.1f} ms</div>
                </div>
                <div class="metric-card" style="flex:1">
                    <div class="metric-label">Model Çıkarım</div>
                    <div class="metric-value">{inf_time_ms:.2f} ms</div>
                </div>
                <div class="metric-card" style="flex:1">
                    <div class="metric-label">Toplam Gecikme</div>
                    <div class="metric-value" style="color:{'#3FB950' if rt_ok else '#E74C3C'}">
                        {total_time:.1f} ms
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<hr class="divider">', unsafe_allow_html=True)

            # ── Olasılık Grafiği ─────────────────────────────────────────
            sorted_pairs = sorted(zip(le.classes_, probs), key=lambda x: -x[1])
            labels = [p[0] for p in sorted_pairs]
            values = [p[1] for p in sorted_pairs]

            fig = go.Figure()
            for lbl, val in zip(labels, values):
                is_pred = lbl == pred_label
                fig.add_trace(go.Bar(
                    x=[val], y=[lbl], orientation="h",
                    marker=dict(
                        color="#FF7B00" if is_pred else "#1E4976",
                        line=dict(color="#FFB347" if is_pred else "#2D6AA0",
                                  width=1.5 if is_pred else 0),
                    ),
                    text=[f"  %{val*100:.1f}"],
                    textposition="outside",
                    textfont=dict(color="#FFFFFF" if is_pred else "#8B9DB0",
                                  size=13 if is_pred else 11,
                                  family="Space Mono"),
                    showlegend=False, width=0.65,
                ))
            fig.update_layout(
                title=dict(text="Olasılık Dağılımı",
                           font=dict(family="Space Mono", size=14, color="#E6EDF3")),
                xaxis=dict(showgrid=False, showticklabels=False,
                           range=[0, max(values) * 1.35]),
                yaxis=dict(showgrid=False,
                           tickfont=dict(family="Space Mono", size=12, color="#C9D1D9"),
                           tickmode="array", tickvals=labels,
                           ticktext=[f"<b>{l.upper()}</b>" if l == pred_label else l
                                     for l in labels]),
                height=380, **DARK_LAYOUT,
            )
            st.plotly_chart(fig, use_container_width=True)

            # ── Faz 1 Metrikler ──────────────────────────────────────────
            st.markdown('<div class="section-title">⬜ Faz 1 — Zaman Düzlemi</div>',
                        unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            for idx, (lbl, val) in enumerate([
                ("ZCR Ort.",           f"{features['zcr_mean']:.4f}"),
                ("RMS Enerji",         f"{features['rms_mean']:.4f}"),
                ("Pitch Ort. (Hz)",    f"{features['pitch_mean']:.1f}"),
                ("MFCC-1 Ort.",        f"{features['mfcc1_mean']:.2f}"),
                ("Spec. Centroid",     f"{features['spec_centroid_mean']:.0f} Hz"),
                ("Mel Ort. (dB)",      f"{features['mel_mean']:.2f}"),
            ]):
                with [c1, c2, c3][idx % 3]:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">{lbl}</div>
                        <div class="metric-value">{val}</div>
                    </div>""", unsafe_allow_html=True)

            # ── Faz 2 Metrikler ──────────────────────────────────────────
            st.markdown('<div class="section-title">🟠 Faz 2 — Frekans Düzlemi</div>',
                        unsafe_allow_html=True)
            c4, c5, c6 = st.columns(3)
            for idx, (lbl, val) in enumerate([
                ("Spec. Rolloff",      f"{features['spec_rolloff_mean']:.0f} Hz"),
                ("Spec. Flatness",     f"{features['spec_flatness_mean']:.4f}"),
                ("Spec. Entropy",      f"{features['spec_entropy_mean']:.2f}"),
                ("Harmonik/Perküsif",  f"{features['harm_perc_ratio']:.3f}"),
                ("Enerji Düşük Bant",  f"%{features['energy_low_band']*100:.1f}"),
                ("Enerji Yüksek Bant", f"%{features['energy_high_band']*100:.1f}"),
            ]):
                with [c4, c5, c6][idx % 3]:
                    st.markdown(f"""
                    <div class="metric-card metric-card-f2">
                        <div class="metric-label metric-label-f2">{lbl}</div>
                        <div class="metric-value">{val}</div>
                    </div>""", unsafe_allow_html=True)

            # ── Frekans Analizi Sekmeleri ────────────────────────────────
            st.markdown('<div class="section-title">📊 Frekans Analizi</div>',
                        unsafe_allow_html=True)
            t1, t2, t3 = st.tabs(["Spectral Contrast", "Bant Enerji", "Tonnetz"])

            with t1:
                cmeans = [features[f"spec_contrast_b{b}_mean"] for b in range(7)]
                cstds  = [features[f"spec_contrast_b{b}_std"]  for b in range(7)]
                fig_c = go.Figure(go.Bar(
                    x=[f"B{b}" for b in range(7)], y=cmeans,
                    error_y=dict(type="data", array=cstds, visible=True),
                    marker_color="#E05A00",
                ))
                fig_c.update_layout(title="Spectral Contrast — 7 Bant",
                                    xaxis_title="Frekans Bandı",
                                    yaxis_title="Kontrast (dB)",
                                    height=300, **DARK_LAYOUT)
                st.plotly_chart(fig_c, use_container_width=True)

            with t2:
                fig_e = go.Figure(go.Pie(
                    labels=["Düşük (<500 Hz)", "Orta (500–2k Hz)", "Yüksek (>2k Hz)"],
                    values=[features["energy_low_band"],
                            features["energy_mid_band"],
                            features["energy_high_band"]],
                    marker=dict(colors=["#1A4A76", "#E05A00", "#58A6FF"]),
                    hole=0.45, textinfo="label+percent",
                    textfont=dict(family="Space Mono", size=11),
                ))
                fig_e.update_layout(title="Bant Enerji Dağılımı",
                                    height=320, **DARK_LAYOUT)
                st.plotly_chart(fig_e, use_container_width=True)

            with t3:
                tvals = [features[f"tonnetz_{t}_mean"] for t in range(6)]
                fig_t = go.Figure(go.Bar(
                    x=["5th", "minor 3rd", "major 3rd",
                       "5th (2)", "minor 3rd (2)", "major 3rd (2)"],
                    y=tvals,
                    marker_color=["#FF7B00" if v > 0 else "#1A4A76" for v in tvals],
                ))
                fig_t.update_layout(title="Tonnetz — Tonal Ağ Katsayıları",
                                    xaxis_title="Tonal Boyut",
                                    yaxis_title="Değer",
                                    height=300, **DARK_LAYOUT)
                st.plotly_chart(fig_t, use_container_width=True)

            # ── Nihai Başarı Paneli (eğitim sonuçları) ──────────────────
            if train_results:
                st.markdown('<hr class="divider">', unsafe_allow_html=True)
                st.markdown('<div class="section-title">🏆 Nihai Başarı Oranları (Eğitim Sonuçları)</div>',
                            unsafe_allow_html=True)
                sorted_res = sorted(train_results.items(),
                                    key=lambda x: x[1]["test_acc"], reverse=True)
                names_r = [r[0] for r in sorted_res]
                accs_r  = [r[1]["test_acc"] for r in sorted_res]
                cvs_r   = [r[1]["cv_mean"]  for r in sorted_res]

                fig_r = go.Figure()
                fig_r.add_trace(go.Bar(
                    name="Test Accuracy", x=names_r, y=accs_r,
                    marker_color=["#FF7B00" if n == best_model_name else "#1A4A76"
                                  for n in names_r],
                    text=[f"%{v*100:.2f}" for v in accs_r],
                    textposition="outside",
                    textfont=dict(family="Space Mono", size=11, color="#E6EDF3"),
                ))
                fig_r.add_trace(go.Scatter(
                    name="CV Mean", x=names_r, y=cvs_r,
                    mode="markers+lines",
                    marker=dict(color="#58A6FF", size=10),
                    line=dict(color="#58A6FF", dash="dot"),
                ))
                fig_r.update_layout(
                    title="Model Karşılaştırması — Nihai Başarı Oranları",
                    yaxis=dict(range=[0, 1.15], tickformat=".0%"),
                    barmode="group", height=380,
                    legend=dict(orientation="h", y=1.12),
                    **DARK_LAYOUT,
                )
                st.plotly_chart(fig_r, use_container_width=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown(
    '<div style="text-align:center;color:#7D8590;font-family:Space Mono,monospace;'
    'font-size:.72rem;">BIL216 · Grup 20 · '
    'SİDAR DUMANİÇ · EFE YAVUZ MEKİKCİ · HÜSEYİN CEM SALLAN</div>',
    unsafe_allow_html=True,
)