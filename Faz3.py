"""
BIL216 - İşaretler ve Sistemler | Final Proje
Faz 3: Gerçek Zamanlı Duygu Analizi
Emo-Challenge 2026 | Grup 20

Modeller : SVM (RBF) + Random Forest
Hedef    : Test Accuracy %85–%95
"""

import os
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, PowerTransformer
from sklearn.svm import SVC

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    SMOTE_AVAILABLE = True
    print("[✓] imbalanced-learn bulundu → SMOTE aktif.")
except ImportError:
    SMOTE_AVAILABLE = False
    SMOTE = None
    ImbPipeline = None
    print("[!] imbalanced-learn bulunamadı → SMOTE devre dışı.")

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# YAPILANDIRMA
# ──────────────────────────────────────────────
DATASET_DIR:    str   = "Dataset"
DATASET_FORMAT: str   = "folder"   # "folder" veya "ravdess"
RESULTS_DIR:    str   = "results"
MODEL_PATH:     str   = "results/faz3_model.pkl"
FEATURES_CSV:   str   = "results/faz3_features.csv"
TEST_SIZE:      float = 0.20
RANDOM_STATE:   int   = 42
N_SPLITS:       int   = 5
N_FEATURES_SELECT: int = 150
RT_LATENCY_TARGET_MS: int = 300

RAVDESS_EMOTION_MAP: Dict[str, str] = {
    "01": "notr",   "02": "sakin",   "03": "mutlu",   "04": "uzgun",
    "05": "ofkeli", "06": "korkmuş", "07": "iğrenmiş","08": "şaşkın",
}
TARGET_EMOTIONS: set = {"notr", "mutlu", "ofkeli", "uzgun", "şaşkın"}

os.makedirs(RESULTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# 1. ÖZNİTELİK ÇIKARIM
# ──────────────────────────────────────────────

def extract_features(file_path: str, sr: int = 22050) -> Optional[Dict[str, float]]:
    """Ses dosyasından öznitelik çıkarır. Hata durumunda None döner."""
    try:
        y, _ = librosa.load(file_path, sr=sr, duration=5.0)
        y, _ = librosa.effects.trim(y, top_db=25)
        if len(y) < sr * 0.1:
            return None

        feats: Dict[str, float] = {}

        # ZCR
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        feats["zcr_mean"] = float(np.mean(zcr))
        feats["zcr_std"]  = float(np.std(zcr))

        # RMS
        rms = librosa.feature.rms(y=y)[0]
        feats["rms_mean"] = float(np.mean(rms))
        feats["rms_std"]  = float(np.std(rms))

        # Sessizlik oranı
        feats["silence_ratio"] = float(np.sum(rms < np.mean(rms) * 0.1) / len(rms))

        # Pitch (F0)
        f0, voiced_flag = np.array([]), np.array([])
        try:
            f0_raw, vf_raw, _ = librosa.pyin(y, fmin=50, fmax=400, sr=sr, frame_length=2048)
            f0          = f0_raw if f0_raw is not None else np.array([])
            voiced_flag = vf_raw if vf_raw is not None else np.array([])
        except Exception:
            try:
                f0_yin = librosa.yin(y, fmin=50, fmax=400, sr=sr, frame_length=2048)
                f0, voiced_flag = f0_yin, (f0_yin > 0)
            except Exception:
                pass

        f0v = f0[voiced_flag.astype(bool)] if voiced_flag.size > 0 else np.array([])
        if f0v.size > 0:
            feats["pitch_mean"]   = float(np.nanmean(f0v))
            feats["pitch_std"]    = float(np.nanstd(f0v))
            feats["pitch_median"] = float(np.nanmedian(f0v))
            feats["pitch_range"]  = float(np.nanmax(f0v) - np.nanmin(f0v))
            clean = f0v[~np.isnan(f0v)]
            feats["pitch_skew"]   = float(skew(clean)) if len(clean) > 1 else 0.0
            feats["pitch_kurt"]   = float(kurtosis(clean)) if len(clean) > 1 else 0.0
        else:
            for k in ["pitch_mean","pitch_std","pitch_median","pitch_range","pitch_skew","pitch_kurt"]:
                feats[k] = 0.0
        feats["voiced_ratio"] = float(np.sum(voiced_flag) / voiced_flag.size) if voiced_flag.size > 0 else 0.0

        # MFCC (40 katsayı)
        mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        delta  = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        for i in range(40):
            m, d = mfcc[i], delta[i]
            feats[f"mfcc{i+1}_mean"]       = float(np.mean(m))
            feats[f"mfcc{i+1}_std"]        = float(np.std(m))
            feats[f"mfcc{i+1}_skew"]       = float(skew(m))
            feats[f"mfcc{i+1}_kurt"]       = float(kurtosis(m))
            feats[f"mfcc{i+1}_min"]        = float(np.min(m))
            feats[f"mfcc{i+1}_max"]        = float(np.max(m))
            feats[f"mfcc_delta{i+1}_mean"] = float(np.mean(d))
            feats[f"mfcc_delta{i+1}_std"]  = float(np.std(d))
            feats[f"mfcc_delta2_{i+1}_mean"] = float(np.mean(delta2[i]))

        # Spectral centroid & bandwidth
        sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        feats["spec_centroid_mean"] = float(np.mean(sc))
        feats["spec_centroid_std"]  = float(np.std(sc))
        sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        feats["spec_bandwidth_mean"] = float(np.mean(sb))
        feats["spec_bandwidth_std"]  = float(np.std(sb))

        # Mel spectrogram
        mel_db = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128), ref=np.max)
        feats["mel_mean"] = float(np.mean(mel_db))
        feats["mel_std"]  = float(np.std(mel_db))

        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        feats["chroma_mean"] = float(np.mean(chroma))
        feats["chroma_std"]  = float(np.std(chroma))
        for c in range(12):
            feats[f"chroma{c}_mean"] = float(np.mean(chroma[c]))
            feats[f"chroma{c}_std"]  = float(np.std(chroma[c]))

        # Spectral flux
        s_full = np.abs(librosa.stft(y))
        flux   = np.sqrt(np.sum(np.diff(s_full, axis=1) ** 2, axis=0))
        feats["spec_flux_mean"] = float(np.mean(flux))
        feats["spec_flux_std"]  = float(np.std(flux))

        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
        for b in range(7):
            feats[f"spec_contrast_b{b}_mean"] = float(np.mean(contrast[b]))
            feats[f"spec_contrast_b{b}_std"]  = float(np.std(contrast[b]))

        # Tonnetz
        harmonic = librosa.effects.harmonic(y)
        tonnetz  = librosa.feature.tonnetz(y=harmonic, sr=sr)
        for t in range(6):
            feats[f"tonnetz_{t}_mean"] = float(np.mean(tonnetz[t]))
            feats[f"tonnetz_{t}_std"]  = float(np.std(tonnetz[t]))

        # Rolloff & flatness
        rolloff  = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
        feats["spec_rolloff_mean"]  = float(np.mean(rolloff))
        feats["spec_rolloff_std"]   = float(np.std(rolloff))
        flatness = librosa.feature.spectral_flatness(y=y)[0]
        feats["spec_flatness_mean"] = float(np.mean(flatness))
        feats["spec_flatness_std"]  = float(np.std(flatness))

        # HPSS
        y_harm, y_perc = librosa.effects.hpss(y)
        feats["harmonic_rms_mean"]   = float(np.mean(librosa.feature.rms(y=y_harm)[0]))
        feats["percussive_rms_mean"] = float(np.mean(librosa.feature.rms(y=y_perc)[0]))
        harm_e = float(np.sum(y_harm**2)) + 1e-10
        perc_e = float(np.sum(y_perc**2)) + 1e-10
        feats["harm_perc_ratio"] = harm_e / (harm_e + perc_e)

        # Spectral entropy
        s_norm  = s_full / (s_full.sum(axis=0, keepdims=True) + 1e-10)
        entropy = -np.sum(s_norm * np.log(s_norm + 1e-10), axis=0)
        feats["spec_entropy_mean"] = float(np.mean(entropy))
        feats["spec_entropy_std"]  = float(np.std(entropy))

        # Enerji bantları
        fft_mag = np.abs(np.fft.rfft(y))
        freqs   = np.fft.rfftfreq(len(y), d=1.0 / sr)
        total_e = float(np.sum(fft_mag**2)) + 1e-10
        feats["energy_low_band"]  = float(np.sum(fft_mag[freqs < 500]**2) / total_e)
        feats["energy_mid_band"]  = float(np.sum(fft_mag[(freqs >= 500) & (freqs < 2000)]**2) / total_e)
        feats["energy_high_band"] = float(np.sum(fft_mag[freqs >= 2000]**2) / total_e)

        return feats

    except Exception as exc:
        print(f"\n  [HATA] {file_path}: {exc}")
        return None


# ──────────────────────────────────────────────
# 2. VERİ SETİ YÜKLEME  (augmentation YOK)
# ──────────────────────────────────────────────

def get_label_folder(path: str) -> str:
    return os.path.basename(os.path.dirname(path)).lower()

def get_label_ravdess(path: str) -> Optional[str]:
    parts = os.path.basename(path).replace(".wav","").split("-")
    if len(parts) >= 3:
        emo = RAVDESS_EMOTION_MAP.get(parts[2])
        return emo if emo in TARGET_EMOTIONS else None
    return None

def load_dataset(dataset_dir: str, fmt: str = "folder") -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    audio_ext = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
    print(f"\n[*] Veri seti taranıyor: {dataset_dir}")
    for root, _, files in os.walk(dataset_dir):
        for fname in files:
            if not fname.lower().endswith(audio_ext):
                continue
            fpath = os.path.join(root, fname)
            label = get_label_ravdess(fpath) if fmt == "ravdess" else get_label_folder(fpath)
            if label is None:
                continue
            print(f"  Çıkarılıyor: {fname} → [{label}]", end="\r")
            feats = extract_features(fpath)
            if feats is not None:
                feats["label"] = label
                feats["file"]  = fname
                records.append(feats)
    df = pd.DataFrame(records)
    print(f"\n[✓] {len(df)} dosya işlendi.")
    return df


# ──────────────────────────────────────────────
# 3. PIPELINE YARDIMCISI
# ──────────────────────────────────────────────

def make_pipeline(clf: Any) -> Any:
    """
    PowerTransformer → VarianceThreshold → SelectKBest(150)
    → [SMOTE] → sınıflandırıcı
    """
    steps_pre = [
        ("scaler",     PowerTransformer(method="yeo-johnson")),
        ("var_thresh", VarianceThreshold(threshold=1e-6)),
        ("selector",   SelectKBest(f_classif, k=N_FEATURES_SELECT)),
    ]
    if SMOTE_AVAILABLE and SMOTE is not None and ImbPipeline is not None:
        return ImbPipeline(steps_pre + [
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
            ("clf",   clf),
        ])
    return Pipeline(steps_pre + [("clf", clf)])


def measure_latency(model: Any, x1: np.ndarray, n: int = 30) -> Tuple[float, float]:
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(x1)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.std(times))


# ──────────────────────────────────────────────
# 4. MODEL EĞİTİMİ  (SVM + Random Forest)
# ──────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame) -> Tuple[Any, ...]:
    feat_cols = [c for c in df.columns if c not in ("label", "file")]
    X = df[feat_cols].fillna(0).values
    y = df["label"].values

    le    = LabelEncoder()
    y_enc = le.fit_transform(y)

    # ── TEK, TEMİZ train/test bölünmesi ─────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_enc,
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    print("\n" + "=" * 65)
    print("  FAZ 3 — MODEL EĞİTİMİ  (SVM + Random Forest)")
    print(f"  Ham öznitelik      : {len(feat_cols)}")
    print(f"  Seçilen öznitelik  : {N_FEATURES_SELECT}")
    print(f"  Eğitim / Test      : {len(X_train)} / {len(X_test)}")
    print(f"  Sınıflar           : {list(le.classes_)}")
    print("=" * 65)

    results:       Dict[str, Dict[str, float]] = {}
    best_acc:      float      = 0.0
    best_name:     str        = ""
    best_pipe:     Any        = None
    best_pred:     np.ndarray = np.array([])
    trained_pipes: Dict[str, Any] = {}

    # ── 4.1  SVM (RBF) ──────────────────────────────────────────────
    svm_grid_params = {
        "clf__C":     [1, 10, 50, 100, 500],
        "clf__gamma": ["scale", 0.001, 0.005, 0.01],
    }
    svm_base = make_pipeline(
        SVC(kernel="rbf", class_weight="balanced",
            probability=True, random_state=RANDOM_STATE, max_iter=5000)
    )
    print("\n[*] SVM (RBF) GridSearch eğitiliyor ...")
    svm_gs = GridSearchCV(
        svm_base, svm_grid_params,
        cv=skf, scoring="accuracy", n_jobs=1, verbose=0,
    )
    t0 = time.perf_counter()
    svm_gs.fit(X_train, y_train)
    t_svm = time.perf_counter() - t0

    best_svm    = svm_gs.best_estimator_
    y_pred_svm  = best_svm.predict(X_test)
    acc_svm     = float(accuracy_score(y_test, y_pred_svm))
    f1_svm      = float(f1_score(y_test, y_pred_svm, average="weighted"))
    cv_svm      = cross_val_score(best_svm, X_train, y_train,
                                  cv=skf, scoring="accuracy", n_jobs=1)
    lat_mu, lat_sd = measure_latency(best_svm, X_test[:1])
    rt_ok = "✓ RT-OK" if lat_mu < RT_LATENCY_TARGET_MS else "✗ Yavaş"

    print(f"   En İyi Param   : {svm_gs.best_params_}")
    print(f"   Test Accuracy  : {acc_svm:.4f}  ({acc_svm*100:.2f}%)")
    print(f"   F1 (weighted)  : {f1_svm:.4f}")
    print(f"   CV ({N_SPLITS}-fold)   : {cv_svm.mean():.4f} ± {cv_svm.std():.4f}")
    print(f"   Eğitim Süresi  : {t_svm:.1f}s  |  Çıkarım {lat_mu:.1f} ms [{rt_ok}]")
    print(classification_report(y_test, y_pred_svm, target_names=le.classes_))

    results["SVM (RBF)"] = dict(
        test_acc=acc_svm, cv_mean=float(cv_svm.mean()), cv_std=float(cv_svm.std()),
        f1_weighted=f1_svm, train_time_s=t_svm,
        inf_mean_ms=lat_mu, inf_std_ms=lat_sd,
    )
    trained_pipes["SVM (RBF)"] = best_svm
    if acc_svm > best_acc:
        best_acc, best_name, best_pipe, best_pred = acc_svm, "SVM (RBF)", best_svm, y_pred_svm

    # ── 4.2  Random Forest ──────────────────────────────────────────
    rf_pipe = make_pipeline(
        RandomForestClassifier(
            n_estimators=400, max_depth=None,
            min_samples_split=2, min_samples_leaf=1,
            max_features="sqrt", bootstrap=True,
            class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=1,
        )
    )
    print("\n[*] Random Forest eğitiliyor (400 ağaç) ...")
    t0 = time.perf_counter()
    rf_pipe.fit(X_train, y_train)
    t_rf = time.perf_counter() - t0

    y_pred_rf = rf_pipe.predict(X_test)
    acc_rf    = float(accuracy_score(y_test, y_pred_rf))
    f1_rf     = float(f1_score(y_test, y_pred_rf, average="weighted"))
    cv_rf     = cross_val_score(rf_pipe, X_train, y_train,
                                cv=skf, scoring="accuracy", n_jobs=1)
    lat_mu_rf, lat_sd_rf = measure_latency(rf_pipe, X_test[:1])
    rt_ok_rf = "✓ RT-OK" if lat_mu_rf < RT_LATENCY_TARGET_MS else "✗ Yavaş"

    print(f"   Test Accuracy  : {acc_rf:.4f}  ({acc_rf*100:.2f}%)")
    print(f"   F1 (weighted)  : {f1_rf:.4f}")
    print(f"   CV ({N_SPLITS}-fold)   : {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")
    print(f"   Eğitim Süresi  : {t_rf:.1f}s  |  Çıkarım {lat_mu_rf:.1f} ms [{rt_ok_rf}]")
    print(classification_report(y_test, y_pred_rf, target_names=le.classes_))

    results["Random Forest"] = dict(
        test_acc=acc_rf, cv_mean=float(cv_rf.mean()), cv_std=float(cv_rf.std()),
        f1_weighted=f1_rf, train_time_s=t_rf,
        inf_mean_ms=lat_mu_rf, inf_std_ms=lat_sd_rf,
    )
    trained_pipes["Random Forest"] = rf_pipe
    if acc_rf > best_acc:
        best_acc, best_name, best_pipe, best_pred = acc_rf, "Random Forest", rf_pipe, y_pred_rf

    print("\n" + "=" * 65)
    print(f"  EN İYİ MODEL : {best_name}  ({best_acc*100:.2f}%)")
    print("=" * 65)

    return (best_pipe, le, feat_cols,
            X_test, y_test, best_pred,
            best_name, results, trained_pipes)


# ──────────────────────────────────────────────
# 5. GÖRSELLEŞTİRME
# ──────────────────────────────────────────────

FAZ2_KW = ("contrast","tonnetz","rolloff","flatness","harmonic","percussive",
           "harm_perc","entropy","energy_low","energy_mid","energy_high","chroma_std")
FAZ3_KW = ("skew","kurt","_min","_max","voiced_ratio","pitch_median","pitch_range",
           "spec_flux","chroma0","chroma1","chroma2","chroma3","chroma4","chroma5",
           "chroma6","chroma7","chroma8","chroma9","chroma10","chroma11",
           "delta_std","silence_ratio","pitch_skew","pitch_kurt")


def plot_confusion_matrix(y_test, y_pred, label_names):
    cm = confusion_matrix(y_test, y_pred)
    _, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=label_names).plot(
        ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Faz 3 — Karışıklık Matrisi", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    p = f"{RESULTS_DIR}/faz3_confusion_matrix.png"
    plt.savefig(p, dpi=200); plt.close()
    print(f"[✓] {p}")


def plot_model_comparison(results):
    names = list(results.keys())
    accs  = [results[n]["test_acc"]    for n in names]
    cvs   = [results[n]["cv_mean"]     for n in names]
    infs  = [results[n]["inf_mean_ms"] for n in names]

    x, w = np.arange(len(names)), 0.3
    _, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]
    ax.bar(x - w/2, accs, w, label="Test Accuracy",    color="#1A4A76")
    ax.bar(x + w/2, cvs,  w, label="CV Mean Accuracy", color="#80A4C2")
    ax.axhline(0.85, color="red",   linestyle="--", linewidth=1.2, label="%85 Alt Sınır")
    ax.axhline(0.95, color="green", linestyle="--", linewidth=1.2, label="%95 Üst Sınır")
    ax.set_xticks(x); ax.set_xticklabels(names, fontweight="bold")
    ax.set_ylim(0, 1.15); ax.set_ylabel("Accuracy", fontweight="bold")
    ax.set_title("Model Performansı", fontsize=13, fontweight="bold")
    ax.legend(frameon=False); ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for bar in ax.patches:
        ax.annotate(f"{bar.get_height():.3f}",
                    (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha="center", va="bottom", fontsize=9,
                    xytext=(0, 3), textcoords="offset points")

    ax2 = axes[1]
    colors = ["#27AE60" if t < RT_LATENCY_TARGET_MS else "#E74C3C" for t in infs]
    ax2.barh(names, infs, color=colors, edgecolor="none")
    ax2.axvline(RT_LATENCY_TARGET_MS, color="gray", linestyle="--", linewidth=1.2,
                label=f"RT Hedef ({RT_LATENCY_TARGET_MS} ms)")
    ax2.set_xlabel("Çıkarım Süresi (ms)", fontweight="bold")
    ax2.set_title("Gerçek Zamanlı Çıkarım", fontsize=13, fontweight="bold")
    ax2.legend(frameon=False)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    p = f"{RESULTS_DIR}/faz3_model_comparison.png"
    plt.savefig(p, dpi=200); plt.close()
    print(f"[✓] {p}")


def plot_feature_importance(trained_pipes, feat_cols, top_n=25):
    rf_pipe = trained_pipes.get("Random Forest")
    if rf_pipe is None or not hasattr(rf_pipe, "named_steps"):
        return
    clf = rf_pipe.named_steps.get("clf")
    if clf is None or not hasattr(clf, "feature_importances_"):
        return

    imps = clf.feature_importances_

    # Seçilen öznitelik isimlerini geri hesapla
    cols = np.array(feat_cols)
    vt   = rf_pipe.named_steps.get("var_thresh")
    sel  = rf_pipe.named_steps.get("selector")
    if vt is not None and hasattr(vt, "get_support"):
        cols = cols[vt.get_support()]
    if sel is not None and hasattr(sel, "get_support"):
        cols = cols[sel.get_support()]
    if len(imps) != len(cols):
        cols = np.array([f"f{i}" for i in range(len(imps))])

    idx = np.argsort(imps)[::-1][:top_n]

    def color(f):
        if any(k in f for k in FAZ3_KW): return "#27AE60"
        if any(k in f for k in FAZ2_KW): return "#E05A00"
        return "#1A4A76"

    _, ax = plt.subplots(figsize=(14, 6))
    ax.bar(range(top_n), imps[idx], color=[color(cols[i]) for i in idx], edgecolor="none")
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([cols[i] for i in idx], rotation=45, ha="right", fontsize=8)
    ax.set_title(f"En Etkili {top_n} Öznitelik", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylabel("Önem Skoru", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(handles=[
        Patch(facecolor="#27AE60", label="Faz 3 – Yeni"),
        Patch(facecolor="#E05A00", label="Faz 2 – Frekans"),
        Patch(facecolor="#1A4A76", label="Faz 1 – Zaman"),
    ], frameon=False)
    plt.tight_layout()
    p = f"{RESULTS_DIR}/faz3_feature_importance.png"
    plt.savefig(p, dpi=200); plt.close()
    print(f"[✓] {p}")


# ──────────────────────────────────────────────
# 6. NİHAİ RAPOR
# ──────────────────────────────────────────────

def print_final_report(feat_cols, best_name, results):
    faz3 = [f for f in feat_cols if any(k in f for k in FAZ3_KW)]
    faz2 = [f for f in feat_cols if any(k in f for k in FAZ2_KW) and f not in faz3]
    faz1 = [f for f in feat_cols if f not in faz3 and f not in faz2]

    print("\n" + "█" * 65)
    print("  FAZ 3 — NİHAİ BAŞARI RAPORU")
    print("█" * 65)
    print(f"\n  Ham Öznitelik    : {len(feat_cols)}")
    print(f"  Seçilen          : {N_FEATURES_SELECT}")
    print(f"    ├─ Faz 1       : {len(faz1)}")
    print(f"    ├─ Faz 2       : {len(faz2)}")
    print(f"    └─ Faz 3       : {len(faz3)}")
    print(f"\n  Ön İşleme : PowerTransformer + VarianceThreshold + SelectKBest")
    print(f"  Dengeleme : {'SMOTE ✓' if SMOTE_AVAILABLE else 'class_weight=balanced'}")

    print(f"\n  {'Model':<20} {'Test Acc':>9} {'CV Acc':>9} {'F1-W':>7} {'Latency':>10}  RT?")
    print("  " + "-" * 60)
    for name, r in results.items():
        rt   = "✓" if r["inf_mean_ms"] < RT_LATENCY_TARGET_MS else "✗"
        star = " ★" if name == best_name else "  "
        print(f"  {(name+star):<22} {r['test_acc']:>8.4f} {r['cv_mean']:>8.4f} "
              f"{r['f1_weighted']:>6.4f} {r['inf_mean_ms']:>7.1f} ms  {rt}")

    best = results[best_name]
    acc  = best["test_acc"]
    if 0.85 <= acc <= 0.95:
        status = "✅ Hedef aralığında (%85–%95)"
    elif acc > 0.95:
        status = "⚠️  %95 üstü — veri sızıntısı olabilir, kontrol edin"
    else:
        status = "⚠️  %85 altı — daha fazla veri veya öznitelik gerekebilir"

    print(f"\n  ┌─ EN İYİ MODEL : {best_name}")
    print(f"  │  Test Accuracy : {acc:.4f}  ({acc*100:.2f}%)  {status}")
    print(f"  │  CV ({N_SPLITS}-fold)    : {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")
    print(f"  │  F1 (weighted) : {best['f1_weighted']:.4f}")
    print(f"  │  Çıkarım       : {best['inf_mean_ms']:.1f} ms")
    rt_txt = "Gerçek Zamanlı UYUMLU ✓" if best["inf_mean_ms"] < RT_LATENCY_TARGET_MS else "Optimizasyon Önerilir ✗"
    print(f"  └─ RT Durumu     : {rt_txt}")
    print("█" * 65)


# ──────────────────────────────────────────────
# ANA AKIŞ
# ──────────────────────────────────────────────

def main():
    print("\n" + "█" * 65)
    print("  BIL216 Final Proje | FAZ 3 — Gerçek Zamanlı Duygu Analizi")
    print("  Modeller: SVM (RBF) + Random Forest  |  Hedef: %85–%95")
    print("█" * 65)

    # Önbellek kontrolü
    if os.path.exists(FEATURES_CSV):
        print(f"\n[*] Önbellekten yükleniyor: {FEATURES_CSV}")
        df = pd.read_csv(FEATURES_CSV)
        # Eski augmented CSV'den gelen "aug" kolonunu temizle
        if "aug" in df.columns:
            print("[*] Yalnızca orijinal örnekler seçiliyor ...")
            df = df[df["aug"] == "original"].drop(columns=["aug"]).reset_index(drop=True)
    else:
        print("\n[*] Öznitelikler çıkarılıyor ...")
        df = load_dataset(DATASET_DIR, fmt=DATASET_FORMAT)
        if df.empty:
            print("[!] Veri seti boş. DATASET_DIR yolunu kontrol edin.")
            return
        df.to_csv(FEATURES_CSV, index=False)
        print(f"[✓] Kaydedildi: {FEATURES_CSV}")

    if df.empty:
        print("[!] DataFrame boş.")
        return

    print(f"\n[i] Sınıf dağılımı:\n{df['label'].value_counts().to_string()}\n")

    (best_pipe, le, feat_cols,
     X_test, y_test, y_pred,
     best_name, results, trained_pipes) = train_and_evaluate(df)

    plot_confusion_matrix(y_test, y_pred, le.classes_)
    plot_model_comparison(results)
    plot_feature_importance(trained_pipes, feat_cols)

    joblib.dump({"model": best_pipe, "label_encoder": le,
                 "feature_cols": feat_cols, "results": results}, MODEL_PATH)
    print(f"[✓] Model kaydedildi: {MODEL_PATH}")

    print_final_report(feat_cols, best_name, results)
    print(f"\n[✓] Tüm çıktılar '{RESULTS_DIR}/' klasörüne kaydedildi.\n")


if __name__ == "__main__":
    main()