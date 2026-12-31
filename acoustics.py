"""Technical screening, fingerprint checks and locked acoustic features."""
import math
import librosa
import opensmile
import soundfile as sf
from sklearn.neighbors import NearestNeighbors
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft, resample_poly

EPS = 1e-12
FEATURES = ["rms_cv","crest_factor","zcr","spectral_slope_db_per_khz","spectral_flatness"]

def _load(path: str, target_sr: int = 16000):
    sr, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float64)
    x = np.nan_to_num(x)
    x -= np.mean(x)
    if sr != target_sr:
        from math import gcd
        g = gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g)
        sr = target_sr
    return sr, x
def extract_one(path: str):
    sr, x = _load(path)
    if len(x) < 64 or np.max(np.abs(x)) < EPS:
        return {k: np.nan for k in FEATURES}
    nper, hop = 512, 160
    f, _, Z = stft(x, fs=sr, window="hann", nperseg=nper, noverlap=nper-hop,
                   nfft=1024, boundary=None, padded=False)
    mag = np.abs(Z)+EPS
    power = mag**2
    spec = np.mean(power, axis=1)
    good = (f >= 100) & (f <= 8000)
    slope = float(np.polyfit(f[good]/1000, 10*np.log10(spec[good]+EPS), 1)[0])
    flatness = float(np.exp(np.mean(np.log(spec+EPS)))/(np.mean(spec)+EPS))

    frame_rms = np.sqrt(np.mean(np.abs(Z)**2, axis=0))
    return dict(rms_cv=float(np.std(frame_rms)/(np.mean(frame_rms)+EPS)),
                crest_factor=float(np.max(np.abs(x))/(np.sqrt(np.mean(x*x))+EPS)),
                spectral_slope_db_per_khz=float(slope), spectral_flatness=flatness,
                zcr=float(np.mean(x[:-1]*x[1:] < 0)))

SPLITS = ["train", "val", "test"]
SPECIES = ["Human", "Dog"]
EMOTIONS = ["angry", "happy", "sad"]
META = ["audio_path", "species", "emotion", "split", "speaker_id"]
def build_manifest(p) -> pd.DataFrame:
    if not p.human_split.exists() or not p.dog_split.exists():
        raise FileNotFoundError("Required independent split CSVs were not found.")
    rows = []
    for species, split_file in [("Human", p.human_split), ("Dog", p.dog_split)]:
        raw = pd.read_csv(split_file)
        for _, r in raw.iterrows():
            emotion = str(r["label"]).lower()
            if emotion not in EMOTIONS:
                continue
            local = Path(r["path"])
            speaker = ""
            if species == "Human":
                speaker = str(int(r["actor_id"])) if "actor_id" in raw.columns else ""
            rows.append({
                "audio_path": str(local.resolve()),
                "species": species,
                "emotion": emotion,
                "split": str(r["split"]).lower(),
                "speaker_id": speaker,
                "exists": local.is_file(),
                "source_split_path": str(r["path"]),
            })
    manifest = pd.DataFrame(rows)
    manifest["_split_order"] = pd.Categorical(manifest["split"], SPLITS, ordered=True)
    manifest["_emotion_order"] = pd.Categorical(manifest["emotion"], EMOTIONS, ordered=True)
    manifest = manifest.sort_values(
        ["species", "_split_order", "_emotion_order", "audio_path"]
    ).drop(columns=["_split_order", "_emotion_order"]).reset_index(drop=True)

    # Integrity checks: preserve the saved split and confirm Human speaker independence.
    actor_splits = (manifest.query("species == 'Human'")
                    .groupby("speaker_id")["split"].nunique())
    if (actor_splits > 1).any():
        raise RuntimeError("The selected Human split is not speaker independent.")
    return manifest

def load_audio_16k_mono(path: str) -> np.ndarray:
    signal, sr = sf.read(path, always_2d=True, dtype="float32")
    if signal.size == 0:
        raise ValueError("empty audio")
    # Arithmetic channel mean only; no peak or per-file amplitude normalization.
    signal = signal.mean(axis=1)
    if not np.isfinite(signal).all():
        raise ValueError("audio contains NaN or Inf")
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        signal = resample_poly(signal, 16000 // g, int(sr) // g).astype(np.float32)
    if len(signal) < 160:
        raise ValueError("audio shorter than 10 ms after resampling")
    return signal


# Fixed before inspecting v2 outcomes.
TECH_THRESHOLDS = {
    "severe_clipping_fraction": 0.01,
    "low_active_frame_ratio": 0.02,
    "low_rms_dbfs": -60.0,
    "low_f0_valid_ratio_flag": 0.02,
    "f0_boundary_fraction_flag": 0.20,
    "f0_jump_fraction_flag": 0.20,
    "robust_abs_z_candidate": 8.0,
    "mcd_quantile_candidate": 0.999,
    "influence_top_fraction": 0.01,
}
def technical_failure(row):
    path = row.audio_path
    y2, sr = sf.read(path, always_2d=True, dtype="float32")
    y = y2.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        sr = 16000
    clip = float(np.mean(np.abs(y) >= .999)) if len(y) else 1.0
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-12, ref=1.0)
    floor = max(-50.0, float(np.percentile(rms_db, 20) + 10))
    active = float(np.mean(rms_db > floor))
    global_db = float(20 * np.log10(np.sqrt(np.mean(y * y)) + 1e-12))

    return (clip > TECH_THRESHOLDS["severe_clipping_fraction"] or
            (active < TECH_THRESHOLDS["low_active_frame_ratio"] and
             global_db < TECH_THRESHOLDS["low_rms_dbfs"]))

def robust_median_mad(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(x, axis=axis)
    mad = np.median(np.abs(x - np.expand_dims(med, axis=axis)), axis=axis)
    return med, mad


def confirmed_near_duplicate_indices(
    df: pd.DataFrame, feature_names: list[str]
) -> tuple[set[int], list[dict]]:
    """
    Conservative feature-fingerprint screen. It only declares a near duplicate when
    two same-species/same-emotion rows are virtually indistinguishable across the
    non-level, non-duration eGeMAPS functionals. This avoids deleting ordinary
    acoustically similar vocalizations.
    """
    excluded_tokens = [
        "loudness",
        "soundlevel",
        "segment",
        "peakspersec",
    ]
    fp_features = [
        f for f in feature_names if not any(t in f.lower() for t in excluded_tokens)
    ]
    removed: set[int] = set()
    logs: list[dict] = []
    for species in SPECIES:
        for emotion in EMOTIONS:
            idx = df.index[(df.species == species) & (df.emotion == emotion)].to_numpy()
            if len(idx) < 2:
                continue
            x = df.loc[idx, fp_features].to_numpy(float)
            med, mad = robust_median_mad(x)
            good = np.isfinite(mad) & (mad > EPS)
            z = (x[:, good] - med[good]) / mad[good]
            z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
            nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(z)
            dist, neigh = nn.kneighbors(z)
            scaled_rmse = dist[:, 1] / math.sqrt(max(1, z.shape[1]))
            for local_i in np.flatnonzero(scaled_rmse <= 1e-7):
                a = int(idx[local_i])
                b = int(idx[int(neigh[local_i, 1])])
                keep, drop = sorted((a, b))
                if drop in removed:
                    continue
                try:
                    y_keep, sr_keep = sf.read(
                        df.at[keep, "audio_path"], always_2d=True, dtype="float32"
                    )
                    y_drop, sr_drop = sf.read(
                        df.at[drop, "audio_path"], always_2d=True, dtype="float32"
                    )
                except Exception:
                    continue
                exact_pcm = (
                    sr_keep == sr_drop
                    and y_keep.shape == y_drop.shape
                    and np.array_equal(y_keep, y_drop)
                )
                near_pcm = False
                waveform_evidence = ""
                if exact_pcm:
                    waveform_evidence = "decoded PCM arrays are identical"
                elif sr_keep == sr_drop and y_keep.shape == y_drop.shape:
                    ak = y_keep.reshape(-1).astype(float)
                    ad = y_drop.reshape(-1).astype(float)
                    if np.std(ak) > EPS and np.std(ad) > EPS:
                        corr = float(np.corrcoef(ak, ad)[0, 1])
                        nk = ak / np.sqrt(np.mean(ak * ak))
                        nd = ad / np.sqrt(np.mean(ad * ad))
                        nrmse = float(np.sqrt(np.mean((nk - nd) ** 2)))
                        near_pcm = corr >= 0.999999 and nrmse <= 1e-4
                        waveform_evidence = (
                            f"waveform correlation={corr:.9f}, normalized RMSE={nrmse:.3g}"
                        )
                if not exact_pcm and not near_pcm:
                    continue
                removed.add(drop)
                logs.append(
                    {
                        "audio_path": df.at[drop, "audio_path"],
                        "species": species,
                        "emotion": emotion,
                        "speaker_id": df.at[drop, "speaker_id"],
                        "action": "remove",
                        "stage": (
                            "confirmed_exact_duplicate"
                            if exact_pcm
                            else "confirmed_near_duplicate"
                        ),
                        "reason": (
                            f"{waveform_evidence}; non-level/non-duration eGeMAPS "
                            f"fingerprint robust-scaled RMSE={scaled_rmse[local_i]:.3g}; "
                            f"canonical={df.at[keep, 'audio_path']}"
                        ),
                        "evidence_source": (
                            "v3 conservative feature-fingerprint plus decoded-waveform audit"
                        ),
                    }
                )
    return removed, logs



def extract(out):
    from types import SimpleNamespace
    p = SimpleNamespace(human_split=out/"splits/human_3class_split.csv",
                        dog_split=out/"splits/dog_3class_split.csv")
    manifest = build_manifest(p)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    names = list(smile.feature_names)
    if len(names) != 88:
        raise ValueError("Unexpected openSMILE schema")
    rows = []
    for i, r in enumerate(manifest.itertuples(index=False)):
        if i % 250 == 0:
            print("Extracting", i, "/", len(manifest), flush=True)
        signal = load_audio_16k_mono(r.audio_path)
        feat = smile.process_signal(signal, 16000).iloc[0]
        if np.isfinite(feat.to_numpy()).all() and not technical_failure(r):
            rows.append({**{k:getattr(r,k) for k in META}, **feat.to_dict()})
    data = pd.DataFrame(rows)
    removed, _ = confirmed_near_duplicate_indices(data, names)
    d = data.drop(index=list(removed)).sort_values(
        ["species","emotion","speaker_id","audio_path"]).reset_index(drop=True)
    d = d[["audio_path","species","emotion","speaker_id","spectralFlux_sma3_amean"]].copy()
    d.insert(0, "sample_id", np.arange(1,len(d)+1))
    d = pd.concat([d,pd.DataFrame([extract_one(x) for x in d.audio_path])],axis=1)
    d["speaker_id"] = pd.to_numeric(d.speaker_id, errors="coerce")
    rng = np.random.default_rng(20260728)
    d["analysis_split"]="discovery"
    d.loc[(d.species=="Human")&(d.speaker_id.astype(float)>12),"analysis_split"]="validation"
    for e in EMOTIONS:
      ix=d.index[(d.species=="Dog")&(d.emotion==e)].to_numpy(); rng.shuffle(ix)
      d.loc[ix[len(ix)//2:],"analysis_split"]="validation"

    d.to_csv(out / "acoustics.csv",index=False)
