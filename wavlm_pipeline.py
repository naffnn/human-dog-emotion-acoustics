import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import random
import time
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC, SVC
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


def disable_broken_transformers_soundfile():
    try:
        import soundfile  # noqa: F401
        return
    except Exception:
        pass
    try:
        import transformers.utils as tf_utils
        import transformers.utils.import_utils as import_utils
        if hasattr(import_utils.is_soundfile_available, "cache_clear"):
            import_utils.is_soundfile_available.cache_clear()
        import_utils.is_soundfile_available = lambda: False
        tf_utils.is_soundfile_available = lambda: False
    except Exception:
        pass


disable_broken_transformers_soundfile()


DOG_LABELS = ["angry", "anxious", "happy", "lonely", "sad"]
HUMAN_LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
COMMON_LABELS = ["angry", "happy", "sad"]
DOG_LABEL_TO_ID = {x: i for i, x in enumerate(DOG_LABELS)}
HUMAN_LABEL_TO_ID = {x: i for i, x in enumerate(HUMAN_LABELS)}
COMMON_LABEL_TO_ID = {x: i for i, x in enumerate(COMMON_LABELS)}
RAVDESS_ID_TO_LABEL = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
MODEL_NAME = "microsoft/wavlm-base"
CFG = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf8"))
def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path):
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def setup_output_dirs(out):
    for sub in [
        "splits", "checkpoints", "logs", "figures", "embeddings",
        "classifier_30runs", "reports", "predictions"
    ]:
        ensure_dir(Path(out) / sub)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def gpu_info():
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False; refusing to run GPU experiments on CPU.")
    free, total = torch.cuda.mem_get_info(0)
    return {
        "cuda_available": True,
        "device_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "free_memory_bytes": int(free),
        "total_memory_bytes": int(total),
    }


def write_environment(out):
    info = gpu_info()
    lines = [
        f"Python: {platform.python_version()}",
        f"Platform: {platform.platform()}",
        f"PyTorch: {info['torch_version']}",
        f"CUDA available: {info['cuda_available']}",
        f"CUDA device count: {info['device_count']}",
        f"GPU: {info['gpu_name']}",
        f"CUDA version: {info['cuda_version']}",
        f"Free GPU memory bytes: {info['free_memory_bytes']}",
        f"Total GPU memory bytes: {info['total_memory_bytes']}",
    ]
    path = Path(out) / "environment.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return info


def audio_files(root):
    exts = {".wav"}
    return sorted((p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in exts), key=lambda p: str(p).upper())


def parse_ravdess(path):
    parts = Path(path).stem.split("-")
    if len(parts) != 7:
        return None, None
    return RAVDESS_ID_TO_LABEL.get(parts[2]), int(parts[6])


def build_human_records(root):
    rows = []
    for p in audio_files(root):
        label, actor = parse_ravdess(p)
        if label is None:
            continue
        rows.append({
            "path": str(p.resolve()),
            "label": label,
            "label_id": HUMAN_LABEL_TO_ID[label],
            "actor_id": actor,
        })
    return pd.DataFrame(rows).drop_duplicates("path").reset_index(drop=True)


def load_audio(path, sample_rate=16000):
    # Reproduce the archived SciPy fallback, including its stereo averaging order.
    # In this branch stereo integers become floating point before dtype scaling.
    try:
        from scipy.io import wavfile
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sr, data = wavfile.read(str(path))
        arr = np.asarray(data)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        elif arr.dtype == np.uint8:
            arr = (arr.astype(np.float32) - 128.0) / 128.0
        elif arr.dtype == np.int16:
            arr = arr.astype(np.float32) / 32768.0
        elif arr.dtype == np.int32:
            arr = arr.astype(np.float32) / 2147483648.0
        else:
            arr = arr.astype(np.float32)
        if sr != sample_rate:
            from scipy.signal import resample_poly
            g = math.gcd(int(sr), int(sample_rate))
            arr = resample_poly(arr, sample_rate // g, sr // g).astype(np.float32)
        return torch.tensor(arr, dtype=torch.float32)
    except Exception as exc:
        raise RuntimeError(f"Cannot decode {path}") from exc


def pcm_hash(path, sample_rate=16000):
    wav = load_audio(path, sample_rate).detach().cpu().numpy()
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
    wav = np.clip(wav, -1.0, 1.0)
    pcm = np.round(wav * 32767.0).astype("<i2")
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def build_dog_records(root, out, seed=42):
    rows = []
    for label in DOG_LABELS:
        for p in audio_files(Path(root) / label):
            rows.append({"path": str(p.resolve()), "label": label, "label_id": DOG_LABEL_TO_ID[label]})
    df = pd.DataFrame(rows).drop_duplicates("path").reset_index(drop=True)
    hash_cache = Path(out) / "splits" / "dog_pcm_hashes.csv"
    if hash_cache.exists():
        raise FileExistsError("Use a fresh work directory for new splits.")
    else:
        vals = []
        for p in tqdm(df["path"], desc="Hash DogEmotionSound PCM"):
            vals.append(pcm_hash(p))
        df["pcm_sha256"] = vals
        df[["path", "pcm_sha256"]].to_csv(hash_cache, index=False, encoding="utf-8-sig")
    groups = []
    removed = []
    keep_rows = []
    rng = np.random.default_rng(seed)
    for h, sub in df.groupby("pcm_sha256", sort=False):
        sub = sub.sort_values(["label", "path"]).reset_index(drop=True)
        group_id = f"dup_{len(groups):05d}" if len(sub) > 1 else f"uniq_{len(groups):05d}"
        canonical = sub.iloc[0].to_dict()
        canonical["duplicate_group_id"] = group_id
        keep_rows.append(canonical)
        if len(sub) > 1:
            groups.append({
                "duplicate_group_id": group_id,
                "pcm_sha256": h,
                "canonical_path": canonical["path"],
                "files": sub["path"].tolist(),
                "labels": sub["label"].tolist(),
            })
            for _, r in sub.iloc[1:].iterrows():
                rr = r.to_dict()
                rr["duplicate_group_id"] = group_id
                rr["canonical_path"] = canonical["path"]
                removed.append(rr)
        else:
            groups.append({
                "duplicate_group_id": group_id,
                "pcm_sha256": h,
                "canonical_path": canonical["path"],
                "files": [canonical["path"]],
                "labels": [canonical["label"]],
            })
    dedup = pd.DataFrame(keep_rows).reset_index(drop=True)
    before_counts = df["label"].value_counts().reindex(DOG_LABELS, fill_value=0).to_dict()
    after_counts = dedup["label"].value_counts().reindex(DOG_LABELS, fill_value=0).to_dict()
    try:
        train_idx, rest_idx = train_test_split(
            dedup.index, test_size=0.30, random_state=seed, stratify=dedup["label_id"]
        )
        rest = dedup.loc[rest_idx]
        val_idx, test_idx = train_test_split(
            rest.index, test_size=0.50, random_state=seed, stratify=rest["label_id"]
        )
    except Exception:
        idx = np.asarray(dedup.index)
        rng.shuffle(idx)
        n_train = int(round(len(idx) * 0.70))
        n_val = int(round(len(idx) * 0.15))
        train_idx, val_idx, test_idx = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]
    dedup["split"] = "train"
    dedup.loc[val_idx, "split"] = "val"
    dedup.loc[test_idx, "split"] = "test"
    audit = {
        "before_n": int(len(df)),
        "after_n": int(len(dedup)),
        "before_counts": before_counts,
        "after_counts": after_counts,
        "duplicate_groups_n": int(sum(1 for g in groups if len(g["files"]) > 1)),
        "duplicate_groups": [g for g in groups if len(g["files"]) > 1],
        "removed_files": removed,
    }
    return dedup, audit


def choose_human_actor_split(df, seed=42):
    actors = sorted(df["actor_id"].unique().tolist())
    total_prop = df["label"].value_counts(normalize=True).reindex(HUMAN_LABELS, fill_value=0.0)
    combos = list(itertools.combinations(actors, 4))
    rng = np.random.default_rng(seed)
    best = None
    candidates = []
    for val in combos:
        remaining = [a for a in actors if a not in val]
        test_combos = list(itertools.combinations(remaining, 4))
        rng.shuffle(test_combos)
        for test in test_combos:
            train = tuple(a for a in remaining if a not in test)
            score = 0.0
            max_dev = 0.0
            for name, group in [("train", train), ("val", val), ("test", test)]:
                prop = df[df["actor_id"].isin(group)]["label"].value_counts(normalize=True).reindex(HUMAN_LABELS, fill_value=0.0)
                dev = (prop - total_prop).abs()
                score += float(dev.sum())
                max_dev = max(max_dev, float(dev.max()))
            candidates.append((score, max_dev, train, val, test))
        if len(candidates) > 20000:
            break
    best = sorted(candidates, key=lambda x: (x[0], x[1], x[2], x[3], x[4]))[0]
    return list(best[2]), list(best[3]), list(best[4]), {"score": best[0], "max_abs_class_prop_deviation": best[1]}


def prepare_splits(root, out, seed=42):
    split_dir = ensure_dir(Path(out) / "splits")
    human = build_human_records(Path(root) / "RAVDESS")
    train_a, val_a, test_a, h_score = choose_human_actor_split(human, seed)
    human["split"] = "train"
    human.loc[human["actor_id"].isin(val_a), "split"] = "val"
    human.loc[human["actor_id"].isin(test_a), "split"] = "test"
    human.to_csv(split_dir / "human_8class_split.csv", index=False, encoding="utf-8-sig")
    h3 = human[human["label"].isin(COMMON_LABELS)].copy()
    h3["label_id"] = h3["label"].map(COMMON_LABEL_TO_ID).astype(int)
    h3.to_csv(split_dir / "human_3class_split.csv", index=False, encoding="utf-8-sig")

    dog, dog_audit = build_dog_records(root, out, seed)
    dog.to_csv(split_dir / "dog_5class_split.csv", index=False, encoding="utf-8-sig")
    d3 = dog[dog["label"].isin(COMMON_LABELS)].copy()
    d3["label_id"] = d3["label"].map(COMMON_LABEL_TO_ID).astype(int)
    d3.to_csv(split_dir / "dog_3class_split.csv", index=False, encoding="utf-8-sig")
    save_json(dog_audit, split_dir / "dog_duplicate_audit.json")

    return human, dog

class DynamicAudioCollator:
    def __call__(self, batch):
        audios = [b["audio"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        max_len = max(x.numel() for x in audios)
        x = torch.zeros(len(audios), max_len, dtype=torch.float32)
        mask = torch.zeros(len(audios), max_len, dtype=torch.long)
        for i, wav in enumerate(audios):
            x[i, : wav.numel()] = wav
            mask[i, : wav.numel()] = 1
        return {
            "input_values": x,
            "attention_mask": mask,
            "labels": labels,
            "paths": [b["path"] for b in batch],
        }


class AudioDataset(Dataset):
    def __init__(self, split_csv, split=None, sample_rate=16000):
        df = pd.read_csv(split_csv)
        if split is not None:
            df = df[df["split"] == split].copy()
        self.df = df.reset_index(drop=True)
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            "audio": load_audio(row["path"], self.sample_rate),
            "label": int(row["label_id"]),
            "path": row["path"],
        }


class WavLMClassifier(nn.Module):
    def __init__(self, num_classes, dropout=0.2, model_name=MODEL_NAME):
        super().__init__()
        from transformers import WavLMModel
        self.wavlm = WavLMModel.from_pretrained(model_name, local_files_only=True, use_safetensors=False)
        hidden = self.wavlm.config.hidden_size
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def masked_mean_pool(self, hidden, attention_mask):
        feature_mask = self.wavlm._get_feature_vector_attention_mask(hidden.shape[1], attention_mask)
        mask = feature_mask.to(hidden.device).unsqueeze(-1).float()
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    def forward(self, input_values, attention_mask=None, return_embedding=False):
        out = self.wavlm(input_values=input_values, attention_mask=attention_mask)
        emb = self.masked_mean_pool(out.last_hidden_state, attention_mask)
        logits = self.head(emb)
        if return_embedding:
            return logits, emb
        return logits


class FrozenTransferHead(nn.Module):
    def __init__(self, encoder, num_classes=3):
        super().__init__()
        self.wavlm = encoder.wavlm
        hidden = self.wavlm.config.hidden_size
        self.head = nn.Linear(hidden, num_classes)
        for p in self.wavlm.parameters():
            p.requires_grad = False

    def masked_mean_pool(self, hidden, attention_mask):
        feature_mask = self.wavlm._get_feature_vector_attention_mask(hidden.shape[1], attention_mask)
        mask = feature_mask.to(hidden.device).unsqueeze(-1).float()
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    def forward(self, input_values, attention_mask=None, return_embedding=False):
        with torch.no_grad():
            out = self.wavlm(input_values=input_values, attention_mask=attention_mask)
            emb = self.masked_mean_pool(out.last_hidden_state, attention_mask)
        logits = self.head(emb)
        if return_embedding:
            return logits, emb
        return logits


def state_hash(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def metrics_dict(y_true, y_pred, labels):
    ids = list(range(len(labels)))
    rep = classification_report(y_true, y_pred, labels=ids, target_names=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": rep,
    }


def plot_cm(y_true, y_pred, labels, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))), normalize="true")
    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 0.8), max(4, len(labels) * 0.7)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_epoch(model, loader, device, optimizer=None, scaler=None, amp=True, grad_clip=1.0):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    losses, yt, yp = [], [], []
    for batch in tqdm(loader, leave=False):
        x = batch["input_values"].to(device)
        mask = batch["attention_mask"].to(device)
        y = batch["labels"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(x, attention_mask=mask)
            loss = loss_fn(logits, y)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        pred = logits.argmax(dim=1).detach().cpu().numpy()
        yp.extend(pred.tolist())
        yt.extend(y.detach().cpu().numpy().tolist())
        losses.append(float(loss.detach().cpu()))
    return {"loss": float(np.mean(losses)), "y_true": yt, "y_pred": yp, "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0))}


def train_model(run_id, split_csv, out, labels, num_classes, cfg, gpu, transfer_from=None):
    ckpt = Path(out) / "checkpoints" / f"{run_id}_best.pt"
    metric_path = Path(out) / f"{run_id}_metrics.json"
    if ckpt.exists() and metric_path.exists():
        return json.loads(metric_path.read_text(encoding="utf-8")), str(ckpt)
    batch_size = int(cfg["batch_size"])
    while True:
        try:
            return _train_model_once(run_id, split_csv, out, labels, num_classes, cfg, gpu, batch_size, transfer_from)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size <= 1:
                raise
            batch_size = max(1, batch_size // 2)
            print(f"[OOM] {run_id}: reducing batch size to {batch_size}", flush=True)


def _train_model_once(run_id, split_csv, out, labels, num_classes, cfg, gpu, batch_size, transfer_from=None):
    set_seed(cfg["seed"])
    device = torch.device("cuda")
    start = time.time()
    if transfer_from is None:
        model = WavLMClassifier(num_classes, cfg["dropout"], cfg["model_name"]).to(device)
        trainable_scope = "all_parameters"
        before_hash = None
    else:
        state = torch.load(transfer_from, map_location="cpu")
        base = WavLMClassifier(state["num_classes"], cfg["dropout"], cfg["model_name"]).to(device)
        base.load_state_dict(state["state_dict"])
        model = FrozenTransferHead(base, num_classes).to(device)
        trainable_scope = "linear_head_only_encoder_frozen"
        before_hash = state_hash(model.wavlm)
        assert all(not p.requires_grad for p in model.wavlm.parameters())
    ds_train = AudioDataset(split_csv, "train", cfg["sample_rate"])
    ds_val = AudioDataset(split_csv, "val", cfg["sample_rate"])
    ds_test = AudioDataset(split_csv, "test", cfg["sample_rate"])
    gen = torch.Generator()
    gen.manual_seed(cfg["seed"])
    loader_kw = dict(num_workers=cfg["num_workers"], collate_fn=DynamicAudioCollator(), worker_init_fn=worker_init_fn, generator=gen)
    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False, **loader_kw)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False, **loader_kw)
    lr = cfg["transfer_lr"] if transfer_from else cfg["lr"]
    epochs = cfg["transfer_epochs"] if transfer_from else cfg["epochs"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    rows, best_f1, best_epoch, best_state = [], -1.0, 0, None
    print(f"[TRAIN] {run_id} gpu={gpu['gpu_name']} batch_size={batch_size} epochs={epochs} lr={lr} seed={cfg['seed']}", flush=True)
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, device, optimizer, scaler, cfg["amp"], cfg["gradient_clip"])
        with torch.no_grad():
            va = run_epoch(model, val_loader, device, None, None, cfg["amp"], cfg["gradient_clip"])
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_macro_f1": tr["macro_f1"], "val_loss": va["loss"], "val_macro_f1": va["macro_f1"]}
        rows.append(row)
        if va["macro_f1"] > best_f1:
            best_f1, best_epoch = va["macro_f1"], epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        pd.DataFrame(rows).to_csv(Path(out) / "logs" / f"{run_id}_train_log.csv", index=False, encoding="utf-8-sig")
        print(f"[EPOCH] {run_id} {epoch}/{epochs} val_macro_f1={va['macro_f1']:.4f} best={best_f1:.4f}", flush=True)
    model.load_state_dict(best_state)
    after_hash = state_hash(model.wavlm) if transfer_from else None
    if transfer_from and before_hash != after_hash:
        raise RuntimeError(f"{run_id}: frozen encoder hash changed.")
    with torch.no_grad():
        te = run_epoch(model, test_loader, device, None, None, cfg["amp"], cfg["gradient_clip"])
    y_true, y_pred = te["y_true"], te["y_pred"]
    metrics = metrics_dict(y_true, y_pred, labels)
    metrics.update({
        "run_id": run_id,
        "best_val_macro_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "runtime_sec": float(time.time() - start),
        "gpu": gpu["gpu_name"],
        "batch_size": batch_size,
        "epochs": epochs,
        "lr": lr,
        "seed": cfg["seed"],
        "trainable_scope": trainable_scope,
        "encoder_hash_before": before_hash,
        "encoder_hash_after": after_hash,
        "encoder_frozen_verified": bool(transfer_from is None or before_hash == after_hash),
    })
    ckpt = Path(out) / "checkpoints" / f"{run_id}_best.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "num_classes": num_classes,
        "labels": labels,
        "config": cfg,
        "model_name": cfg["model_name"],
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
    }, ckpt)
    save_json(metrics, Path(out) / f"{run_id}_metrics.json")
    pd.DataFrame({"path": ds_test.df["path"], "true": y_true, "pred": y_pred}).to_csv(Path(out) / "predictions" / f"{run_id}_test_predictions.csv", index=False, encoding="utf-8-sig")
    plot_cm(y_true, y_pred, labels, Path(out) / "figures" / f"{run_id}_confusion_matrix.png", run_id)
    return metrics, str(ckpt)


def extract_embeddings(run_id, ckpt_path, split_csv, out, cfg):
    out_npz = Path(out) / "embeddings" / f"{run_id}.npz"
    out_meta = Path(out) / "embeddings" / f"{run_id}_metadata.csv"
    if out_npz.exists() and out_meta.exists():
        return out_npz, out_meta
    state = torch.load(ckpt_path, map_location="cpu")
    model = WavLMClassifier(state["num_classes"], cfg["dropout"], cfg["model_name"]).to("cuda")
    model.load_state_dict(state["state_dict"], strict=False)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    ds = AudioDataset(split_csv, None, cfg["sample_rate"])
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], collate_fn=DynamicAudioCollator())
    embs, labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extract {run_id}"):
            x = batch["input_values"].to("cuda")
            mask = batch["attention_mask"].to("cuda")
            with torch.amp.autocast("cuda", enabled=cfg["amp"]):
                _, emb = model(x, mask, return_embedding=True)
            embs.append(emb.detach().cpu().numpy())
            labels.extend(batch["labels"].numpy().tolist())
    arr = np.concatenate(embs, axis=0)
    meta = pd.read_csv(split_csv).reset_index(drop=True)
    meta["embedding_row"] = np.arange(len(meta))
    np.savez_compressed(out_npz, embeddings=arr, labels=np.asarray(labels, dtype=np.int64))
    meta.to_csv(out_meta, index=False, encoding="utf-8-sig")
    return out_npz, out_meta



def train(out):
    setup_output_dirs(out)
    gpu = write_environment(out)
    save_json(CFG, out / "config.json")
    set_seed(CFG["seed"])
    jobs = [
        ("human_8class", out / "splits" / "human_8class_split.csv", HUMAN_LABELS, 8, None),
        ("dog_5class", out / "splits" / "dog_5class_split.csv", DOG_LABELS, 5, None),
        ("human_3class", out / "splits" / "human_3class_split.csv", COMMON_LABELS, 3, None),
        ("dog_3class", out / "splits" / "dog_3class_split.csv", COMMON_LABELS, 3, None),
    ]
    ckpts = {}
    for run_id, split_csv, labels, ncls, transfer in jobs:
        m, ckpt = train_model(run_id, split_csv, out, labels, ncls, CFG, gpu, transfer)
        ckpts[run_id] = ckpt

    save_json(ckpts, out / "trained.json")


def embed(out):
    cfg = CFG
    ckpts = json.loads((out / "trained.json").read_text(encoding="utf8"))
    dog_ckpt, human_ckpt, dog3_ckpt, human3_ckpt = [ckpts[k] for k in
        ("dog_5class", "human_8class", "dog_3class", "human_3class")]
    dog_h_npz, dog_h_meta = extract_embeddings("dog_encoder_on_human3", dog_ckpt, Path(out) / "splits" / "human_3class_split.csv", out, cfg)
    human_d_npz, human_d_meta = extract_embeddings("human_encoder_on_dog3", human_ckpt, Path(out) / "splits" / "dog_3class_split.csv", out, cfg)
    dog_self_npz, dog_self_meta = extract_embeddings("dog3_encoder_on_dog3", dog3_ckpt, Path(out) / "splits" / "dog_3class_split.csv", out, cfg)
    human_self_npz, human_self_meta = extract_embeddings("human3_encoder_on_human3", human3_ckpt, Path(out) / "splits" / "human_3class_split.csv", out, cfg)
