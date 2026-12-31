"""Evaluate frozen representations with fixed self and repeated target splits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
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
COMMON_LABELS = ["angry", "happy", "sad"]
def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path):
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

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


class PrototypeClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, metric="euclidean"):
        self.metric = metric

    def fit(self, x, y):
        self.classes_ = np.asarray(sorted(np.unique(y)))
        self.centroids_ = np.vstack([np.asarray(x)[np.asarray(y) == c].mean(axis=0) for c in self.classes_])
        if self.metric == "cosine":
            self.centroids_ = self.centroids_ / np.clip(np.linalg.norm(self.centroids_, axis=1, keepdims=True), 1e-12, None)
        return self

    def predict(self, x):
        x = np.asarray(x)
        if self.metric == "cosine":
            x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
            return self.classes_[np.argmax(x @ self.centroids_.T, axis=1)]
        dist = ((x[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[np.argmin(dist, axis=1)]


def make_classifier(name, seed):
    if name == "linear_probe_sgd":
        return Pipeline([("scaler", StandardScaler()), ("clf", SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=5000, tol=1e-4, random_state=seed))])
    if name == "logistic_regression":
        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed))])
    if name == "linear_svm":
        return Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=seed, max_iter=100000))])
    if name == "rbf_svm":
        return Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, gamma="scale", kernel="rbf", class_weight="balanced", random_state=seed))])
    if name == "prototype_euclidean":
        return Pipeline([("scaler", StandardScaler()), ("clf", PrototypeClassifier("euclidean"))])
    if name == "prototype_cosine":
        return Pipeline([("scaler", StandardScaler()), ("norm", Normalizer()), ("clf", PrototypeClassifier("cosine"))])
    if name == "knn":
        return Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))])
    raise ValueError(name)


CLASSIFIERS = ["logistic_regression", "linear_svm", "rbf_svm", "prototype_euclidean", "prototype_cosine", "knn", "linear_probe_sgd"]


def load_features(npz, meta, audit_dir=None):
    z = np.load(npz, allow_pickle=False)
    x = z["embeddings"]
    audit = {
        "npz": str(npz),
        "shape": list(x.shape),
        "nan_count": int(np.isnan(x).sum()),
        "posinf_count": int(np.isposinf(x).sum()),
        "neginf_count": int(np.isneginf(x).sum()),
    }
    if audit["nan_count"] or audit["posinf_count"] or audit["neginf_count"]:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if audit_dir is not None:
        ensure_dir(audit_dir)
        name = Path(npz).stem + "_feature_nonfinite_audit.json"
        save_json(audit, Path(audit_dir) / name)
    return x, z["labels"], pd.read_csv(meta)


def iter_classifier_runs(
    jobs, repeats, audit_dir, completed_keys=(), recover_predictions=None, planned_splits=None
):
    for direction, npz, meta_path, split_mode in jobs:
        x, y, meta = load_features(npz, meta_path, audit_dir)
        for seed in range(repeats):
            if planned_splits is not None:
                train_mask, test_mask, split_note = planned_splits[direction, seed]
            elif split_mode == "fixed_train_val_test":
                train_mask = meta["split"].isin(["train", "val"]).to_numpy()
                test_mask = (meta["split"] == "test").to_numpy()
                if direction == "Human Self":
                    split_note = {
                        "train_val_actors": sorted(meta.loc[train_mask, "actor_id"].unique().tolist()),
                        "test_actors": sorted(meta.loc[test_mask, "actor_id"].unique().tolist()),
                        "actor_intersection": sorted(set(meta.loc[train_mask, "actor_id"]) & set(meta.loc[test_mask, "actor_id"])),
                        "repeat_changes": "classifier_random_seed_only",
                    }
                else:
                    split_note = {
                        "train_val_counts": pd.Series(y[train_mask]).value_counts().sort_index().to_dict(),
                        "test_counts": pd.Series(y[test_mask]).value_counts().sort_index().to_dict(),
                        "hash_intersection": sorted(set(meta.loc[train_mask, "pcm_sha256"]) & set(meta.loc[test_mask, "pcm_sha256"])),
                        "repeat_changes": "classifier_random_seed_only",
                    }
            elif direction == "Dog->Human":
                actors = np.asarray(sorted(meta["actor_id"].unique()))
                rng = np.random.default_rng(seed)
                ok = False
                for _ in range(500):
                    test_actors = set(rng.choice(actors, size=5, replace=False).tolist())
                    train_mask = ~meta["actor_id"].isin(test_actors).to_numpy()
                    test_mask = meta["actor_id"].isin(test_actors).to_numpy()
                    if len(set(y[train_mask])) == 3 and len(set(y[test_mask])) == 3:
                        ok = True
                        break
                if not ok:
                    raise RuntimeError(f"Could not make actor-independent split seed={seed}")
                split_note = {
                    "train_actors": sorted(meta.loc[train_mask, "actor_id"].unique().tolist()),
                    "test_actors": sorted(meta.loc[test_mask, "actor_id"].unique().tolist()),
                    "actor_intersection": [],
                }
            else:
                idx = np.arange(len(y))
                train_idx, test_idx = train_test_split(idx, test_size=0.20, random_state=seed, stratify=y)
                train_mask = np.zeros(len(y), dtype=bool)
                test_mask = np.zeros(len(y), dtype=bool)
                train_mask[train_idx] = True
                test_mask[test_idx] = True
                split_note = {
                    "train_counts": pd.Series(y[train_mask]).value_counts().sort_index().to_dict(),
                    "test_counts": pd.Series(y[test_mask]).value_counts().sort_index().to_dict(),
                    "hash_intersection": sorted(set(meta.loc[train_mask, "pcm_sha256"]) & set(meta.loc[test_mask, "pcm_sha256"])),
                }
            test_samples = meta.loc[test_mask]
            true = y[test_mask]
            for clf_name in CLASSIFIERS:
                key = (direction, clf_name, seed)
                if key in completed_keys:
                    continue
                pred = None
                if recover_predictions is not None:
                    pred = recover_predictions(key, test_samples, true)
                recovered = pred is not None
                if not recovered:
                    clf = make_classifier(clf_name, seed)
                    clf.fit(x[train_mask], y[train_mask])
                    pred = clf.predict(x[test_mask])
                m = metrics_dict(true, pred, COMMON_LABELS)
                metrics = {
                    "direction": direction,
                    "classifier": clf_name,
                    "seed": seed,
                    "split_mode": split_mode,
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                    "weighted_f1": m["weighted_f1"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "split_note": json.dumps(split_note, ensure_ascii=False),
                }
                yield metrics, test_samples, true, pred, recovered

CACHED_TASKS = (
    ("Human Self", "human3_encoder_on_human3", "fixed_train_val_test"),
    ("Dog Self", "dog3_encoder_on_dog3", "fixed_train_val_test"),
    ("Human->Dog", "human_encoder_on_dog3", "repeated_target_split"),
    ("Dog->Human", "dog_encoder_on_human3", "repeated_target_split"),
)
def cached_jobs(cache):
    jobs = []
    for direction, stem, split_mode in CACHED_TASKS:
        features = cache / f"{stem}.npz"
        metadata = cache / f"{stem}_metadata.csv"
        with np.load(features) as archive:
            labels = archive["labels"]
            feature_count = len(archive["embeddings"])
        samples = pd.read_csv(metadata)
        if (
            feature_count != len(samples)
            or not np.array_equal(samples["embedding_row"], np.arange(feature_count))
            or not np.array_equal(samples["label_id"], labels)
            or not np.array_equal(samples["label"], np.asarray(COMMON_LABELS)[labels])
        ):
            raise ValueError(f"Features and sample metadata disagree: {stem}")
        jobs.append((direction, features, metadata, split_mode))
    return jobs


def summary(metrics, true, pred):
    cm = confusion_matrix(true, pred, labels=range(3))
    fields = ("direction", "classifier", "seed", "split_mode", "macro_f1",
              "accuracy", "macro_precision", "macro_recall")
    result = {key: metrics[key] for key in fields}
    for i, x in enumerate(COMMON_LABELS):
        for j, y in enumerate(COMMON_LABELS):
            result[f"n_{x}_{y}"] = cm[i, j]
    return result


def classify(out):
    jobs = cached_jobs(out / "embeddings")
    with threadpool_limits(limits=1):
        runs = [summary(m, y, p) for m, _, y, p, _ in iter_classifier_runs(
            jobs, 30, out / "audits")]
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
