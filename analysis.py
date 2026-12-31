"""Locked validation analysis. The three resampling streams are independent."""
import numpy as np
import pandas as pd
import sys, math
SEED = 20260818
N_BOOT = 5000
N_PERM = 2000
SPECIES = ("Human", "Dog")
EMOTIONS = ("angry", "happy", "sad")
CONTRASTS = (("angry", "happy", "A-H"), ("angry", "sad", "A-S"), ("happy", "sad", "H-S"))
FEATURES = ['rms_cv', 'spectral_slope_db_per_khz', 'spectral_flatness', 'zcr', 'crest_factor', 'spectralFlux_sma3_amean']
def standardize(validation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = validation.copy()
    rows = []
    for species in SPECIES:
        mask = z["species"].eq(species)
        for feature in FEATURES:
            mean = float(z.loc[mask, feature].mean())
            sd = float(z.loc[mask, feature].std(ddof=0))
            if not np.isfinite(sd) or sd <= 0:
                raise ValueError(f"Invalid normalization SD: {species} {feature}")
            z.loc[mask, feature] = (z.loc[mask, feature] - mean) / sd
            rows.append({
                "species": species,
                "feature": feature,
                "analysis_split": "validation",
                "pooled_emotions": "angry+happy+sad",
                "mean": mean,
                "std_ddof0": sd,
                "formula": "z=(x-species_mean)/species_sd",
            })
    return z, pd.DataFrame(rows)


def cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(X>Y)-P(X<Y), computed in O((n+m)log(m))."""
    x = np.asarray(x, dtype=float)
    ys = np.sort(np.asarray(y, dtype=float))
    left = np.searchsorted(ys, x, side="left")
    right = np.searchsorted(ys, x, side="right")
    wins = left.sum(dtype=float)
    ties = (right - left).sum(dtype=float)
    u = wins + 0.5 * ties
    return float(2.0 * u / (len(x) * len(y)) - 1.0)


def smd(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled = math.sqrt(max(((nx - 1) * vx + (ny - 1) * vy) / max(nx + ny - 2, 1), 0.0))
    return float((np.mean(x) - np.mean(y)) / pooled) if pooled > 0 else np.nan


def bh_adjust(pvalues: pd.Series) -> pd.Series:
    p = pvalues.to_numpy(dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0, 1)
    return pd.Series(out, index=pvalues.index)


def effect_tables(z: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_species = {}
    for species in SPECIES:
        rows = []
        for feature in FEATURES:
            groups = {emotion: z.loc[z["species"].eq(species) & z["emotion"].eq(emotion), feature].to_numpy(dtype=float) for emotion in EMOTIONS}
            for first, second, label in CONTRASTS:
                x, y = groups[first], groups[second]
                rows.append({
                    "feature": feature,
                    "species": species,
                    "contrast": label,
                    "emotion_1": first,
                    "emotion_2": second,
                    "n_1": len(x),
                    "n_2": len(y),
                    "cliffs_delta": cliff_delta(x, y),
                    "standardized_mean_difference": smd(x, y),
                    "z_mean_difference": float(np.mean(x) - np.mean(y)),
                    "z_median_difference": float(np.median(x) - np.median(y)),
                })
        by_species[species] = pd.DataFrame(rows)
    return by_species["Human"], by_species["Dog"]


def interaction_analysis(z: pd.DataFrame, human: pd.DataFrame, dog: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for feature in FEATURES:
        hv = human[human["feature"].eq(feature)].set_index("contrast").loc[[x[2] for x in CONTRASTS], "cliffs_delta"].to_numpy(dtype=float)
        dv = dog[dog["feature"].eq(feature)].set_index("contrast").loc[[x[2] for x in CONTRASTS], "cliffs_delta"].to_numpy(dtype=float)
        observed = float(np.sqrt(np.mean((hv - dv) ** 2)))
        groups = {(species, emotion): z.loc[z["species"].eq(species) & z["emotion"].eq(emotion), feature].to_numpy(dtype=float) for species in SPECIES for emotion in EMOTIONS}
        perm_stats = np.empty(N_PERM, dtype=float)
        for i in range(N_PERM):
            pg = {}
            for emotion in EMOTIONS:
                hvals, dvals = groups[("Human", emotion)], groups[("Dog", emotion)]
                combined = np.concatenate([hvals, dvals])
                order = rng.permutation(len(combined))
                pg[("Human", emotion)] = combined[order[:len(hvals)]]
                pg[("Dog", emotion)] = combined[order[len(hvals):]]
            vectors = {}
            for species in SPECIES:
                vectors[species] = np.array([cliff_delta(pg[(species, a)], pg[(species, b)]) for a, b, _ in CONTRASTS])
            perm_stats[i] = np.sqrt(np.mean((vectors["Human"] - vectors["Dog"]) ** 2))
        p = float((1 + np.sum(perm_stats >= observed)) / (N_PERM + 1))
        rows.append({
            "feature": feature,
            "interaction_effect_rms_cliffs_delta_difference": observed,
            "permutation_iterations": N_PERM,
            "permutation_p_value": p,
            "permutation_null_median": float(np.median(perm_stats)),
            "permutation_null_95pct": float(np.quantile(perm_stats, 0.95)),
            "interpretation_note": "Auxiliary rank-based species-by-emotion pattern test; non-significance is not proof of equivalence.",
        })
    result = pd.DataFrame(rows)
    result["permutation_q_bh"] = bh_adjust(result["permutation_p_value"])
    return result


def replay(base, z: pd.DataFrame, features: list[str], balanced: bool, seed: int):
    rng = np.random.default_rng(seed)
    delta_rows, median_rows = [], []
    for feature in features:
        groups = {(s, e): z.loc[z.species.eq(s) & z.emotion.eq(e), feature].to_numpy(float)
                  for s in SPECIES for e in EMOTIONS}
        min_n = min(map(len, groups.values()))
        for draw in range(1, N_BOOT + 1):
            sampled = {k: rng.choice(v, size=min_n if balanced else len(v), replace=True)
                       for k, v in groups.items()}
            row = {"feature": feature, "draw": draw}
            for s in SPECIES:
                for e in EMOTIONS:
                    row[f"median_{s}_{e}"] = float(np.median(sampled[(s, e)]))
                for a, b, contrast in CONTRASTS:
                    delta_rows.append({"feature": feature, "draw": draw, "species": s,
                                       "contrast": contrast,
                                       "delta": base.cliff_delta(sampled[(s, a)], sampled[(s, b)])})
            median_rows.append(row)
    return pd.DataFrame(delta_rows), pd.DataFrame(median_rows)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta P(X>Y)-P(X<Y), with ties contributing zero."""
    x = np.asarray(x, dtype=float)
    y = np.sort(np.asarray(y, dtype=float))
    less = np.searchsorted(y, x, side="left").sum()
    less_or_equal = np.searchsorted(y, x, side="right").sum()
    greater = len(x) * len(y) - less_or_equal
    return float((less - greater) / (len(x) * len(y)))


def build_delta_difference(data) -> pd.DataFrame:
    rng = np.random.default_rng(20260824)
    rows = []
    for feature in data["feature"].drop_duplicates():
        f = data[data["feature"].eq(feature)]
        for a, b, contrast in CONTRASTS:
            groups = {}
            observed = {}
            for species in ("Human", "Dog"):
                x = f[f["species"].eq(species) & f["emotion"].eq(a)]["standardized_value"].to_numpy(float)
                y = f[f["species"].eq(species) & f["emotion"].eq(b)]["standardized_value"].to_numpy(float)
                groups[species] = (x, y)
                observed[species] = cliffs_delta(x, y)
            draws = np.empty(N_BOOT, dtype=float)
            for i in range(N_BOOT):
                ds = {}
                for species in ("Human", "Dog"):
                    x, y = groups[species]
                    ds[species] = cliffs_delta(rng.choice(x, len(x), True), rng.choice(y, len(y), True))
                draws[i] = ds["Human"] - ds["Dog"]
            diff = observed["Human"] - observed["Dog"]
            lo, hi = np.quantile(draws, [.025, .975])
            # Two-sided bootstrap sign probability with finite-sample correction.
            lower_tail = (1 + np.sum(draws <= 0)) / (N_BOOT + 1)
            upper_tail = (1 + np.sum(draws >= 0)) / (N_BOOT + 1)
            p = min(1.0, 2 * min(lower_tail, upper_tail))
            rows.append({
                "feature": feature, "contrast": contrast,
                "delta_human": observed["Human"], "delta_dog": observed["Dog"],
                "delta_difference": diff, "CI_lower": lo, "CI_upper": hi,
                "raw_p": p,
                "same_direction": bool(np.sign(observed["Human"]) == np.sign(observed["Dog"])),
                "significant_magnitude_difference": bool(lo > 0 or hi < 0),
                "bootstrap_draws": N_BOOT, "seed": 20260824,
            })
    out = pd.DataFrame(rows)
    out["BH_adjusted_p"] = bh_adjust(out.raw_p)
    out["ci_excludes_zero"] = out.pop("significant_magnitude_difference")
    out["bh_significant"] = out.BH_adjusted_p < .05
    return out


def analyze(out):
    from same_label import pairwise_tests
    partition_counts(out)
    data = pd.read_csv(out / "acoustics.csv")
    z, scales = standardize(data.loc[data.analysis_split.eq("validation")].copy())
    long = z.rename(columns={"speaker_id":"speaker_block"}).melt(
        id_vars=["sample_id", "species", "emotion", "speaker_block"],
        value_vars=FEATURES, var_name="feature", value_name="standardized_value")
    pairwise_tests(long).to_csv(out / "same_label_tests.csv", index=False)
    build_delta_difference(long).to_csv(out / "contrasts.csv", index=False)
    human, dog = effect_tables(z)
    patterns = interaction_analysis(z,human,dog,np.random.default_rng(SEED+2))
    patterns.drop(columns="interpretation_note").to_csv(out / "patterns.csv", index=False)
    keys = ["species","feature","contrast"]
    observed = pd.concat([human,dog])[keys+["cliffs_delta"]].rename(columns={"cliffs_delta":"original_delta"})
    for balanced in (False,True):
        draws,_ = replay(sys.modules[__name__],z,FEATURES,balanced,SEED+int(balanced))
        summary = draws.groupby(keys).delta.agg(
            median="median",ci_lower=lambda x:x.quantile(.025),ci_upper=lambda x:x.quantile(.975))
        table = observed.merge(summary.reset_index(),on=keys,validate="one_to_one")
        if balanced:
            table = table.rename(columns={"median":"balanced_bootstrap_median"})
        table.to_csv(out / ("sensitivity.csv" if balanced else "sample_bootstrap.csv"),index=False)


def partition_counts(out):
    rows = []
    for species in SPECIES:
        split = pd.read_csv(out / "splits" / f"{species.lower()}_3class_split.csv")
        rows.append(split.groupby(["split","label"]).size().rename("n").reset_index()
                    .rename(columns={"split":"partition","label":"emotion"})
                    .assign(species=species,task="classification"))
    data = pd.read_csv(out / "acoustics.csv")
    for species,g in data.groupby("species"):
        rows.append(g.groupby(["analysis_split","emotion"]).size().rename("n").reset_index()
                    .rename(columns={"analysis_split":"partition"})
                    .assign(species=species,task="acoustics"))
    pd.concat(rows).to_csv(out/"counts.csv",index=False)
