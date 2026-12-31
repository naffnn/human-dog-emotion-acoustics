import numpy as np
import pandas as pd
LABELS = ["angry", "happy", "sad"]
FEATURES = ["rms_cv", "zcr", "spectral_slope_db_per_khz", "crest_factor",
            "spectral_flatness", "spectralFlux_sma3_amean"]
N_BOOT = 9999
SEED = 20261127


def normalized_group_means(values, emotion, weights):
    total = weights.sum(axis=1, keepdims=True)
    pooled_mean = weights @ values / total
    pooled_variance = (weights @ (values ** 2)) / total - pooled_mean ** 2
    scale = np.sqrt(pooled_variance)
    results = []
    for label in LABELS:
        select = emotion == label
        subset = weights[:, select]
        mean = subset @ values[select] / subset.sum(axis=1, keepdims=True)
        results.append((mean - pooled_mean) / scale)
    return np.stack(results, axis=1)


def species_bootstrap(data, species, rng):
    panel = data[data.species.eq(species)]
    keys = ["sample_id", "emotion"]
    features = FEATURES
    wide = panel.pivot(index=keys, columns="feature", values="standardized_value")[features]
    values = wide.to_numpy()
    emotion = wide.index.get_level_values("emotion").to_numpy()
    estimate = normalized_group_means(values, emotion, np.ones((1, len(wide))))[0]
    draws = []
    if species == "Human":
        speakers = panel.drop_duplicates(keys).set_index(keys).speaker_block.reindex(wide.index)
        block, subject_ids = pd.factorize(speakers)
        n_subjects = len(subject_ids)
        if n_subjects != 12 or np.any(block < 0):
            raise ValueError("Expected 12 identified speakers in the locked sample.")
    # Dog clips are resampled within each label. There are no dog/session blocks.
    for start in range(0, N_BOOT, 256):
        batch = min(256, N_BOOT - start)
        if species == "Human":
            counts = rng.multinomial(n_subjects, np.full(n_subjects, 1 / n_subjects), size=batch)
            weights = counts[:, block]
        else:
            weights = np.empty((batch, len(wide)), dtype=np.int64)
            for label in LABELS:
                mask = emotion == label
                n_clips = int(mask.sum())
                weights[:, mask] = rng.multinomial(n_clips, np.full(n_clips, 1 / n_clips), size=batch)
        draws.append(normalized_group_means(values, emotion, weights))
    return estimate, np.concatenate(draws)


def pairwise_tests(data):
    rng = np.random.default_rng(SEED)
    human, human_draws = species_bootstrap(data, "Human", rng)
    dog, dog_draws = species_bootstrap(data, "Dog", rng)
    delta = human - dog
    draws = human_draws - dog_draws
    extreme = (np.abs(draws - delta) >= np.abs(delta)).sum(axis=0)
    raw_p = (extreme + 1) / (N_BOOT + 1)
    low, high = np.quantile(draws, [.025, .975], axis=0)
    results = []
    for i, emotion in enumerate(LABELS):
        for j, feature in enumerate(FEATURES):
            results.append((feature, emotion, delta[i, j], low[i, j], high[i, j], raw_p[i, j]))
    table = pd.DataFrame(results, columns=["feature", "emotion", "human_minus_dog_z", "ci_low", "ci_high", "p"])
    if len(table) != 18 or not np.isfinite(table.select_dtypes("number")).all().all():
        raise ValueError("Expected 18 finite same-label comparisons.")
    order = np.argsort(table.p.to_numpy())
    adjusted = np.empty(len(table))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(table.p.to_numpy()[order] * np.arange(len(table), 0, -1)))
    return table.assign(p_holm=adjusted)
