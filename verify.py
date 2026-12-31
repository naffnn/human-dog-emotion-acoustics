from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results"
LABELS = ["angry", "happy", "sad"]
FEATURES = ["rms_cv", "zcr", "spectral_slope_db_per_khz", "crest_factor",
            "spectral_flatness", "spectralFlux_sma3_amean"]


def read(name):
    return pd.read_csv(ROOT / (name + ".csv"), float_precision="round_trip")


def bh(p):
    order = np.argsort(p)
    ranked = np.asarray(p)[order] * len(p) / np.arange(1, len(p) + 1)
    return np.minimum.accumulate(ranked[::-1])[::-1][np.argsort(order)]


def verify():
    counts = read("counts")
    assert not counts.duplicated(["species","partition","task","emotion"]).any()
    assert len(counts)==30 and (counts.n>0).all()
    c = counts.groupby(["task","species","partition"]).n.sum()
    print("Archived partition counts (audio identity requires source files):")
    for species, expected in [("Human",576),("Dog",2596)]:
        total = c["classification",species].sum()
        print(species, total)
        assert total == expected
    n = c["acoustics"].xs("validation",level="partition").sum()
    print("Acoustic validation",n)
    assert n == 1577
    e = read("contrasts")
    assert len(e)==18 and not e.duplicated(["feature","contrast"]).any()
    np.testing.assert_allclose(e.delta_human-e.delta_dog,e.delta_difference)
    agree = e.delta_human*e.delta_dog>0
    exclude = (e.CI_lower>0)|(e.CI_upper<0)
    assert (e.CI_lower<=e.CI_upper).all()
    q = bh(e.raw_p)
    np.testing.assert_allclose(q,e.BH_adjusted_p)
    assert (agree==e.same_direction).all() and (exclude==e.ci_excludes_zero).all()
    assert ((q<.05)==e.bh_significant).all()
    print("Direction agreement",agree.sum(),"/",len(e),"archived CIs excluding zero",exclude.sum(),"BH from archived p",sum(q<.05))
    assert (agree.sum(),exclude.sum(),sum(q<.05))==(12,14,13)
    p = read("patterns").set_index("feature")
    np.testing.assert_allclose(bh(p.permutation_p_value),p.permutation_q_bh)
    rms = np.sqrt((e.delta_difference**2).groupby(e.feature).mean())
    np.testing.assert_allclose(rms.loc[p.index],p.interaction_effect_rms_cliffs_delta_difference)
    s = read("sensitivity")
    assert len(s)==36 and (s.original_delta*s.balanced_bootstrap_median>0).all()
    h = read("same_label_tests").sort_values("p")
    np.testing.assert_allclose(np.minimum(1,np.maximum.accumulate(h.p.to_numpy()*np.arange(len(h),0,-1))),h.p_holm)
    print("Holm from archived p",sum(h.p_holm<.05))
    classification_checks()
    print("Resampling, split identity and training require local data.")


def classification_checks():
    runs = read("runs")
    assert runs.direction.nunique()==4 and runs.classifier.nunique()==7
    fixed = runs.direction.str.endswith("Self")
    assert (runs.split_mode == np.where(fixed,"fixed_train_val_test","repeated_target_split")).all()
    sizes = runs.groupby(["direction", "classifier"]).seed
    assert len(runs) == 840 and len(sizes) == 28
    assert all(sorted(g) == list(range(30)) for _, g in sizes)
    cols = ["n_" + x + "_" + y for x in LABELS for y in LABELS]
    cm = runs[cols].to_numpy().reshape(-1, 3, 3)
    assert cm.sum() == 236460 and cm.min() >= 0
    tp = cm.diagonal(axis1=1, axis2=2)
    support, predicted = cm.sum(axis=2), cm.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp, dtype=float), where=predicted > 0)
    values = np.column_stack([tp.sum(axis=1) / support.sum(axis=1), precision.mean(axis=1),
                              (tp / support).mean(axis=1), (2 * tp / (support + predicted)).mean(axis=1)])
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    np.testing.assert_allclose(values, runs[metrics], rtol=0, atol=1e-12)
    lr = runs[runs.classifier == "logistic_regression"]
    for task, expected in zip(["Human Self", "Dog Self", "Human->Dog", "Dog->Human"],
                              [82.76, 93.66, 72.40, 69.60]):
        idx = lr.index[lr.direction == task]
        means = values[idx].mean(axis=0) * 100
        assert round(means[3], 2) == expected
        print(task, "mean metrics (%)", means.round(2))
        print((cm[idx] / support[idx, :, None]).mean(axis=0).round(4))
    print("Metrics recomputed from confusion counts:",len(runs))



if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    import argparse
    parser = argparse.ArgumentParser(description="Test published benchmarks against aggregate CSVs.")
    parser.add_argument("--results",type=Path,default=ROOT)
    ROOT = parser.parse_args().results
    verify()
