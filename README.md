# Emotion acoustics in human speech and dog vocalizations

This research package accompanies *Comparative Analysis of Emotional Acoustic Features and Cross-Species Transferability of Emotion-Related Representations in Human Speech and Dog Vocalizations*. It separates acoustic validation from classification.

## Offline numerical checks

Use Python 3.11. Install the two verification dependencies once.

    python -m pip install -r requirements-verify.txt
    python verify.py

The checks use the six aggregate tables in results/. They sum archived partition counts, compare effect signs, inspect stored intervals, adjust stored probabilities and recompute four metrics from integer confusion counts. They cannot establish recording identity, regenerate bootstrap draws or train encoders without external inputs.

Expected classification totals are 576 human and 2,596 dog recordings. The independent acoustic validation set contains 1,577 clips. Of 18 comparisons, 12 agree in sign, 14 intervals exclude zero and 13 pass BH adjustment. Across 840 runs, mean logistic regression macro-F1 is 82.76% for human self, 93.66% for dog self, 72.40% for human to dog and 69.60% for dog to human.

See [Data sources](DATA_SOURCES.md) and [Reproduction](REPRODUCIBILITY.md) for the audio workflow. The root contains the stage modules and model configuration. The results directory contains only aggregates. Keep all locally generated files outside this tree.
