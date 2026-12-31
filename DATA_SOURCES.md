# Source recordings

Obtain the speech WAV subset of [RAVDESS](https://doi.org/10.5281/zenodo.1188976) under CC BY-NC-SA 4.0 and [DogEmotionSound](https://www.kaggle.com/datasets/choujun/dogemotionsound) from choujun. See also the [source study](https://doi.org/10.1016/j.eswa.2024.125213). The Kaggle listing identifies an Other license. We have not established explicit redistribution terms for these dog recordings. Review the applicable terms before use. The package distributes neither recordings nor clip-level derivatives.

Prepare a local directory with the following children. Retain original names and duplicates. Exclude the PKF sidecar from processing.

    audio/
        RAVDESS/Actor_01/ ... Actor_24/
        angry/
        anxious/
        happy/
        lonely/
        sad/

Expect 1,440 speech WAVs and 4,229 dog WAVs. Do not add nested copies or song files. The pipeline selects one canonical dog path per decoded PCM digest. Dog identity is unknown, so disjoint PCM groups do not establish dog-independent evaluation. Local work products can include paths, labels and extracted features. Do not redistribute them without appropriate permission.
