# Reproduction from source recordings

Use separate Python environments. Start in the repository with Python 3.11.2 for CPU stages. Install requirements-cpu.txt with pip. For CUDA use Python 3.10.20 and install PyTorch and torchaudio 2.6.0 from the CUDA 12.4 wheel index before installing requirements-gpu.txt. The training record fixes PyTorch and CUDA. The Transformers range is a compatibility recommendation. The original pretrained revision and full GPU dependency lock were not recorded. Populate the local Hugging Face cache with microsoft/wavlm-base including pytorch_model.bin before training. The original loader uses local files only. Record the chosen revision.

## All stages

    python reproduce.py all --data ../audio --work ../work --gpu-python ../gpu/bin/python

Supply the actual CUDA interpreter path. Start with a fresh private work directory. Keep paths fixed across stages. On Windows use the environment's Scripts/python.exe. The following individual commands are equivalent.

    python reproduce.py split --data ../audio --work ../work
    python reproduce.py extract --work ../work
    python reproduce.py stats --work ../work
    ../gpu/bin/python reproduce.py train --work ../work
    ../gpu/bin/python reproduce.py embed --work ../work
    python reproduce.py classify --work ../work
    python reproduce.py plot --work ../work

For aggregate-only diagnostic plots, use the plot command with an empty external directory. The figures summarize numerical comparisons and do not reproduce the manuscript typography.

## Protocol

wavlm_pipeline.py uses model.json, seed 42, 16 kHz mono audio and Windows-style path ordering. The human split holds out speakers. The dog split stratifies deduplicated clips before subsetting the three labels. Check the train, validation and test counts against results/counts.csv. Use identical audio decoders and resampling backends for exact PCM matching.

acoustics.py applies technical exclusions and conservative fingerprint and waveform checks. Human actors above 12 form the acoustic holdout. The dog holdout uses within-label shuffling with seed 20260728. Preserve the string ordering of speaker groups. analysis.py pools labels within each validation species for population z-scores. same_label.py resamples human speaker blocks and dog clips within labels for 9,999 draws with seed 20261127 and Holm adjustment. The contrast bootstrap uses 5,000 draws with seed 20260824. Unbalanced and balanced sensitivity draws use 5,000 replicates with seeds 20260818 and 20260819. Pattern tests use 2,000 permutations with seed 20260820. Compare generated tables by feature and contrast or emotion, and by species where applicable.

The encoder jobs use eight human and five dog source classes for transfer and three classes for self tasks. Training uses 30 epochs, batch size four, AdamW and validation macro-F1 checkpoint selection. classifiers.py uses seven classifiers and seeds 0 through 29. Self tasks fit on train plus validation and evaluate on fixed test sets. Transfer fits on repeated target splits with held-out actors or stratified dog clips. Compare runs by direction, classifier and seed. Normalize each confusion matrix by true class before averaging.

Sample order, decoding, dependency versions, accelerator kernels and mixed precision can affect results. Use a new work directory after changing inputs. Offline checks test the archived aggregates only. Complete GPU training and the full classifier sweep have not been repeated for this release.

## Decoder provenance

The original model pipeline tried several audio backends. We fixed its SciPy WAV branch for the model pathway to reproduce the archived PCM digests. That branch averages stereo integer samples before the dtype check, producing floating-point values on the original integer scale. This affects clipping for hashing and may affect model inputs. The original training logs do not independently identify the active decoder. Changing this order is a separate experiment. The openSMILE pathway uses soundfile and the static descriptors retain their own original loader.

## Environment records

Historical openSMILE extraction used Python 3.13.9, openSMILE 2.6.0, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3 and soundfile 0.14.0. The technical review used librosa 0.11.0. The CPU requirements describe the independently tested Python 3.11 environment. The classifier record used scikit-learn 1.8.0 and SciPy 1.17.1. No original GPU environment is required for the offline checks.

## Output checks

The statistics stage writes counts.csv, same_label_tests.csv, contrasts.csv, patterns.csv, sensitivity.csv and sample_bootstrap.csv. Classification writes runs.csv. Plotting expects complete generated tables when runs.csv exists. For the reference data use python verify.py. To test the same manuscript benchmarks against your generated aggregates, run python verify.py --results ../work. A difference from a published benchmark requires inspection, especially after retraining.
