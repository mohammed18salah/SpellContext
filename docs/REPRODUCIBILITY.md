# Reproduce the experiments

The benchmark reports come from three verified Kaggle CPU experiments. The source and traceable metadata are here. Download the source corpora only where their terms permit, and keep corpora, checkpoints, and models in private storage. Public demo use needs none of them. [Source and split digests](../data/source_checksums.json) · [Notices](../THIRD_PARTY_NOTICES.md)

## Recreate the data

Follow the [data acquisition instructions](../data/README.md). Birkbeck's eligible subset retains 34,790 of 36,133 observed pairs. Original forms are parsed from dollar-headed groups. Keep nonempty, distinct, single ASCII words after lowercase NFC normalization. Remove repeated normalized pairs, with ambiguous distinct mappings retained. Split by correct word with seed 42. For Norvig, normalize and remove repeated sentences before separately splitting. The training, validation, and test divisions contain 40,608, 8,702, and 8,702 sentences.

The frozen results rely on Birkbeck partitions of 24,305 training, 5,266 validation, and 5,219 test pairs. Birkbeck supplies both the experimental test errors and training-only channel estimates from disjoint target groups. Exclusive test use, when required, calls for a separate training source. Correct targets and exact pairs are disjoint, and observed spellings may recur under different targets.

## Historical Kaggle stages

1. Build the development package with python scripts/build_phase5_package.py. The package contains train and validation, and its manifest identifies each file. Generate the matching notebook pin with python scripts/build_phase5_notebook.py if building new input bytes. Run the [baseline notebook](../kaggle/notebooks/SpellContext_05_Baseline.ipynb) on Kaggle CPU with the authorized development-only input. It fits M0 and M1 on training and evaluates isolated validation.
2. Keep the Phase 5 model immutable. The [contextual notebook](../kaggle/notebooks/SpellContext_07_Contextual.ipynb) fits bigrams on training sentences, matches Birkbeck validation targets to unused validation sentences, and explores fifteen settings (α in 0.01, 0.1, 1 and λ in 0, 0.25, 0.5, 1, 2). Highest Top-1, then highest Top-3, then smallest λ, then smallest α determines the selected setting.
3. Freeze the chosen pair before using the [final notebook](../kaggle/notebooks/SpellContext_08_Final_Evaluation.ipynb). Retain independent held-out data and compare on shared cohorts, following the [frozen evaluation protocol](FINAL_EVALUATION_PROTOCOL.md).

Historical paths and hashes are in [Kaggle input checksums](../kaggle/ready/phase8/evaluation_checksums.json). For authorized holders of the exact original archives, the Python importers accept --archive-dir and check the published historical pins before preserving results. The archive builders for later historical stages require those original verified receipts and artifacts. The synthetic verification scripts exercise the package protocols without those archives.

## Reconstruct a usable model bundle

With the authorized training-split files available on a Kaggle CPU runner, run this from a checkout mounted there. Substitute your own private input location for the training folder.

    python scripts/reconstruct_models.py --train /kaggle/input/your-private-data/train --output /kaggle/working/reconstructed

The command requires the two historical training file digests. It reconstructs the frequency and error models and the bigram using the selected settings, then writes payloads plus transport checksums. The resulting envelopes have new reconstruction provenance and are distinct from the original frozen files. No validation or test file is needed by this command.

For authorized local use, place the three generated files in artifacts/models/reconstructed/ and set SPELLCONTEXT_MODEL_MODE=reconstructed before starting the API. The app verifies both file hashes and vocabulary agreement. Holders of the exact original two research model artifacts may choose SPELLCONTEXT_MODEL_MODE=frozen and place them at artifacts/models/phase5/noisy_channel.json and artifacts/models/phase7/bigram_v1.json. Both paths and the logs are ignored by Git.
