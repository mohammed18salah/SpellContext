# Data acquisition

The app's synthetic demo runs without downloads. Reproducing the research requires obtaining the corpora directly from their publishers and following the applicable terms.

    python scripts/download_data.py
    python scripts/prepare_data.py

Verify source and split digests against the [historical pins](source_checksums.json). The downloader validates and records the publisher bytes. Norvig's supplied file is big.txt. Mitton's official index links the working missp.dat endpoint, stored locally as birkbeck.dat. These commands produce ignored local outputs. [Legal and provenance notes](../THIRD_PARTY_NOTICES.md) · [Experiment workflow](../docs/REPRODUCIBILITY.md)
