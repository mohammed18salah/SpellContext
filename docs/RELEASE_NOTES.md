# SpellContext v1.0.0 — Initial Open Source Release

SpellContext is an explainable spelling correction research project and offline local application. It implements deterministic unrestricted Damerau–Levenshtein lookup, a unigram prior, a normalized directional error channel, and two-sided smoothed bigram ranking.

## Verified research

- Isolated test (5,219 pairs). M1 improved Top-1 from 22.78% to 38.17% (+15.39 points). Candidate coverage was 54.51%.
- Matched synthetic contextual test (1,617 examples). M2 improved Top-1 from 52.26% to 58.50% (+6.25 points). Candidate coverage was 80.77%.
- The contextual error position is known. Selection favors targets occurring in unused held-out sentences. Candidate range, sparse counts, and the finite vocabulary constrain the results.

## Local use and license

The React interface includes a correction workspace, Model Lab, Candidate Explorer, Algorithm Visualizer, Analytics, Error Analysis, and Research. Install Python 3.11+ and Node.js 22+, then follow the [installation guide](https://github.com/mohammed18salah/SpellContext/blob/v1.0.0/docs/APPLICATION.md). A new checkout uses a clearly labeled synthetic demo. The original code is MIT-licensed. Corpora, frozen model bundles, private academic files, and full prediction records are distributed separately only where authorized. [Third-party terms](https://github.com/mohammed18salah/SpellContext/blob/v1.0.0/THIRD_PARTY_NOTICES.md)
