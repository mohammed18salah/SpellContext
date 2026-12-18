# SpellContext

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-306998)
![FastAPI](https://img.shields.io/badge/API-FastAPI-087f75)
![React and TypeScript](https://img.shields.io/badge/UI-React%20%2B%20TypeScript-245b8a)
[![MIT for original code](https://img.shields.io/badge/Code%20license-MIT-234b69)](LICENSE)

SpellContext corrects a selected English spelling using an explainable statistical NLP pipeline. It compares a unigram baseline, a probabilistic noisy channel, and a contextual bigram ranker. The local application shows how candidate retrieval and individual score components affect the answer.

![Actual SpellContext workspace with the farm correction demonstration](assets/screenshots/01-workspace.png)

The screenshot shows the original local research app. The current interface supports English and Arabic and underlines words outside the active vocabulary. A clean clone starts with a labeled **synthetic demo**. Archived research metrics remain visible. The historical corpus-trained models require separately authorized inputs. [Reproduce or load models](docs/REPRODUCIBILITY.md)

## Why context matters

Several intended words can plausibly produce the same spelling. Frequency supplies a useful prior, an error model gives credit to plausible edits, and adjacent words can change which candidate fits best. SpellContext measures each improvement with a shared candidate set and includes both successful corrections and regressions.

## Start locally

Install Python 3.11+ and Node.js 22+. The app requires no corpus download, API token, or external correction service for the demo.

On Windows, run from the repository root in PowerShell:

~~~powershell
.\scripts\setup_app.ps1
.\scripts\start_app.ps1
~~~

On Linux or macOS:

~~~bash
python3 -m venv .app-venv
.app-venv/bin/python -m pip install -r app/backend/requirements.txt
npm ci --prefix app/frontend
npm run build --prefix app/frontend
.app-venv/bin/python scripts/run_app_backend.py
~~~

In a second terminal run npm run dev --prefix app/frontend. Open the [interface](http://127.0.0.1:5173) or [API documentation](http://127.0.0.1:8765/docs). The [application guide](docs/APPLICATION.md) includes shutdown, production, and API request and response examples.

## Deploy from GitHub

Import this repository into Vercel using the repository root and the Services preset. Public requests use the React service and its API function. The function calls the private FastAPI demo service through a Vercel binding. [Vercel deployment guide](docs/VERCEL.md)

## How it works

~~~mermaid
flowchart LR
  A["React: word or selected token"] --> B["FastAPI: validate and tokenize"]
  B --> C["Shared deletion-signature index"]
  C --> D["Exact unrestricted edit distance"]
  D --> E["M0: unigram"]
  D --> F["M1: prior + channel"]
  F --> G["M2: neighboring bigrams"]
  E --> H["Rankings and score components"]
  F --> H
  G --> H
~~~

Insertion, deletion, substitution and adjacent transposition each cost one. Lookup with zero, one or two deletions proposes a superset. Exact unrestricted Damerau–Levenshtein verification keeps vocabulary words at distance 1 or 2 and excludes the original token. Sort by descending score, then distance and lexical order.

| Model | Ranking score |
| --- | --- |
| M0 | log P(w), where P(w) = C(w)/N from training tokens |
| M1 | log P(w) + log P(x given w) |
| M2 | M1 + λ × [log Pα(w given left) + log Pα(right given w)] |

M1's directional channel smooths edit types, legal positions and emissions and sums one- and two-step paths. M2 uses additive smoothing over supported next tokens, including the stop and unknown outcomes. Validation selected α = 0.01 and λ = 1.0. Scores describe rankings and are uncalibrated as probabilities of a correct suggestion. [Full methods and citations](docs/METHOD.md)

## Data and experimental protocol

- Norvig’s big.txt supplies unigram and bigram counts. After normalization and deduplication, 58,012 sentences remain. The separate train, validation, and test sets contain 40,608, 8,702, and 8,702 sentences. Training gives 26,310 vocabulary words.
- Roger Mitton’s Birkbeck corpus supplies observed errors. Single-word normalization, filtering and deduplication retain 34,790 of 36,133 pairs. A seed-42 split groups rows by normalized target. The training, validation, and test partitions contain 24,305, 5,266, and 5,219 pairs. A Birkbeck training subset fits M1 and is target-disjoint from the final test. Exclusive test use, if required, needs an independent channel-training set.
- Kaggle CPU runs fit counts on train, selected one of 15 settings on validation, and assessed the frozen configuration on the final tests. The contextual benchmark matched held-out pairs to unused held-out sentences and injected the observed spelling at a known position. It evaluates correction at that position. Automatic detection was outside the experiment.

[Source links and checksums](data/README.md) · [Kaggle notebooks and reconstruction](docs/REPRODUCIBILITY.md) · [Frozen protocol](docs/FINAL_EVALUATION_PROTOCOL.md)

## Verified held-out results

| Comparison | Model | Top-1 | Top-3 |
| --- | --- | ---: | ---: |
| Isolated, 5,219 pairs | M0 | 22.78% | 33.17% |
| Isolated, 5,219 pairs | M1 | 38.17% | 46.46% |
| Synthetic contextual, 1,617 examples | M1 | 52.26% | 66.91% |
| Synthetic contextual, 1,617 examples | M2 | 58.50% | 71.43% |

M1 added **15.39 percentage points** of isolated Top-1. Candidate coverage was **54.51%**. M2 added **6.25 points** of contextual Top-1, with **80.77%** coverage. Top-k uses all test rows. Coverage asks whether the target appeared anywhere in the shared pool. Differences between the cohorts also reflect which targets were matchable to contextual sentences.

[Isolated comparison plot](assets/figures/01_isolated_accuracy.png) · [Contextual comparison plot](assets/figures/02_contextual_accuracy.png) · [Coverage and genuine error cases](results/README.md)

The radius and lexicon limit which targets can be retrieved. The target was beyond two edits in 39.6053% of isolated pairs and 18.8621% of matched contextual examples. Other failures include unavailable vocabulary and over-weighted local context. For example, the original contextual model promoted firmly ahead of friday for firday. Larger lexicons, richer channels, and more context are follow-on research directions. The paired statistics are nominal because targets or observed forms can recur. The contextual join favors targets found in the corpus.

## Application pages and measurements

**Workspace** corrects the selected token. **Model Lab** compares scores. **Candidate Explorer** lists the verified pool. **Algorithm Visualizer** replays edits. **Analytics** plots measurements. **Error Analysis** explains archived cases. **Research** links methods and experiment evidence. [API examples](docs/APPLICATION.md) · [Actual Model Lab screenshot](assets/screenshots/02-model-lab.png)

The historical local app measured median isolated first/repeat HTTP requests at 12.78/3.15 ms and contextual requests at 18.27/4.12 ms. One model and index initialization took 2.99 s. These figures describe a small localhost run with the frozen models. They do not claim throughput or concurrent-load performance.

## Repository and checks

| Path | Purpose |
| --- | --- |
| [src/spellcontext](src/spellcontext) | Data preparation, ranking models, and experiment code |
| [app/backend](app/backend) and [app/frontend](app/frontend) | Loopback API and React research interface |
| [data](data) and [kaggle](kaggle) | Acquisition instructions, digests, and notebooks |
| [results](results) and [assets](assets) | Aggregate evidence, figures, and selected screenshots |
| [scripts](scripts) and [tests](tests) | Setup, reconstruction, and scientific checks |
| [docs](docs) and [report](report) | Methods, operating instructions, and public report companion |

Install the test dependencies with python -m pip install -r requirements-research.txt -r app/backend/requirements.txt. Run:

~~~bash
python -m pytest -q tests
python -m pytest -q app/backend/tests
python scripts/check_publication_docs.py
npm test --prefix app/frontend
npm run build --prefix app/frontend
~~~

CI runs the public synthetic API checks and no final benchmark. The historical API tests are marked as requiring local frozen research inputs. For browser tests, start both services, build the frontend, and run npm run test:e2e --prefix app/frontend with Chrome installed.

## Contribution, citation, and license

[Contributing](CONTRIBUTING.md) · [Citation metadata](CITATION.cff) · [Changes](CHANGELOG.md) · [Security](SECURITY.md)

Original project code uses the [MIT license](LICENSE). The data, corpus-derived models, and full predictions are acquired or reconstructed separately. [Notices](NOTICE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
