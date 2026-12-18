# Frozen final evaluation protocol

## Scope and frozen choices

SpellContext evaluates correction of a known misspelled English token using the approved Birkbeck and Norvig final partitions. M0 uses the unigram from the frozen Phase 5 artifact. M1 uses the same unigram and the entire fitted radius-two error channel. M2 adds both adjacent log bigram probabilities from the Phase 7 count table, with α = 0.01 and λ = 1.0 fixed by validation. The vocabulary is the frozen M1 unigram vocabulary. Retrieval uses unrestricted Damerau–Levenshtein distance 1 or 2, excludes the observed token, and intersects with the vocabulary. Rank by descending score, then ascending distance and lexical order. Apply the Phase 6 boundary and unknown-word policies. Fit and tune on neither final partition.

## Experiments and estimands

Experiment A compares M0 and M1 on all 5,219 final Birkbeck pairs. Report Top-1 and Top-3 with exact counts and a common denominator. Report coverage, beyond-radius and OOV rates and their overlap, eligible misses and empty lists, candidate-count and latency distributions, and accuracy conditional on coverage. The secondary subset uses observed forms absent from the union of normalized observed forms in Birkbeck training and validation. The package holds only exact SHA-256 strings for that union, without targets, frequencies, or development sentences. This subset shares cases with the primary cohort and has a different denominator.

Experiment B uses the unchanged Phase 6 builder with seed 42 and same-split Norvig and Birkbeck test inputs. Freeze the result before scoring. The benchmark joins by normalized target and replaces one known token in an unused held-out sentence. The join favors targets available in the text and limits inference to correction at a known location. Label it *Synthetic contextual benchmark constructed from held-out sentences and observed Birkbeck spelling errors*. Compare M1 and fixed M2 on identical examples and candidates. Report construction exclusions, coverage, conditional accuracy, fixes, regressions, both correct, both incorrect and net change. A missing target remains in the denominator.

## Statistics and interpretation

For each primary paired comparison report Top-1 and Top-3 percentage-point changes and relative error reduction, plus the Top-1 paired correctness table and a two-sided exact McNemar p-value. Given a total of d discordant Top-1 pairs, the null gives either direction probability 1/2. Compute twice the binomial lower-tail probability up to the smaller discordant count, capped at one. Use p = 1 at d = 0. Relative error reduction is undefined for a perfect baseline. These nominal tests assume independent paired examples. Report repeated targets, repeated observed forms and repeated source sentences when available. Reuse of lexical types can create dependence even when sentence IDs are unique. Treat the p-values as descriptive evidence under these limitations, with no claim of independent replication and no multiplicity adjustment. No confidence intervals are planned for this release.

## Traceability and reporting

Freeze artifact, corpus, protocol and code hashes in the evaluation manifest. The runtime verifies the split counts and artifact identities before scoring. A SQLite checkpoint binds to the run and frozen benchmark. Comparisons use saved paired outputs and log per-query cold retrieval/scoring and contextual reranking separately. Use the matching validation population only for each validation-versus-test chart, with split-specific denominators. Report genuine failures and ambiguity from scored cases, and label preselected `acress` probes separately. Keep all final metrics Pending until the complete Kaggle run is verified.
