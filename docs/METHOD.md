# Method

The task supplies an observed English word, optionally with its location in a sentence. SpellContext ranks vocabulary candidates at unrestricted Damerau–Levenshtein distance one or two. It excludes the original token. Insertion, deletion, substitution, and adjacent transposition each cost one. A deletion-signature index retrieves a superset, and exact banded verification rejects false hits. A legal path of at most two edits leaves a common subsequence after at most two deletions from either input. The same verified pool serves all models.

- M0 ranks by log(C(w)/N) for candidate w, with count C(w) and N training tokens.
- M1 adds log P(x|w), where x is the observed spelling. Bayes' denominator P(x) is constant across candidates. A smoothed mixture assigns one- and two-edit budgets. Each edit selects a legal type, position, and emission. Inference sums allowed paths and conditions a second edit on a changed final form. Hard alignment supplies one shortest script per training pair.
- M2 adds λ × [log Pα(w|left) + log Pα(right|w)]. The conditional Pα(v|u) equals (C(u,v)+α)/(Cout(u)+α|Vout|). The output vocabulary includes a stop marker and one unknown outcome. The start marker is a history. Missing sides omit a term. The selected research setting is α = 0.01 and λ = 1.0.

Ties use smaller edit distance, then lexical order. The displayed log scores establish ranks. Calibration of correctness probabilities was outside the study.

## References

- Damerau (1964), [A technique for computer detection and correction of spelling errors](https://doi.org/10.1145/363958.363994).
- Lowrance and Wagner (1975), [An extension of the string-to-string correction problem](https://doi.org/10.1145/321879.321880).
- Kernighan, Church and Gale (1990), [A spelling correction program based on a noisy channel model](https://aclanthology.org/C90-2036/).
- Norvig, [How to Write a Spelling Corrector](https://www.norvig.com/spell-correct.html).
- Jurafsky and Martin, [N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/3.pdf).

