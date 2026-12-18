# Verified research results

The checked-in [public research snapshot](public_evidence.json) and [CSV table](FINAL_RESULTS.csv) report the original Kaggle CPU experiments. They contain cohort measurements and a small set of worked examples. The synthetic demo models serve the local app and are independent of these measurements.

| Frozen final cohort | Model | Top-1 | Top-3 |
| --- | --- | ---: | ---: |
| Isolated (5,219) | M0 | 1,189 (22.78%) | 1,731 (33.17%) |
| Isolated (5,219) | M1 | 1,992 (38.17%) | 2,425 (46.46%) |
| Contextual (1,617) | M1 | 845 (52.26%) | 1,082 (66.91%) |
| Contextual (1,617) | M2 | 946 (58.50%) | 1,155 (71.43%) |

Isolated M1 gained 15.39 points over M0 with 878 fixes and 75 regressions. Coverage was 2,845/5,219 (54.51%). Gold distance exceeded two for 2,067/5,219 cases (39.6053%).

Contextual M2 gained 6.25 points over M1 with 185 fixes and 84 regressions. Coverage was 1,306/1,617 (80.77%). Gold distance exceeded two for 305/1,617 cases (18.8621%). The join favors matchable targets. Its Birkbeck errors were injected into distinct held-out sentences at known positions.

The exact paired McNemar p-values (isolated 1.572424955e-174 and contextual 6.867733630e-10) are nominal. Repeated targets and observed forms can correlate outcomes. Accuracy uses full cohort denominators. Coverage is the fraction with gold anywhere in the pool.

## Error analysis

- feirne → french. Both contextual rankers chose fire. The gold was four edits away. No candidate score was available.
- acceed → accede. Both isolated rankers chose accepted. The intended word was one edit away but absent from the fitted lexicon.
- firday → friday. M1 chose friday. Adding nearby bigram terms moved firmly from second to first, and friday remained second. Sparse local counts can outweigh the broader intended meaning.
- On two separate matched cases, M2 corrected are to air and and. M1 chose were in both. The live farm demonstration uses acress and is outside the final benchmark.

[Paired accuracy plots](../assets/figures/01_isolated_accuracy.png) · [Contextual comparison](../assets/figures/02_contextual_accuracy.png) · [Coverage](../assets/figures/03_candidate_coverage.png) · [Error categories](../assets/figures/09_failure_categories.png)
