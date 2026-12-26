# RTTTL V2: controlled likelihood study

**Status: research candidate, not release-qualified. Original V1 remains the production model.**

## Study design and training

The corpus comprised 143 independently grouped real, rights-reviewed historical public-domain families: 101 training (8,985 original events), 19 validation (1,850 events), and 23 final test (1,939 events). Family-level splitting and leakage checks preceded training. Legacy V1 training membership is unknown, so independence from V1's original training data cannot be established.

A is the fixed, original V1 release (2,009,472 parameters). C is the new same-architecture retraining control (2,009,472 parameters); D is the compound-event candidate (1,970,943 parameters). C and D each independently completed the planned 60 epochs / 240 optimizer updates under native CUDA on the same RTX 2060 SUPER (SM75), using the same eligible training/validation split. Each consumed 539,100 training event instances (repeated across epochs, not unique events). Both selected their best checkpoint at step 232 on validation, before test access; final step 240 was not substituted for the selected checkpoint. Prior resource-only pilots and interrupted exploratory attempts were not included as completed training evidence.

A separate matched likelihood replay on validation used the same native FP32 CUDA scorer and denominator (1,850 original events, 19 true endings, 24 nonoverlapping windows).

| Arm | Matched raw joint bits per original event |
|---|---:|
| A — original V1 | 5.203939 |
| C — same-architecture retraining | 5.390829 |
| D — compound-event V2 | 5.066197 |

D was selected solely on this validation evidence. These validation numbers are not independent generalization scores. Native training objectives differ between representations; the matched common denominator, not native token perplexity or training loss, is the comparison above.

## One-shot held-out likelihood comparison

The prespecified comparison was fixed original A versus validation-selected D, with no test-based tuning or new selection. Both were evaluated sequentially in FP32 on the same native SM75 CUDA runtime. The common teacher-forced scorer used nonoverlapping windows of at most 127 original events, supplied tempo, and true end-of-sequence probability. Denominator: **23 independent V2 test families, 1,939 original events, 23 true endings, 28 actual windows**. No generated output was requested or evaluated.

| Metric (bits per original event; lower is better) | A | D | D − A | Paired 95% interval for D − A |
|---|---:|---:|---:|---:|
| **Raw joint NLL (primary)** | 4.835933 | 4.734590 | −0.101344 | [−0.381585, 0.196776] |
| Legal-grammar joint NLL (secondary) | 4.808144 | 4.734590 | −0.073554 | [−0.352413, 0.218174] |
| Illegal-mass penalty (descriptive) | 0.027789 | 0.000000 | — | — |

Intervals are paired percentile family-cluster bootstrap intervals: 10,000 resamples, seed 20261226, families resampled jointly with replacement, event-weighted within each resample. Events/windows are not treated as independent replicates. The observed raw loss is about 2.10% lower for D, and D has about 1.92% fewer parameters than A. These are point estimates. Both intervals include zero and practically meaningful differences in either direction; neither superiority nor noninferiority has been established. There was no prespecified noninferiority margin. D's zero observed illegal-mass penalty is consistent with its structured representation, not evidence of better generated music, reliability or safety.

V2 test families were held out from its own training and validation. V1's unknown historical membership means potential overlap with its training corpus cannot be ruled out; this is a paired comparison on the V2-held-out material, not a demonstrated independent V1 holdout or a population-wide guarantee.

The single scalar scoring pass took 0.386938315 s for A and 0.182794312 s for D. Measured run peak allocated/reserved GPU memory was 45,918,720 / 67,108,864 bytes. The owned scope was independently verified to have exited cleanly, with no additional global swap. These timings are one teacher-forced scoring observation, **not** repeated generation benchmarks, browser latency, training speed or a general speedup estimate.

## Decision and next experiment

Keep V1 production unchanged. D is a promising research candidate: lower matched validation and held-out raw loss, fewer parameters and no observed illegal probability mass under this exact score. The held-out uncertainty, limited cohort and rights/quality/runtime gaps are material.

1. Freeze this result and retire this test cohort from further confirmation. Do not reopen it for tuning, model choice, threshold adjustment, or repeated testing. Expand only with verified original public-domain scores from clearly identified editions at least 95 years old or genuinely original authorized material. Preserve provenance, transcriber/edition rights, exact family-level deduplication and split locks; never source protected music to fill a benchmark.
2. Before any new confirmation, lock a distinct new family-disjoint cohort, candidate selection policy and analysis plan. Define a practically meaningful primary raw-loss improvement and, if noninferiority is actually desired, a justified margin in advance; use independent development/validation families to estimate variance and determine a sample-size target and collection budget. Do not use the retired final test to choose these values. Seek unrelated source cohorts and document unavoidable uncertainty about original V1 membership.
3. Compare frozen A, same-architecture C and compound D across multiple preregistered training seeds (C/D), matched settings and only newly eligible development data. Select solely on development validation; confirm once on the new locked cohort. Report paired family-cluster intervals, seed variability separately, exact denominator, and all incomplete or failed runs. Treat any exploratory additional hyperparameter/architecture comparisons separately: no multiplicity-free claim of a winner.
4. Independently verify release gates, using original or demonstrably eligible material only. No actual generation or publication of recognizable protected music, and no reconstruction of missing works. Known-reference screening cannot establish novelty against all protected works; uncertain samples must be withheld. If safe, independently reviewed evidence cannot be obtained, retain the explicit unverified status.

### Release gates not established by this study

- A/B sampler-only comparison, complete fixed/guided/shipped Studio evaluation, objective invalid/degenerate/forced-ending rates, termination and exact duration/key/mode/tempo control, loop and continuation quality.
- Human musical/game-context usefulness or blinded preference; originality and rights clearance, including independent review and no unresolved suspicious similarity. Likelihood is not a substitute for these.
- Repeated native generation latency/throughput and memory, matching exported graph parity on actual trained weights, verified browser/WebGPU/WASM and mobile runtime, actual user-facing Studio performance.
- Editor correction and lock preservation, false-edit rate, and independent aligned acoustic/transcription measures if pursued.
- Complete preregistered release criteria and independent deployment review. No test result waives these requirements.

This report records only aggregate independently certified measurements. No musical sequence, generated output, per-family score, model binary or private operational identifier is included. No production change or release is implied.

## Development-only sample-size planning addendum

A subsequent independently verified native FP32 SM75 evaluation used **only** the existing locked development validation cohort: 19 families, 1,850 original events, 19 true endings, and 24 windows. Fixed original A and D best232 were scored sequentially with the unchanged common scorer, one family at a time. No retired test family was reopened and no candidate was tuned or selected using the retired test.

The event-weighted paired ratio-influence family SD was **0.8186633202 bits per original event**. The 5,000 paired-family bootstrap resamples (fixed seed 20261226) gave p10–p90 SD sensitivity **[0.5515246658, 0.9635177233]**, above the reviewed numerical-resolution floor of 0.0002 bits/event. Raw and legal aggregate reconciliation with the prior independent validation run succeeded: maximum absolute error for A was 0.000000104119 raw and 0.0000000699086 legal bits/event; D's maximum was 0.00000000390447 bits/event. These small reconciliation errors validate the reduction-order agreement at this scope, not the architecture's superiority.

The prospective family counts below use a two-sided alpha=.05 normal approximation, for hypothetical practically meaningful raw-loss improvements and nominal power. They assume a new similarly distributed independent family cohort. The p10–p90 column is variance sensitivity obtained by translating resampled development SDs, not a confidence interval for the required sample size, a verified power guarantee, or a chosen target.

| Hypothetical improvement (bits/event) | Nominal power | Plug-in independent families | p10–p90 sensitivity |
|---:|---:|---:|---:|
| 0.05 | 80% | 2,105 | 955–2,915 |
| 0.05 | 90% | 2,817 | 1,279–3,902 |
| 0.10 | 80% | 527 | 239–729 |
| 0.10 | 90% | 705 | 320–976 |
| 0.20 | 80% | 132 | 60–183 |
| 0.20 | 90% | 177 | 80–244 |

No improvement margin, power, or sample-size target was selected. The relatively large estimated family dispersion and uncertainty indicate that small improvements would need much larger independent family cohorts than are currently available. The 19 development families are few, the 23 retired test families are ineligible for another confirmation, source/genre composition can shift, and V1's historical training membership remains unknown. This conditional calculation concerns fixed A/D weights, not repeat-training seed variability and not independent V1 holdout evidence. Select a practically consequential improvement and collection budget before opening a new cohort; report seed variability separately and use a fresh, preregistered family-disjoint confirmation only once. If the required cohort cannot reasonably be secured, report the uncertainty instead of treating a smaller cohort as adequately powered.

Scorer time was 0.351375455 s for A and 0.153951091 s for D, with measured peak GPU allocated/reserved memory 48,077,824 / 67,108,864 bytes; independently verified clean exit and no additional swap. These are single native teacher-forced scoring observations, not generation, browser or user-facing performance measurements.

**Practical blocker: eligible corpus scale.** The latest bounded manual-intake screening yielded 0/20 Danish, 3/20 German, and 1/20 Delmet provisional candidates. These are screening leads, not certified admissions, independent families, or proposed expansion of the training or test set. The original 143-family verified corpus and all held-out split evidence remain unchanged by this screening. Priority is provenance-verified, independently grouped new material from clearly identified public-domain original editions at least 95 years old or authorized original material, with independent review and no protected-work retrieval or reconstruction. Do not inflate counts with repeated variants, uncertain transcriptions, or synthetic examples. The retired test result must not determine tuning, selection, margin, or target size.

Original V1 remains production. D remains a research candidate; generated-music quality and novelty, release controls, runtime/browser/export parity, editor/transcription and other independent release criteria remain unverified. The public source candidate contains disabled planning/scoring code and synthetic tests only, not private execution seals, actual per-family rows, model weights, or corpus contents.
