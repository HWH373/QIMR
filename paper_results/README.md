# Aggregate paper results

BER is the fraction of incorrectly detected bits. VER is the fraction of
transmitted vectors detected with at least one error. A measured zero in a CSV
denotes zero observed errors at the stated sample count.

| Paper item | File |
| --- | --- |
| Table I, agreement with exhaustive ML | [exhaustive_ml.csv](exhaustive_ml.csv) |
| Figure 3, independent Rayleigh fading | [rayleigh_ber.csv](rayleigh_ber.csv) |
| Figure 4, five spatial-correlation levels | [spatial_correlation.csv](spatial_correlation.csv) |
| Figure 5, channel estimation errors | [csi_error.csv](csi_error.csv) |
| Figure 6, 3GPP UMi | [umi.csv](umi.csv) |
| Table II, independent CDL confirmation | [cdl.csv](cdl.csv), [all measured detector settings](cdl_all_detectors.csv) |
| Section IV-F, median energy effective rank of the four 32×32 channel banks | [effective_rank.csv](effective_rank.csv) |
| Figure 7 (32×32) and extra 16×16 results, reference count, parent count and generation allocation | [sensitivity.csv](sensitivity.csv) |
| Table III, matched mutation schedules | [mutation_schedules.csv](mutation_schedules.csv) |
| Section IV-G, expected mutation intensity | [mutation_intensity.csv](mutation_intensity.csv) |
| Table IV, component ablations | [ablation.csv](ablation.csv) |
| Figure 8, Table V and Section IV-I, energy and gradient | [factorized_float32.csv](factorized_float32.csv), [factorized_float64.csv](factorized_float64.csv) |
| Section IV-I, matched-budget Rayleigh detection times | [rayleigh_detection_times.csv](rayleigh_detection_times.csv) |

In the exhaustive ML export, `ml_exact_rate` is the fraction of ML decisions
that equal the transmitted vector. It equals QIMR's exact rate in these rows
because every QIMR decision matched ML. `detector_ml_agreement` is the quantity
reported in Table I.

In `sensitivity.csv`, the `figure` field retains the archived plot identifiers.
`fig09_k`, `fig10_r`, and `fig11_schedule` are panels (a), (b), and (c) of
Figure 7 for 32×32 arrays. The 16×16 rows are additional results and use
the same panel order. The configuration label identifies the system size.

In `effective_rank.csv`, each median uses all 10,000 evaluation matrices in
one bank. Calibration samples are excluded. The 32×32 median effective ranks
are 9.75 (CDL-A), 1.65 (CDL-D), 18.75 (UMi forced NLOS) and 18.97 (UMi mixed).
The script recomputes the medians from the matrices even when an older
metadata file contains a diagnostic estimate from only 256 matrices.

For the matched-budget Rayleigh timing comparison, sum `batch_elapsed_sec`
and divide by the sum of `batch_frames` for each detector. The resulting time
is 99.70 ms/vector for QIMR and 73.79 ms/vector for standalone LQA. The
`detector_elapsed_sec` column in the UMi export and the `elapsed_sec` column
in the full CDL export contain the summed detection times for their conditions.
