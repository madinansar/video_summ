# MoSu, TripleSumm protocol: local runs (2026-11-30 / 12-01)

- Data: 1000 local MoSu videos (819 official train / 100 val / 81 test) + 1960 official test videos fetched by HTTP range
  reads -> extended test set of 2105 official test videos. Official gt (mosu_gt.h5) = our gtscore exactly.
- `pilot_81test/`: first run on the 81 test videos (noisy). `ext_2105test/`: final run (ours.log, summary.log,
  triplesumm_released.log, triplesumm_subset_seed0.log, ts_prior_s0/s1, ts_base_s1).
- `triplesumm_runs/`: TripleSumm's own solver/main logs per run (subset_s0 = baseline seed 0; base_s1; prior_s0/s1 =
  TripleSumm + our prior as a 4th stream).
- `scripts/`: subset builder, test-set fetcher, prior h5 builder, TripleSumm prior model + patches (micro-batch 8,
  CPU/MPS device, prior option), job scripts, comparison workbook builder, no-saliency nested check.
- Features and checkpoints were deleted after the runs (disk); rebuild with scripts/ (needs ~4 GB).
- Summary: slides&reports/results_comparison.xlsx (MoSu sheet).
