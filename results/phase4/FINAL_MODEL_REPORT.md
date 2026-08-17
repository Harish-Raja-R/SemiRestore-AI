# Final Model Report

## Project Objective

Select the strongest validated restoration model without introducing a new architecture.

## Candidate Comparison

### Limitations

- Phase 1: no trained checkpoint found; candidate cannot be verified or selected.
- Phase 2: no trained checkpoint found; candidate cannot be verified or selected.
- Phase 3: no trained checkpoint found; candidate cannot be verified or selected.
- Formal OOD validation unavailable because the dataset does not provide independent source/structure metadata.
- Formal defect metrics are unavailable unless valid defect annotations are provided.

| Candidate | Phase | Model | Checkpoint | Status |
| --- | --- | --- | --- | --- |
| candidate_a | Phase 1 | nafnet_sr | `checkpoints\phase1\PHASE_1_BEST.pt` | missing checkpoint |
| candidate_b | Phase 2 | degradation_conditioned_nafnet_sr | `checkpoints\phase2\PHASE_2_BEST.pt` | missing checkpoint |
| candidate_c | Phase 3 | adaptive_restoration_sr | `checkpoints\phase3\PHASE_3_BEST.pt` | missing checkpoint |

## Integrity Verification

- Phase 1 `nafnet_sr`: valid=False; errors=['Checkpoint file is missing.']
- Phase 2 `degradation_conditioned_nafnet_sr`: valid=False; errors=['Checkpoint file is missing.']
- Phase 3 `adaptive_restoration_sr`: valid=False; errors=['Checkpoint file is missing.']

## Reproducibility Verification

- Phase 1: deterministic=False; max_abs_diff=N/A; mean_abs_diff=N/A; error=Checkpoint file is missing.
- Phase 2: deterministic=False; max_abs_diff=N/A; mean_abs_diff=N/A; error=Checkpoint file is missing.
- Phase 3: deterministic=False; max_abs_diff=N/A; mean_abs_diff=N/A; error=Checkpoint file is missing.

## Final Model Decision Statement

FINAL MODEL: Not selected

SOURCE PHASE: N/A

FINAL RUNTIME: N/A

REASON: No candidate has sufficient verified checkpoint and validation evidence in this workspace. No metrics were fabricated.

FALLBACK MODEL: Phase 1 NAFNet-SR

## Reproducibility Information

```json
{
  "python": "3.13.1",
  "platform": "Windows-11-10.0.22631-SP0",
  "pytorch": "2.8.0+cpu",
  "cuda_available": false,
  "cuda_version": null
}
```

## Exact Commands

```bash
python phase4.py --device auto
python final_inference.py --input_dir ./data/Test_NoisyLR --output_dir ./outputs/final --weights ./artifacts/final_model/best.pt --config ./artifacts/final_model/config.yaml --stats ./artifacts/final_model/normalization.json
```
