# Phase 1 Checkpoint

Expected frozen checkpoint: `PHASE_1_BEST.pt`

Do not place random or untrained weights here. Freeze only a trained, evaluated checkpoint using:

```bash
python freeze_phase_checkpoint.py --phase 1 --checkpoint <trained_best.pt> --config <config.yaml> --normalization <normalization.json>
```
