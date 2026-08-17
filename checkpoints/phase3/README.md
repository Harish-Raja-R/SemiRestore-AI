# Phase 3 Checkpoint

Expected frozen checkpoint: `PHASE_3_BEST.pt`

Do not place random or untrained weights here. Freeze only a trained, evaluated checkpoint using:

```bash
python freeze_phase_checkpoint.py --phase 3 --checkpoint <trained_best.pt> --config <config.yaml> --normalization <normalization.json>
```
