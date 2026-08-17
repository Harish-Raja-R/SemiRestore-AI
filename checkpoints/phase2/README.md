# Phase 2 Checkpoint

Expected frozen checkpoint: `PHASE_2_BEST.pt`

Do not place random or untrained weights here. Freeze only a trained, evaluated checkpoint using:

```bash
python freeze_phase_checkpoint.py --phase 2 --checkpoint <trained_best.pt> --config <config.yaml> --normalization <normalization.json>
```
