# Phase 3 Report

## Status

Phase 3 architecture and ablation configs are implemented. Full KEEP/REJECT decisions require trained E0-E4 checkpoints and benchmark outputs. No performance claims are fabricated.

## Implemented

- E0-E4 YAML configs.
- Local branch.
- Window attention branch.
- Channel-statistics branch.
- Multi-scale branch.
- Feature fusion.
- Residual PixelShuffle reconstruction.
- Unit tests for component and model contracts.

## Required Ablation Decisions

| Component | Experiment | Decision | Evidence |
| --- | --- | --- | --- |
| Local restoration | E1 | Pending | Train and benchmark E1 |
| Window attention | E2 | Pending | Train and benchmark E2 |
| Channel statistics | E3 | Pending | Train and benchmark E3 |
| Multi-scale processing | E4 | Pending | Train and benchmark E4 |

## Current Fallback Hierarchy

1. Best validated Phase 3 model, once measured.
2. Best validated Phase 2 model, once measured.
3. Phase 1 NAFNet-SR.

