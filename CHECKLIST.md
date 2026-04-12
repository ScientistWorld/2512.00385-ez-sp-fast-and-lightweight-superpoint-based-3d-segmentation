# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [ ] Workspace validated via `python validate.py` — NOT RUN (container build pending)
- [ ] `scoring/scores.json` — reproduced numbers (NOT GENERATED — no training occurred)
- [ ] `scoring/TARGETS.md`
- [ ] `scoring/CONSTRAINTS.md`
- [ ] `scoring/DIRECTION.md`

## Code
- [x] Evaluation code in `eval/evaluate.py`
- [x] Method codebase in `method/superpoint_transformer/` (cloned from GitHub)
- [ ] Baseline implementation in `baseline/` (planned — KPConv or SPG)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, using HuggingFace mirror)
- [x] `scripts/baseline.sh` (drafted)
- [x] `scripts/method.sh`
- [x] `scripts/run.sh`

## Environment
- [x] `environment/container.def` — using ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04
- [x] `environment/setup.sh` — pip packages, separated from container.def

## Data
- [x] Dataset acquired (S3DIS) — 5.15 GB from HuggingFace, verified valid
- [ ] Pretrained models downloaded if needed — N/A (training from scratch)

## Milestones
- [ ] `method_runs` — PENDING (container build submitted)
- [ ] `core_claim` — PENDING
- [ ] `core_claim_plus` — PENDING
- [ ] `secondary_claims` — PENDING
- [ ] `majority` — PENDING
- [ ] `near_complete` — PENDING
- [ ] `full` — PENDING
