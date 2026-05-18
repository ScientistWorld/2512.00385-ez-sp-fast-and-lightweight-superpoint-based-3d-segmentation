# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py` — structural checks pass before smoke job
- [x] `scoring/scores.json` — reproduced numbers from compact partition smoke run
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`

## Code
- [x] Evaluation code in `eval/evaluate.py`
- [x] Method codebase in `method/superpoint_transformer/` (cloned from GitHub)
- [x] Compact partition reproduction in `method/ezsp_lite/`
- [x] Baseline implementation in `baseline/` (matched-budget spatial grid partition)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, using HuggingFace mirror)
- [x] `scripts/baseline.sh` (drafted)
- [x] `scripts/method.sh`
- [x] `scripts/run.sh`

## Environment
- [x] `environment/container.def` — Ubuntu 22.04 with CUDA 12.4 toolkit installed at build time
- [x] `environment/setup.sh` — pip packages, separated from container.def

## Data
- [x] Dataset acquired (S3DIS) — 5.15 GB from HuggingFace, verified valid
- [x] Pretrained models downloaded if needed — N/A (training from scratch)

## Milestones
- [x] `method_runs` — compact sparse-convolution EZ-SP partition job completed end-to-end
- [x] `core_claim` — compact partition method beats matched-budget grid baseline on S3DIS Area 5 subset
- [x] `core_claim_plus` — compact claim preserved on 16 held-out S3DIS Area 5 rooms at 8192 sampled points per room
- [ ] `secondary_claims` — PENDING
- [ ] `majority` — PENDING
- [ ] `near_complete` — PENDING
- [ ] `full` — PENDING
