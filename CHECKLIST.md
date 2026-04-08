# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [ ] Workspace validated via `python validate.py` — NOT RUN (container build failed)
- [ ] `scoring/scores.json` — reproduced numbers (NOT GENERATED — no training occurred)
- [ ] `scoring/TARGETS.md` — primary, constraint, and ablation targets (do not edit until wrap up)
- [ ] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed (do not edit until wrap up)
- [ ] `scoring/DIRECTION.md` — research direction scope for scientist (do not edit until wrap up)

## Code
- [x] Evaluation code in `eval/evaluate.py`
- [x] Method codebase in `method/superpoint_transformer/` (cloned from GitHub)
- [ ] Baseline implementation in `baseline/` (NOT IMPLEMENTED — no compute budget spent)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/baseline.sh` (drafted)
- [x] `scripts/method.sh`
- [x] `scripts/run.sh`

## Environment
- [ ] `environment/container.def` + `environment/setup.sh` — **FAILED** (Docker Hub rate limit)

## Data
- [ ] Dataset acquired (S3DIS) — NOT ACQUIRED (container build failed)
- [ ] Pretrained models downloaded if needed — NOT DOWNLOADED

## Milestones
- [ ] `method_runs` — NOT REACHED (container build failed)
- [ ] `core_claim` — NOT REACHED
- [ ] `core_claim_plus` — NOT REACHED
- [ ] `secondary_claims` — NOT REACHED
- [ ] `majority` — NOT REACHED
- [ ] `near_complete` — NOT REACHED
- [ ] `full` — NOT REACHED

## Stopped: `not_possible`

Container build failed 10 consecutive times due to Docker Hub rate limiting.
See MILESTONES.md Stop Justification for details.
