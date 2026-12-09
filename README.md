# RLVR Reweights, Distillation Expands

**Controlled Evidence for the In-Distribution Boundary of LLM Reasoning**

> 中文版：[README.zh-CN.md](README.zh-CN.md)

## Research problem

In the same base model, same problems, and same token budget, do RLVR and
distillation improve the same kind of capability? If not, where is the difference?

- **Capability** is measured by Pass@K bin movement, especially whether the
  `[0]` bin can be opened — not by Pass@1 alone.
- For a correct reasoning path $y$ for problem $x$, its novelty under the base
  model $M_0$ is measured by $\text{PPL}_{M_0}(y|x)$:
  low perplexity = already in-distribution, high perplexity = out-of-distribution.

### Core hypothesis (H)

RLVR produces new correct paths with **low** $\text{PPL}_{M_0}$ — in-distribution
reweighting, so it cannot move the `[0]` bin.
Distillation produces new correct paths with **high** $\text{PPL}_{M_0}$ —
out-of-distribution injection, so it can move the `[0]` bin.

### Research questions

- **RQ1 — Does the ordering hold?** Are the perplexity distributions of
  RLVR-correct paths and distillation-correct paths under the base model
  actually separated?
- **RQ2 — Does the intervention predict?** Does distilling only high-perplexity
  paths help more than distilling only low-perplexity paths? Does RLVR on
  high-perplexity problems barely move the `[0]` bin?
- **RQ3 — What is "new" in distillation?** Ablate teacher traces
  (self-correction, long reasoning, final answer): removing which component
  removes the `[0]`-bin gain?

### Kill criterion (written before running)

If RQ1 shows overlapping perplexity distributions, or RLVR also produces
high-perplexity correct paths, H is wrong. The paper then becomes a
falsification + search for an alternative explanation — do not force it.

## Scope and constraints

- Base models: Qwen2.5-1.5B / 3B (start with 1.5B, add 3B to check it is not a
  single-scale artefact).
- Data: public only — MATH train (7,500), GSM8K. No rehab data.
- Compute: at most 2 GPUs. One-week smoke test first.
- Comparison: same base, same problems, same token budget, three arms —
  SFT, SFT+RLVR, SFT+distillation.
- This is a mechanism study, not a SOTA chase. Do not compare an 800k-example
  distillation run against a 30k-example RLVR run.

## Background

- Kim et al., *Reinforcement Learning vs. Distillation: Understanding Accuracy
  and Capability in LLM Reasoning*, NeurIPS 2025, arXiv:2505.14216.
  Binning evidence (Sec. 4.2): training `[65-128]` bin +36.6pp, `[0]` bin
  +0.5pp, `[1-4]` bin +0.6pp; 16.7% of `[1-4]` fall to `[0]` under RLVR.
  Limitations (Sec. 8): the distillation comparison is uncontrolled
  (different base / scale / teacher), so "new knowledge" is a conjecture,
  not a proof. This repo tests that conjecture under controlled conditions.

## Repo layout (planned)

- `README.md` — problem definition and kill criterion (this file)
- `README.zh-CN.md` — Chinese version of the problem definition
- `experiments/` — smoke-test plans and run logs, one folder per experiment
- `results/` — Pass@K binning tables and perplexity distributions
- `notes/` — reading notes for Kim et al. and follow-up work

## Status

- [ ] RQ1 perplexity diagnostic (2–3 days)
- [ ] RQ2 controlled three-arm comparison (1 week)
- [ ] RQ3 teacher-trace ablation
- [ ] Second model / second dataset for generality

*Last updated: 2026-12-09. Direction is a candidate to smoke-test, not a
final thesis decision.*
