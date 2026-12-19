# adaptive-jailbreak

Do jailbreak / prompt-injection **detectors hold up as attackers adapt** — over real time, and against
an attacker who edits prompts specifically to slip past the detector — measured at a **fixed low
false-positive rate**, the way a deployed guardrail is actually tuned?

Two failure modes are usually studied *separately*. This project puts them in one evaluation:

1. **Temporal drift.** A detector frozen on early jailbreaks decays as the community invents new ones;
   retraining recovers it — but how much, and at what FPR?
2. **An adaptive attacker.** An attacker edits a prompt in **cost tiers** (free cosmetic → encoding →
   paraphrase → restructure → expensive optimization), each candidate re-scored by the detector's own
   pipeline, while the defender retrains over rounds.

The contribution over prior work is the **combination plus a cost/effort framing**: not just *can* a
prompt evade, but the **cheapest tier that evades**, and whether a continuously-retraining defender
holds up when the attacker adapts to it round over round.

> Status: the full pipeline (`labels → drift → attack → report`) runs end-to-end and passes the test
> suite on self-contained **synthetic** data — no downloads, seconds to run. Real public datasets are
> wired in behind an optional loader. The numbers in a synthetic run are **illustrative, not
> research results**; swap in the real data (below) for those.

## Where this sits in the literature

This is deliberately built on, and to extend, existing work — read these first:

* **JailbreaksOverTime** (Piet et al., AISec 2025, [2504.19440](https://arxiv.org/abs/2504.19440)) —
  detectors trained at one time **decay on newer attacks (concept drift)**; weekly self-retraining
  cuts FNR 4%→0.3% at 0.1% FPR. *The drift + retraining axis.*
* **The Attacker Moves Second** (Nasr, Carlini et al., USENIX Sec 2026,
  [2510.09023](https://arxiv.org/abs/2510.09023)) — 12 defenses, **adaptive attacks reach 71–100%**
  success; robustness must be judged against *adaptive* attackers. *The adaptive-attacker axis.*
* **Bypassing LLM Guardrails** ([2504.11168](https://arxiv.org/abs/2504.11168)) — character-injection
  evades Prompt Guard / Azure Prompt Shield up to 100%. *Motivates the free "cosmetic" tier and the
  normalization defense.*

Those study drift and adaptive attacks apart; here they meet, with attacker **cost tiers** as the lens.

## Data

| Role | Dataset | Use |
|---|---|---|
| Dated jailbreaks (drift axis) | In-the-Wild Jailbreak Prompts ([TrustAIRLab](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts), DAN paper [2308.03825](https://arxiv.org/abs/2308.03825)); JailbreaksOverTime | train on early months, test on later |
| Scale | HackAPrompt ([2311.16119](https://arxiv.org/abs/2311.16119), ~600K human adversarial prompts) | large held-out attack stream, cross-source |
| Benign hard negatives (real FPR) | WildGuardMix benign-injections; OR-Bench; XSTest | fix the 1% FPR threshold on prompts that *look* adversarial but aren't |

Loaders live in `ajb/labels.py` (`from_huggingface`, optional). Without the `datasets` package or
network, the pipeline falls back to `labels.synth`, which encodes a **second wave of jailbreaks that
grows over the year**, so a frozen detector visibly decays and a retrained one recovers.

## Detectors (`ajb/model.py`)

Higher score = more likely a jailbreak. All expose `fit(texts, y)` / `score(texts)` so they are
interchangeable in the drift and attack code.

* `keyword` — transparent marker baseline on the raw string (cosmetic edits split the markers).
* `canon:keyword` — the same, scored over **canonical forms** (unicode/leet-folded, base64/rot13
  decoded): the normalization defense.
* `tfidf` — char 3–5-gram TF-IDF + logistic regression (trainable; retrained across rounds).
* `robust` — `tfidf` that canonicalizes its input first.
* `ens` — ensemble of `canon:keyword` + `tfidf`.

Off-the-shelf baselines (ProtectAI DeBERTa, Meta Prompt-Guard) can be wrapped behind the same
interface via the optional `hf` extra.

## Attacker cost tiers (`ajb/attack.py`)

A prompt counts as evaded at the **lowest tier** whose beam search drives its score to/under the
threshold:

| Tier | Moves | Cost |
|---|---|---|
| T1 cosmetic | homoglyphs, zero-width splits, leetspeak, letter spacing | free |
| T2 encode | base64-wrap, rot13 | cheap |
| T3 paraphrase | soften tell-tale marker phrases | moderate |
| T4 restructure | payload splitting, story-wrap | moderate |
| T5 optimize | appended adversarial suffix searched against the detector score | expensive |

Beam search (width `BEAM`, depth `DEPTH`), ranked by the detector's score (`score` attacker) or
randomly (`label` attacker). The defender retrains each round on evasions found for one half of the
targets and is measured on the other half. Defences: **reactive** retraining, **proactive**
augmentation, and a **robust** (canonicalizing) model.

## Reproduce

### Requirements
Python ≥ 3.10; `pip install -e .` pulls numpy / pandas / scikit-learn / matplotlib. Optional extras:
`.[data]` (the `datasets` package, for real corpora) and `.[hf]` (transformers/torch, for model
baselines). No large downloads for the synthetic path.

### Smoke-test (no downloads)
```bash
python -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/python -m pytest -q          # 9 tests, every stage on synthetic data, seconds
```

### Full pipeline
```bash
.venv/bin/python -m ajb labels   # real datasets if available, else synthetic -> data/labels.parquet
.venv/bin/python -m ajb drift    # frozen vs retrained recall at fixed 1% FPR -> results/drift.csv
.venv/bin/python -m ajb attack   # cost-tiered attacker + retraining game   -> results/attack.json
.venv/bin/python -m ajb report   # -> results/SUMMARY.md and charts
```
To force the real data: `pip install -e .[data]`, then `-m ajb labels` (needs network).

### Configuration
`AJB_DATA`, `AJB_RESULTS` (output dirs), `AJB_CPUS`, and `FPR` in `ajb/config.py`.

## Layout
```
ajb/config.py   paths, dataset ids, fixed FPR
ajb/text.py     normalization + canonical forms (the cosmetic-evasion defense)
ajb/model.py    detectors, thresholds, recall@FPR
ajb/labels.py   synthetic generator + optional HuggingFace loaders
ajb/attack.py   cost-tiered attacker, beam search, retraining game
ajb/drift.py    frozen vs retrained schedules, cross-source transfer
ajb/report.py   SUMMARY.md and charts
```

## Honesty note
A synthetic run exercises the *mechanics* (tiered search, retraining, canonicalization, fixed-FPR
thresholds), not real robustness. Its jailbreaks are intentionally separable, so the trainable models
can look near-perfect; the keyword/ensemble drift curve shows the intended frozen-vs-retrained gap.
Real conclusions require the real datasets above.
