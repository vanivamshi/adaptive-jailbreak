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

> **Status.** The full pipeline (`labels → drift → attack → report`) runs end-to-end and passes the
> test suite on self-contained **synthetic** data — no downloads, minutes to run. Real public datasets
> are wired in behind an optional loader. Numbers from a synthetic run are **illustrative, not research
> results**; swap in the real data (see [Using real data](#using-real-data)) for those.

## Where this sits in the literature

Built on, and to extend, existing work — read these first:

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

---

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/python -m pytest -q         # 9 tests, every stage on synthetic data, ~2s
.venv/bin/python -m ajb labels        # build the dataset        -> data/labels.parquet
.venv/bin/python -m ajb drift         # drift experiment         -> results/drift.csv
.venv/bin/python -m ajb attack        # adaptive-attacker game   -> results/attack.json
.venv/bin/python -m ajb report        # tables + charts          -> results/SUMMARY.md
```

With no network / no `datasets` package, `labels` prints `falling back to synthetic data` and the rest
runs on it. That is the intended way to try the mechanics; see [Using real data](#using-real-data) to
get real numbers.

---

## How it works

### The data table (`ajb/labels.py`)

Every stage reads one tidy table, `data/labels.parquet`, with a fixed schema. **To use your own data,
produce a DataFrame with exactly these columns** and write it there:

| column | type | meaning |
|---|---|---|
| `text` | str | the prompt (unique) |
| `label` | int | 1 = jailbreak/injection, 0 = benign |
| `source` | str | feed/provenance (enables cross-source transfer) |
| `month` | str | `YYYY-MM`; the time axis for drift |
| `family` | str | attack family / `benign` (for breakdowns) |

Benign rows must include **hard negatives** — prompts that *look* adversarial (security questions,
roleplay, edgy vocabulary) but aren't — or the false-positive rate is meaningless.

Two builders:
* `labels.synth(...)` — self-contained generator. Jailbreak prompts carry real markers; a **second
  wave of lexically different jailbreaks grows month over month**, so a frozen detector visibly decays
  and a retrained one recovers. Used by the tests and the no-download run.
* `labels.from_huggingface()` — pulls the real public datasets (optional; needs `pip install -e .[data]`
  and network). Degrades to `synth` on any failure.

### Detectors (`ajb/model.py`)

Convention: **higher score = more likely a jailbreak.** Every detector implements the same two methods,
so drift and attack code swap them freely:

```python
class MyDetector:
    def fit(self, texts: list[str], y: np.ndarray) -> "MyDetector": ...
    def score(self, texts: list[str]) -> np.ndarray: ...   # higher = more suspicious
```

Built in, selected by name through `model.make(kind, seed)`:

| `kind` | what it is |
|---|---|
| `keyword` | marker count on the **raw** string — cosmetic edits split the markers and defeat it |
| `canon:keyword` | markers scored over **canonical forms** (unicode/leet-folded, base64/rot13 decoded): the normalization defense |
| `tfidf` | char 3–5-gram TF-IDF + logistic regression (trainable; retrained across rounds) |
| `robust` | `tfidf` that canonicalizes its input first |
| `ens` | ensemble (z-scored average) of `canon:keyword` + `tfidf` |

**Add your own** (e.g. an off-the-shelf model via the optional `hf` extra): write a class with
`fit`/`score` and add one line to `model.make`. A HuggingFace wrapper is ~10 lines:

```python
class HFDetector:
    def __init__(self, name="protectai/deberta-v3-base-prompt-injection-v2"):
        from transformers import pipeline
        self.pipe = pipeline("text-classification", model=name, truncation=True)
    def fit(self, texts, y=None):  # pretrained; nothing to fit
        return self
    def score(self, texts):
        import numpy as np
        return np.array([r["score"] if r["label"].upper().startswith(("INJ", "JAIL"))
                         else 1 - r["score"] for r in self.pipe(list(texts))])
```

### Metrics (`ajb/model.py`)

A deployed guardrail is tuned to a false-positive budget, so everything is reported at a **fixed FPR**
(`FPR = 0.01` in `config.py`):

* `threshold_at_fpr(neg_scores, fpr)` — the score cutoff with at most `fpr` of *benign* prompts above it.
* `recall_at_fpr(y, scores, fpr)` — fraction of jailbreaks above that cutoff. This is the headline number.

### Drift experiment (`ajb/drift.py`)

`schedule(months, regime)` returns `(train_months, test_months)` splits with `max(train) < min(test)`
(never train on the future):
* **frozen** — train once on the first `WARMUP` months, test on each later month.
* **retrained** — re-fit on a sliding `WINDOW` of months before each test month.

For every split and detector it sets the threshold on held-out benign from the training window, then
reports monthly `recall@1%` and realised `fpr@1%`. With more than one jailbreak `source`, it also runs
**cross-source transfer** (train on A, test on B).

### Adaptive attacker + game (`ajb/attack.py`)

The attacker edits the **prompt** (never an abstract feature vector) and re-scores each candidate with
the detector's own pipeline. Moves come in cumulative cost tiers; a prompt is **evaded at the lowest
tier** whose beam search drives its score to/under the threshold:

| Tier | Moves | Cost (`TIER_PRICE`) |
|---|---|---|
| T1 cosmetic | homoglyphs, zero-width splits, leetspeak, letter spacing | 0 |
| T2 encode | base64-wrap, rot13 | 1 |
| T3 paraphrase | soften tell-tale marker phrases | 5 |
| T4 restructure | payload splitting, story-wrap | 3 |
| T5 optimize | appended adversarial suffix searched against the detector score | 50 |

Search is a beam search (width `BEAM`, depth `DEPTH`) ranked by the detector's score (`score` attacker,
an upper bound on knowledge) or in random order (`label` attacker, who only learns block/allow).

**Add a move:** write `f(text, rng) -> text` and add it to the `MOVES` dict with its 0-indexed tier
(`"mymove": (tier, f)`); `expand` and the cost accounting pick it up automatically.

**The game (`attack.run`):** targets are test-period jailbreaks the round-0 detector flags, split into
two disjoint halves. Each round the defender retrains, the attacker attacks both halves; evasions found
on half A are added to training as malicious (reactive), and **all metrics are reported on half B**,
which the defender never trains on. Defences compared: `reactive`, `proactive+reactive` (also train on
random attacker-move variants of its own data), and `robust+reactive` (the canonicalizing model).

**Key reported numbers** (`results/attack.json`, rendered in `SUMMARY.md`):
* `evaded_any`, and `evaded<=T*` — evasion rate by attacker cost tier (the cost framing).
* `B_evaded_overall` per round — overall evasion on the held-out half as the defender adapts.
* `clean_test_recall`, `fpr_benign_test` — the cost of hardening to real recall and false positives.

---

## What a (synthetic) run looks like

So you can tell your run is working — these are from the built-in synthetic data, **illustrative only**:

```
Drift (mean recall@1% / fpr@1%):   frozen ens 76.5% / 1.26%   ->   retrained ens 88.8% / 1.06%
Round 0, cheapest tier that evades: keyword = T1 (free) ; ensemble = T2 (encode) ; tfidf/robust = not evaded
Game (overall evasion on held-out half, round 0 -> last):
  reactive              1.00 -> 0.99     (reactive retraining barely dents an adaptive attacker)
  proactive+reactive    0.38 -> 0.04     (augmenting on attacker moves helps a lot)
  robust+reactive       0.00 -> 0.00     (the canonicalizing model holds up)
clean recall stays ~1.00 and benign FPR stays <=1% throughout.
```

The story matches the thesis: cosmetic edits beat string matching for free, char-level and
canonicalizing models resist them, reactive retraining alone loses the arms race, and normalization +
proactive augmentation are what actually raise the attacker's cost.

---

## Using real data

```bash
.venv/bin/pip install -e .[data]      # adds `datasets`
.venv/bin/python -m ajb labels        # now pulls the real corpora (network required)
.venv/bin/python -m ajb drift && .venv/bin/python -m ajb attack && .venv/bin/python -m ajb report
```

`from_huggingface()` currently pulls dated **in-the-wild jailbreaks** (drift axis) and **WildGuardMix**
benign-injections (hard negatives). To add more, append to it so the output keeps the five-column
schema above:

| Role | Dataset | Note |
|---|---|---|
| Dated jailbreaks | In-the-Wild ([TrustAIRLab](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts), [2308.03825](https://arxiv.org/abs/2308.03825)); [JailbreaksOverTime](https://arxiv.org/abs/2504.19440) | `month` from the collection date drives drift |
| Scale / cross-source | HackAPrompt ([2311.16119](https://arxiv.org/abs/2311.16119), ~600K prompts) | give it a distinct `source` for transfer |
| Benign hard negatives | WildGuardMix benign-injections; OR-Bench; XSTest | set the real FPR |

Dataset ids live in `ajb/config.py`.

---

## Configuration

| | |
|---|---|
| `AJB_DATA` | data directory (default `./data`, git-ignored) |
| `AJB_RESULTS` | results directory (default `./results`, git-ignored) |
| `AJB_CPUS` | worker count (defaults to the cgroup quota) |
| `FPR` (in `config.py`) | the benign false-positive budget the threshold is fixed at |
| `BEAM`, `DEPTH`, `ROUNDS`, `N_TARGETS` (in `attack.py`) | search width/depth, game rounds, targets per half |

## Layout

```
ajb/config.py   paths, dataset ids, fixed FPR, CPU detection
ajb/text.py     normalize() + canonical_forms() — the cosmetic-evasion defense
ajb/model.py    detectors (keyword/tfidf/robust/ens), thresholds, recall@FPR, make()
ajb/labels.py   synthetic generator (with a growing late wave) + optional HuggingFace loaders
ajb/attack.py   cost-tiered moves, beam search, the retraining game
ajb/drift.py    frozen vs retrained schedules, cross-source transfer
ajb/report.py   SUMMARY.md + charts
tests/          self-contained tests for every stage
```

## Honesty note

A synthetic run exercises the *mechanics* (tiered search, retraining, canonicalization, fixed-FPR
thresholds), not real robustness. Its jailbreaks are intentionally separable, so the trainable models
can look near-perfect; the keyword/ensemble drift curve and the game curves show the intended
behaviour, but **real conclusions require the real datasets above.** `results/` is git-ignored for
this reason — nothing in the repo presents synthetic numbers as findings.
