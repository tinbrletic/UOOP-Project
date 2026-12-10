# SPPS skill — Q&A handoff, 2026-12-09

Written so another agent can pick up the research without re-deriving anything.

Four questions were asked and answered. Every number below was **recomputed live from the
repository on 2026-12-09**, not quoted from an earlier summary. Where a figure disagrees with
something written elsewhere in the repo, the figure here is the one that was re-run.

- **Skill:** `.claude/skills/spps-synthesizability-review`
- **Branch:** `claude/charming-hypatia-31tcie`
- **Commits today:** `b738b63` (English skill slides), `fa5e073` (full deck translation +
  three dataset-description fixes + `docs/skill-briefing-EN.md`), `3a0cf37` (plain-language
  rule names). All pushed.
- **Suites:** `test_scan.py` all pass · `test_mutations.py` **16/16 guards covered** ·
  `--selftest` passes · `verify_docs.py` 17 command blocks, 0 drifted.

---

## 0. Reproduction — read this before trusting any number

```bash
cd .claude/skills/spps-synthesizability-review

# derive weights from the labelled set (prints every AUC and every withheld rule)
python3 scripts/scan_peptides.py ../../../data/raw/peptide_baza.csv \
        --label-column target_col --derive-weights /tmp/w.json

# score the demo sequences with those weights
python3 scripts/scan_peptides.py demo/example.fasta --weights /tmp/w.json

# the three suites
python3 scripts/test_scan.py
python3 scripts/test_mutations.py
python3 scripts/scan_peptides.py --selftest
python3 scripts/verify_docs.py
```

**Gotcha that has already caused one wrong answer in this project:**
`data/raw/peptide_baza.csv` and `data/processed/peptide_baza_formatted.csv` are
**semicolon-delimited**. `csv.DictReader(f)` with the default comma gives a single column
whose name is the whole header line, and an `all()` over the resulting empty dict returns
`True` — so a verification script can report a vacuous pass. Always pass `delimiter=';'`.

**Dataset facts, verified:** 1771 rows · 232 failures · base failure rate **0.1310** ·
label column `target_col`, failure value `'0'` · sequence column `peptide_seq` ·
1036 rows at length 15 (the cohort holding ~87% of failures).

---

## Q1 — "Where did the other two inputs come from: consequence class and severity ceiling?"

The prior is `consequence rank × severity ceiling`, rescaled 1–100. **The two inputs have
different provenance, and that distinction is the whole answer.**

### Severity ceiling — read off the code, then machine-verified

Not a judgement. It is "the worst severity this rule's own code is capable of emitting."

The rules do not invent severities either; they read them from graded tables lifted from
sources. Clearest case, `scan_peptides.py` (the `ASPARTIMIDE` table):

```python
# Asp-Xaa aspartimide sensitivity (Gyros Protein Technologies, SPPS Tips For Success)
ASPARTIMIDE = OrderedDict([
    ('G', ('CRITICAL', '+++++')),
    ('N', ('HIGH',     '+++')),
    ('D', ('MEDIUM',   '++')),
    ...
```

The vendor handbook grades Asp-Gly `+++++`; that becomes CRITICAL. So `side.aspartimide` has
ceiling CRITICAL **because Asp-Gly exists in the source's own table** — nobody picked it.

Then it is checked by execution. `test_scan.py` generates **8,000 random sequences**
(seed 0, lengths 2–40) plus the SELFTEST sequences, records the worst severity each rule
actually emitted, and fails on any disagreement with `RULE_SEVERITY_CEILING`:

```
ok   declared severity ceiling matches what each rule emits
```

### Consequence class — a one-step inference from the cited mechanism

This one **is** a judgement. For each rule: *does this remove the chain, cap it, impede
assembly, make a by-product, or degrade it afterwards?*

Three answers carry their own page citation in the code:

| Class | Rule(s) | Citation in the code |
|---|---|---|
| `LOSS` | `side.diketopiperazine` | "cyclisation cleaves the peptide from the resin entirely" — HW-E22a p728–729 |
| `CAP` | `side.pyroglutamate`, `side.cterm_cys` | "chain can grow no further" — HW-E22a p729 |
| `ASSEMBLY` | `side.arg_lactam` | "substoichiometric coupling and des-Arg deletions" — GPT p66 |

The rest inherit their rule's own cited mechanism from `RULE_SOURCE` (12 page-level /
7 source-type-only / 2 no-claim) and the class follows from it.

**Be straight about this.** The mechanisms are cited; the *mapping of mechanism to class* is
reasoned, and explicitly page-cited for only 3 of 21 rules. The chain is
`cited mechanism → (inference) → consequence class → × severity ceiling → prior`, and the
inference step is the one an examiner can push on. It is defensible — the classes are coarse
and the inferences short — but it is **not** "every number came from a page."

### The tension worth volunteering before being asked

The severity scale feeding the ceiling was itself **measured and found unreliable**: on this
data the tiers are not even monotone (MEDIUM at 0.78× base rate, *below* LOW at 0.90×), and
tiers alone rank at AUC 0.5975.

So one input to the prior comes from a scale shown to be a poor ranker on its own. Not fatal
— multiplied by consequence it reaches 0.6896 — but the honest framing is: **consequence
class does most of the work; the ceiling breaks ties within a class.** Visible in the table:
all five ASSEMBLY×HIGH rules land on 60, and the ceiling is what separates `agg.h_stretch`
(CRITICAL → 80) from them.

Seventeen `test_scan.py` checks guard these two inputs, including one that verifies the prior
**does not collapse to the consequence class alone** — i.e. that the ceiling contributes.

---

## Q2 — "How were the demo scores 0.92 / 0.15 / 3.57 computed, and how do I read them?"

### These are not the 1–100 priors

| | Impact prior (1–100) | Weighted score (0.92 etc.) |
|---|---|---|
| Derived from | consequence class × severity ceiling | **the labelled dataset** |
| Answers | how bad **if** it fires | how often it **co-occurred with failure** |
| Needs labels | no | yes — derivation refuses without them |
| Units | arbitrary 1–100 | none; rank only |

`score = sum of the derived weights of the rules that fired`. Nothing else.

### How a weight is computed

```
weight = lift − 1,   lift = P(fail | rule fired) / P(fail | rule did not fire)
```

Verified arithmetic on all 1771 rows (base rate 0.1310):

| rule | fires | fail if fired | fail if not | lift | weight | power = fires × base |
|---|---|---|---|---|---|---|
| `agg.hydrophobic_window` | 608 | 0.2385 | 0.0748 | 3.1880 | **2.1880** | 79.65 |
| `agg.no_disruptor_window` | 646 | 0.2074 | 0.0871 | 2.3812 | **1.3812** | 84.63 |
| `agg.anchor_zone` | 682 | 0.1584 | 0.1139 | 1.3907 | **0.3907** | 89.34 |
| `side.diketopiperazine` | 268 | 0.1791 | 0.1224 | 1.4630 | **0.4630** | 35.11 |
| `side.oxidation` | 956 | 0.1391 | 0.1215 | 1.1453 | **0.1453** | 125.24 |
| `stability.deamidation_cterm` | 341 | 0.1378 | 0.1294 | 1.0654 | **0.0654** | 44.67 |
| `agg.homopolymer_run` | **3** | 0.3333 | 0.1307 | 2.5512 | *withheld* | **0.39** |
| `side.cterm_cys` | **16** | 0.3125 | 0.1293 | 2.4160 | *withheld* | **2.10** |

Two refusals, both reported rather than hidden:
1. **Power** — expected failures among firing rows below 5. Lift is noise. Rule is
   **untested, not refuted.**
2. **Sign** — lift below 1.0 clamped to zero, never negative.

Full withheld list on this dataset:
- *Untested:* `agg.homopolymer_run` (3 rows, lift 2.55), `side.cterm_cys` (16 rows, lift 2.42)
- *Inverted:* `agg.length` (58 rows, lift 0.52), `side.arg_lactam` (923, 0.58),
  `side.racemization` (634, 0.91), `stability.deamidation` (145, 0.40)

The 13 weights that survive:

```json
{"agg.anchor_zone": 0.3907, "agg.beta_branched_run": 0.9319, "agg.h_stretch": 1.1642,
 "agg.hydrophobic_window": 2.1880, "agg.no_disruptor_window": 1.3812,
 "agg.pseudoproline_site": 0.5764, "agg.sheet_propensity_window": 1.3286,
 "side.aspartimide": 0.3720, "side.diketopiperazine": 0.4630, "side.disulfide": 0.3393,
 "side.oxidation": 0.1453, "side.pyroglutamate": 0.1619,
 "stability.deamidation_cterm": 0.0654}
```

### The three scores, exact

**`AAAAAAAAAA` = 3.5692** — decaalanine, ranked 6th of 11

| rule | severity | prior | weight |
|---|---|---|---|
| `agg.hydrophobic_window` | MEDIUM | 60 | 2.1880 |
| `agg.no_disruptor_window` | MEDIUM | 60 | 1.3812 |
| `agg.homopolymer_run` | **CRITICAL** | 80 | **withheld** — 3 rows, 0.39 expected failures |

The whole 3.57 is two generic MEDIUM window rules. The rule whose source citation *is this
sequence* — `HW-E22a p726 — decaalanine, the founding example`, rated CRITICAL — contributed
**zero**.

**`VQAAIDYING` = 0.9191** — ACP(65–74), the standard difficult-coupling benchmark, 8th of 11

| rule | severity | prior | weight |
|---|---|---|---|
| `side.diketopiperazine` | MEDIUM | **100** | 0.4630 |
| `agg.anchor_zone` | HIGH | 60 | 0.3907 |
| `stability.deamidation_cterm` | MEDIUM | 14 | 0.0654 |
| `stability.deamidation` | LOW | 8 | withheld — inverted, lift 0.40 |

Its highest-consequence rule (`LOSS`, prior 100) measures at 0.46 — **below a generic
hydrophobic window.** That is **survivorship**, not chemistry: an MS1 crude-purity label
cannot count peptides that DKP cleaved off the resin. They are absent from the spectrum, not
present-but-impure. This is the standing argument for never letting a derived weight be the
only ranker.

**`YGRKKRRQRRRC` = 0.1453** — TAT(47–57)+Cys, 10th of 11 (second *safest*)

| rule | severity | prior | weight |
|---|---|---|---|
| `side.oxidation` | INFO | **1** | **0.1453 ← the entire score** |
| `side.cterm_cys` | **HIGH** | **80** | withheld — 16 rows (lift was 2.42, right direction) |
| `side.arg_lactam` | INFO | 1 | withheld — inverted, lift 0.58 (ESI detector) |
| `side.racemization` | MEDIUM | 27 | withheld — inverted, lift 0.91 |

**Three of four fired rules unweighted**, including the only HIGH one. The surviving 0.15
comes from a rule the tool itself calls *"a protocol note rather than a discriminating
signal."* Worst real finding: irreversible chain capping.

### How to interpret

1. **Rank inside one assay, not a risk.** No units, no probability. 3.57 means "worse than
   0.92 **on this dataset's definition of failure**" and nothing more.
2. **Never read the score without the `gap` column.** `!!!` = three rules fired that this
   data could not weight.
3. **A low score with gap marks is an evidence statement, not a safety statement.**
   Underpowered ≠ harmless.
4. **Score and prior are a deliberate cross-check.** TAT is where they diverge hardest:
   score 0.15 (near-safest) vs consequence `CAP` (second-worst class). When they disagree,
   the prior is the veto.

---

## Q3 — "Add a plain-language column to the prior table for a non-technical audience"

Done in `3a0cf37`. The descriptive name is now the **first** column of the prior table in
`references/factor-catalogue.md`, so the rule id no longer leads.

| What it detects | Rule | Prior | Consequence | Severity ceiling |
|---|---|---|---|---|
| Chain cut off the resin | `side.diketopiperazine` | **100** | LOSS | HIGH |
| Greasy run (I/L/M/V) | `agg.h_stretch` | 80 | ASSEMBLY | CRITICAL |
| Same residue repeated | `agg.homopolymer_run` | 80 | ASSEMBLY | CRITICAL |
| Cysteine at the anchored end | `side.cterm_cys` | 80 | CAP | HIGH |
| Glutamine caps the growing end | `side.pyroglutamate` | 80 | CAP | HIGH |
| Collapse window above the resin | `agg.anchor_zone` | 60 | ASSEMBLY | HIGH |
| Bulky run, hindered coupling (I/V/T) | `agg.beta_branched_run` | 60 | ASSEMBLY | HIGH |
| Water-repelling 5-residue window | `agg.hydrophobic_window` | 60 | ASSEMBLY | HIGH |
| Too many coupling steps | `agg.length` | 60 | ASSEMBLY | HIGH |
| No Gly or Pro to break it up | `agg.no_disruptor_window` | 60 | ASSEMBLY | HIGH |
| Aspartate rearranges under base | `side.aspartimide` | 54 | PURITY | CRITICAL |
| Ser/Thr/Cys: liability and repair site | `agg.pseudoproline_site` | 41 | ASSEMBLY | MEDIUM |
| Sheet-forming stretch | `agg.sheet_propensity_window` | 41 | ASSEMBLY | MEDIUM |
| Several cysteines to pair up | `side.disulfide` | 27 | PURITY | MEDIUM |
| Residue flips to its mirror image | `side.racemization` | 27 | PURITY | MEDIUM |
| Asn/Gln near the chain end | `stability.deamidation_cterm` | 14 | STABILITY | MEDIUM |
| Asn-Gly deamidation hotspot | `stability.deamidation` | 8 | STABILITY | LOW |
| Arginine missing from the chain | `side.arg_lactam` | 1 | ASSEMBLY | INFO |
| Air-sensitive residues (Met/Trp/Cys) | `side.oxidation` | 1 | STABILITY | INFO |

Plus `seq.nonstandard` ("unreadable residue letter") and `seq.empty` ("no sequence given"),
which carry **no prior** — they report that the *input* is suspect, which is not a point on
the damage scale.

**Design decision worth preserving:** the labels were **not** hand-written into the markdown.
The catalogue's own comment warns that hand-written tables drift from code, so they live in
`RULE_PLAIN_NAME` in `scripts/scan_peptides.py` with a `rule_plain_name()` accessor, and the
markdown is checked against it. Each label paraphrases the message the rule itself emits; the
rule's text and its catalogue section remain the definition.

New guards in `test_scan.py`:
- `the catalogue prior table matches the code` — extended to the name column
- `every rule has a unique, slide-sized plain-language name` — non-empty, unique, ≤ 40 chars

Mutation-tested three ways (changed a label, duplicated one, deleted one); each was caught.
Registered in `test_mutations.py`, so the guard count went **15 → 16**, and the three
documents quoting "fifteen" (`README.md`, `demo/PRESENTATION.md`, `references/validation.md`)
were updated.

---

## Q4 — "How was the AUC table on the presentation slide calculated?"

Slide 34 of `docs/Predicting-peptide-synthesizability-EN.pptx`, headed
*"Not all factors weigh the same — that is three questions"*.

Four rankers scored on the same 1771 peptides. Failure is the positive class; ties take the
mid-rank (`_auc` in `scan_peptides.py`). AUC = "pick one failed and one successful peptide at
random; how often does the ranker put the failed one higher." 0.5 is a coin flip.

| Row | Score per peptide | AUC all rows | AUC inside length 15 | Fitted to the label? |
|---|---|---|---|---|
| Severity tier (baseline) | worst tier fired, 0–4 | **0.5975** | 0.5854 | no |
| Impact prior | **sum** of 1–100 priors of fired rules | **0.6896** | 0.6526 | no |
| Count control | 1 per fired rule | **0.6516** | 0.6045 | no |
| Derived weights (**as shown on the slide**) | sum of derived weights | **0.7057** | 0.6785 | yes — 5-fold CV × 10 seeds |
| Derived weights, **fitted on all rows** | same | **0.7138** | 0.6876 | yes — optimistic, *not on the slide* |

CV detail: `folds=5, seeds=5` → 0.7056 ± 0.0018; `folds=5, seeds=10` → 0.7057 ± 0.0018.
Both reproduce, so the catalogue's "× 10 seeds / 0.7057" and the demo README's
"× 5 seeds / 0.7056" are each correct and consistent.

### The problem with that column, and why it cuts in the project's favour

**The four numbers were not produced by the same procedure, and the slide does not say so.**

The first three rankers are fixed before they see a label — mechanism-assigned tiers, a
computed prior, a count. Nothing is fitted, so a full-sample AUC is legitimate. The derived
weights *are* fitted, so that row is cross-validated and carries a penalty the other three
do not.

Give the weights the same generous treatment as the others and they read **0.7138**, so the
honest prior→weights gap is **0.690 → 0.714 (+0.024)**, not +0.016. The slide's claim is
*"it stays below the derived weights on purpose: a mechanistic prior should lose to
measuring"* — the real gap is **half again larger** than shown, so the correction strengthens
the argument. But a column headed "AUC on 1,771" that mixes full-sample and held-out figures
invites the question, and it should be pre-empted.

**Recommended fix (not yet applied):** change the header to
**"AUC on 1,771 (held out where fitted)"** and add one speaker note: *three of these are
unfitted, so the full-sample AUC is honest; the weights are cross-validated because they are
not.*

### Other figures on slides 33–34, verified

- Chain length: 0.639 overall, **0.500** inside length 15 — no information at all. It was a
  sub-library indicator. Mean hydrophobicity in the same test went 0.734 → 0.740.
- Permutation test on the prior: 2000 reshuffles of the same 19 values across rules; median
  0.6411, 95th pct 0.6803, max 0.7038, **29/2000 matched or beat the real assignment
  (p = 0.0145)**. Three formulas were tried before this one, so the honest adjusted figure is
  **p ≈ 0.044**. Both are on the slide. It holds, but it is not p < 0.001 and must not be
  quoted as though it were.
- Project best model AUC **0.782**; best external predictor **0.714**.
- A third candidate input — "does the catalogue document a mitigation?" — scored *worse*
  (0.6849) and was the only input that was the author's own judgement rather than a source's
  statement. Dropped on both grounds, recorded in `validation.md` Round 6. The shipped
  version is the best of three on one axis, which is itself a selection effect.

---

## Open items for the next agent

Ordered by how likely an examiner is to find them.

1. **Slide 34 header mixes full-sample and held-out AUC** (Q4 above). One-line fix plus a
   speaker note. Not yet applied.
2. **`references/factor-catalogue.md` and `references/validation.md` say "Three of the eleven
   demo sequences show it."** Run the demo: **8 of 11** carry gap marks. Three are the ones
   where the gap changes the *reading*. Anyone who runs the command counts eight. Reword to
   "three of the eight gapped sequences score low enough to mislead."
3. **The `gap` mark has no magnitude, and the tool already knows it.** `!` says a rule was
   withheld but never how much is missing. For decaalanine the withheld lift is 2.55 →
   weight 1.55 → score would be **5.12, moving it from 6th to 4th**. The derivation *prints
   that lift* in the withheld block and discards it at ranking time. Either show the withheld
   lift beside the gap mark as an explicit "understates by up to X", or own the omission.
4. **The impact prior never drives any ranking that ships.** `sequence_weight_score()` uses
   derived weights only, and there is no `--rank-by-prior` flag. The slide's "one number when
   you have no labels" overstates what the tool does. Either add the flag or soften the claim.
5. **Consequence class is the weakest provenance link** — 3 of 21 page-cited (Q1 above).
   Either add citations to the remaining class assignments or state the inference explicitly
   in the catalogue.
6. **Do not let the 11-sequence demo table be mistaken for an evaluation.** It demonstrates a
   *failure mode*; the performance claim is the separate 5-fold CV on 1771 rows. Conflating
   them is the easiest hole to poke.
7. **A 19 × 5 table will not fit a slide** at a legible size — this already broke slide 36
   once. Split by consequence class (LOSS/CAP = 5 rows, ASSEMBLY = 9, PURITY/STABILITY = 5),
   or show 5 and say "14 more in the catalogue". On the slide, drop the "Severity ceiling"
   column: it is already multiplied into the prior and reads as a competing score.
8. **Repeat the two-arm agent tests with n > 1.** Currently n = 1.
9. **`docs/Uvod-projekt-UOOP.pptx` has not been updated** from `docs/05-results.md`.
10. **Still outstanding on the human side: rotate the MySQL password committed in the repo
    history.** Raised repeatedly and still not done. Reference it only as file:line — never
    reproduce the value in any document or commit.

## Standing limitations that apply to every number here

- **One dataset, one outcome measure, one laboratory.** Everything inherits whatever is wrong
  with an MS1 abundance ratio as a definition of "synthesis success".
- **Survivorship.** The label cannot see a chain that was never completed, so a derived
  weight systematically under-weights the `LOSS` and `CAP` classes. Measured, not
  hypothetical: `side.diketopiperazine` weighs 0.46, below six `ASSEMBLY` rules.
- **Ionisation bias.** Positive-mode ESI favours basic residues, so Arg-rich peptides measure
  as purer and `side.arg_lactam` comes out protective (lift 0.58). The tool refuses to invert
  the sign and says why. Cost of that refusal, stated honestly: 0.7125 held-out trusting the
  inverted sign vs 0.7057 clamped — 0.007 AUC paid to avoid encoding a detector artifact as
  chemistry.
- **No weights are shipped and none ever will be.** A weight is a property of a dataset *and*
  its outcome definition. Re-derive on any new assay.
- **Severity ceilings were read off by probing 8000 random sequences.** A severity a rule can
  emit only on input the probe never generated would be missed. The test re-runs the probe and
  catches later drift, but not a gap present from the start.

## Related documents

| File | What it holds |
|---|---|
| `docs/skill-briefing-EN.md` | Professor-facing briefing: every figure on slides 30–36 traced to its source, errors found and fixed, questions to expect |
| `.claude/skills/spps-synthesizability-review/references/validation.md` | Six adversarial validation rounds, including where each was weak |
| `.claude/skills/spps-synthesizability-review/references/factor-catalogue.md` | The factor catalogue: mechanisms, citations, prior table |
| `.claude/skills/spps-synthesizability-review/demo/README.md` | Full annotated demo transcript |
| `docs/Predicting-peptide-synthesizability-EN.pptx` | The 36-slide English deck |
