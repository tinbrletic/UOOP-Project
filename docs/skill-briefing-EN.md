# Briefing: the SPPS synthesizability skill

Notes for explaining the skill and the recent changes. Everything here is checkable —
each claim names the file or the command that proves it.

Run every command from:

```bash
cd .claude/skills/spps-synthesizability-review
```

---

## 1. The thirty-second answer

The two ML strands in the deck both land around AUC 0.76 and neither tells you **which
chemical factors matter** or **whether a published claim about them is true**. The skill
is the third strand: a written method plus a command-line instrument that reads any
source — paper, patent, vendor handbook, protocol, codebase, dataset, model card — finds
what it claims about peptide synthesis, and then checks those claims against the data in
front of you.

It is **not a model.** It ships no trained weights. It screens sequences for known
liabilities and calibrates on *your* labels rather than carrying someone else's numbers.

| | |
|---|---|
| Files | 14 |
| Factor catalogue | 10,346 words, page-level citations |
| Scanner | 1,976 lines, 21 rules |
| Test suites | 4 (`test_scan`, `test_mutations`, `verify_docs`, `--selftest`) |
| Validation rounds | 6, all adversarial |

---

## 2. What changed, point by point

### Point 1 — restrict the factors to Fmoc-SPPS

Every rule is now classified by Nα-protection strategy, into four classes rather than two:

| Class | Meaning |
|---|---|
| Fmoc-only | The mechanism *requires* base deprotection (e.g. aspartimide via piperidine) |
| Boc-only | Requires the acid route (HF/TFMSA) |
| **Fmoc-aggravated** | Happens in both, but is *worse* under Fmoc |
| Strategy-independent | Chemistry does not care which route you use |

The fourth-class distinction is the point. A two-way Fmoc/Boc split would have thrown
away rules that fire in both routes but hurt more under Fmoc.

```bash
python3 scripts/scan_peptides.py peptides.fasta --chemistry fmoc
```

It **reports what it withheld** instead of silently narrowing the output — so a reviewer
can see what the filter removed.

*Known gap, state it before you are asked:* the classification rests on one reference
work's chapter structure (Houben-Weyl E22a §4.3.2.1 Boc / §4.3.2.2 Fmoc), and three
Fmoc-specific entries are Fmoc-associated **by era and convention**, not by a mechanism
that strictly requires base deprotection. Validation Round 4 names which three.

### Point 2 — weights 1 to 100

This was asked as "is it possible?" — the answer was settled by **measuring, not
arguing**. Three candidate formulas were built, run on the 1,771-peptide set, and the
winner was put through controls designed to beat it by accident.

Weight is **three separate questions**, and collapsing them into one number is the
mistake the slide warns about:

| Quantity | Question | Source | AUC |
|---|---|---|---|
| Severity tier | How alarming does it sound? | Assigned from mechanism | 0.598 |
| Consequence class | If it fires, how bad is the outcome? | Cited mechanism, no data needed | ordinal, not a ranker |
| **Impact prior (1–100)** | One number when you have no labels | **Computed:** consequence rank × severity ceiling, rescaled | **0.690** |
| Derived weight | How much does it move *your* label? | Your labelled data; none ships | 0.706 |

**The sentence that defends it:** the prior is *computed*, not chosen. Both inputs are
classifications already in the catalogue with pages behind them, the formula is
published, and **no per-factor constant was fitted to any outcome** — change a
consequence class and the prior moves with it. 19 rules resolve to only 9 distinct
values.

It is deliberately **below** the derived weights (0.690 vs 0.706). A mechanistic prior
*should* lose to measuring. A prior that beat measurement would mean the measurement was
broken.

```bash
grep -n "IMPACT_PRIOR\|RULE_SEVERITY_CEILING" scripts/scan_peptides.py
```

### Point 3 — a source on every factor and every finding

Two halves:

1. **In the catalogue** — a 21-row provenance table, generated from the code, giving each
   rule its citation and section.
2. **In the output** — every finding the scanner prints is followed by a `src:` line
   naming the catalogue section *first*, then the page or source type. Section first is
   deliberate: if the line wraps, the locator a reviewer navigates by is still on line one.

```bash
python3 scripts/scan_peptides.py --list-sources
```

That groups all 21 rules by how strong the source is:

| Group | Count |
|---|---|
| Page-level citation you can open | 12 |
| Source *type* only (vendor, textbook), no page — **and it says so** | 7 |
| Makes no chemistry claim (input validation) | 2 |

**The honest-gap principle, worth saying out loud:** a page invented to look rigorous is
worse than an admitted gap. Where a page proves the *mechanism* but not the *detector*,
the citation says "mechanism only; detector textbook". Houben-Weyl E22a p24 establishes
β-sheet association but names **no run lengths** — citing it for "hydrophobic run of 5"
would be exactly the move the skill exists to catch.

`test_scan.py` fails if any rule loses its source, if a chemistry rule names no section,
or if the catalogue's hand-written copy of the table drifts from the code.

### Point 4 — English slides on the skill

Slides 30–36 added; slides 1–29 then translated (see §5).

---

## 3. Every number on slides 30–36, and where it comes from

Have this ready. "Where did that come from?" is the most likely question.

| Figure | Slide | Source |
|---|---|---|
| 14 files, 10,346 words, 1,976 lines, 21 rules | 30 | `wc` on the shipped files |
| Project best AUC 0.782; external best 0.714 | 30 | `docs/05-results.md` |
| 12 page / 7 type-only / 2 no-claim | 31 | `--list-sources` |
| 8 / 1 / 10 / 2 rules per axis | 32 | rule table in `scan_peptides.py` |
| Length 0.639 → **0.500** in-cohort | 33 | `validation.md` Round 6 |
| Hydrophobicity 0.734 → **0.740** in the same test | 33 | `demo/README.md` stratified table (`janin_mean`) |
| Arg δ-lactam lift 0.58 | 33 | calibration output |
| MEDIUM 0.78× below LOW 0.90× | 33 | calibration output |
| 0.598 / 0.690 / 0.706 | 34 | `validation.md` Round 6 table |
| Count control 0.652; cohort 0.653 | 34 | `validation.md` Round 6 |
| Permutation 29/2000, p = 0.0145, **adj. p ≈ 0.044** | 34 | `validation.md` Round 6 |
| 16 defects, Round 1 | 36 | `validation.md` Round 1 |
| SKILL.md 3,286 → ~1,950 words | 36 | `validation.md` Round 3 |
| 167 of 171 rule pairs below φ 0.3 | 36 | `validation.md` Round 5 |
| 15 guards | 36 | `python3 scripts/test_mutations.py` |

**On the permutation p-value — say both numbers.** The raw figure is p = 0.0145. Three
formulas were tried before that one, so the honest adjusted figure is **p ≈ 0.044**. It
holds, but it is not p < 0.001 and must not be quoted as though it were. Volunteering
this is a stronger position than being caught on it.

---

## 4. Errors found and fixed — this is a strong card, not a weakness

A professor who sees a process that **catches its own mistakes** trusts the result more
than one that claims none. Four were found while building the new slides, by checking
each figure against the files rather than against memory:

| Error | Correction |
|---|---|
| `validation.md` contradicted itself: its opening said Round 6 used *three* controls, its own section heading said *Four* | The baseline comparison is not a control. Heading now reads "three controls, plus the baseline it replaces" |
| README and presentation notes said the mutation harness covered *twelve* guards (one spot said *nine*) | It covers **fifteen**. Verified by running it, not by reading |
| A draft slide put both models at "AUC ≈ 0.76" | Real figures: project best **0.782**, best external predictor **0.714** |
| A draft slide quoted the Round 3 trim as "1,300 words" | Real figures: 3,286 → ~1,950 |

And three **in the deck itself**, found by checking the slides against the dataset
(all 1,771 rows of `data/processed/peptide_baza_formatted.csv`):

| Deck said | Data says |
|---|---|
| `X5_*` = "position 5 identity", listed as one-hot | **Amino-acid composition counts** — how many times each residue occurs anywhere. Values reach 9, so it cannot be one-hot |
| `X4_*` = "position 4 identity" | **N-terminal residue, one-hot** (matches residue 1 in 1,771/1,771 rows). X4/X5/X8 are *column-block* names, not positions |
| "adding **two** large families of one-hot features" | **Three** families: X4_*, X5_*, X8_* — and only X4_* is one-hot |

All three are corrected in the English deck (slides 8, 9, 22).

**How to explain it if asked:** the names X4/X5/X8 come from the column blocks in the
generated file, not from sequence positions. The original caption read the name as a
position. The fix does not change any result — the features were always what they were,
only the description was wrong.

---

## 5. The translation

Slides 1–29 were translated at **text-run level** in the OOXML, so every bold, size and
colour attribute is preserved exactly — nothing was retyped or reformatted.

- 399 text runs replaced across 29 slides, plus 3 chart strings and the chart legend
  (`Neuspješni/Uspješni` → `Failed/Succeeded`).
- `docProps/app.xml` outline titles regenerated, so PowerPoint's outline pane is English too.
- Croatian `„…“` quotes normalised to English `"…"` throughout.
- Verified: zero Croatian characters remain anywhere in the package except the author
  name in document properties.
- Validated against the original template and visually checked at full render.

---

## 6. Questions to expect

**"Isn't the 1–100 prior just a hardcoded effect size with a new name?"**
No, and the distinction is load-bearing. It is computed from two classifications that
already carry citations, by a published formula. No per-factor constant was chosen by
hand or fitted to an outcome. And the tool reports the prior (0.690) *and* the measured
weights (0.706) *and* the gap — it never lets the shipped number stand in for the
measured one.

**"How do you know the prior isn't just counting how many rules fired?"**
That control was run. Setting every weight to 1 scores 0.652. The prior beats counting by
+0.038, so the values carry information beyond the count.

**"Could it be a cohort artifact, like the length feature was?"**
Also tested. Inside the single length that holds 87% of the failures — the stratum that
destroyed chain length as a feature — the prior holds at 0.653 against the count
control's 0.605.

**"Why trust the tests?"**
Because the tests are themselves tested. `test_mutations.py` disables each of fifteen
guards in a copy of the scanner and requires the suite to fail. This caught a real
near-miss: a mutation that silently failed to apply looked exactly like a test that
caught nothing.

**"What are the limits?"**
One dataset, one outcome measure, one laboratory. An MS1-purity label **cannot see a
chain that was never completed**, so derived weights systematically under-weight the
worst consequences. Nine distinct prior values across nineteen rules is honest
resolution; the 1–100 scale implies a hundred — reading 54 versus 60 as meaningful is
reading more than is there. Two of three agent-test rounds used n=1 per arm.

---

## 7. Where to read more

| For | Read |
|---|---|
| The method itself | `SKILL.md` |
| The factors, mechanisms, citations | `references/factor-catalogue.md` |
| **How it was tested and where the tests were weak** | `references/validation.md` |
| Design decisions and the arguments against them | `README.md` |
| Live walkthrough with real output | `demo/README.md` |
| Speaker notes, timings, expected questions | `demo/PRESENTATION.md` |

`validation.md` is the one to study. It records what each round found **and where each
round was weak** — including a test that refuted an objection raised during its own
design.

To see the whole thing run live:

```bash
bash demo/run_demo.sh --pause
```
