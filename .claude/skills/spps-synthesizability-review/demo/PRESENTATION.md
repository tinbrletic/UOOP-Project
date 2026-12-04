# Presentation notes

~13.5 minutes plus questions: 1.5 + 1 + 7 + 3 + 1. Taking every `[CUT FOR 6 MIN]` below
brings it to about **8** -- the mark is older than the two sections that were added since.
For a hard 6-minute slot, do only section 1, Mode 3, and section 4's table, and close with
the limits line; for anything shorter, read the one-minute version at the end of this file.

**Before you start — read this, it decides whether the best moment works.**

Run the demo **from the copy inside the project repo**, at
`UOOP-Project/.claude/skills/spps-synthesizability-review/`:

```bash
cd UOOP-Project/.claude/skills/spps-synthesizability-review
bash demo/run_demo.sh --pause
```

Mode 3 — the cohort check, the strongest thing you have — needs a **labelled dataset**. Run
from the repo, the script finds `data/raw/peptide_baza.csv` automatically. Run from the
standalone zip, there is no dataset and **Mode 3 skips with a message**. It degrades
gracefully rather than erroring, but you lose the moment.

If you must present from the zip, pass a labelled file explicitly:

```bash
bash demo/run_demo.sh --pause --labelled mydata.csv --label-column outcome
```

`--pause` waits for Enter between sections so you control the pace. **Do a full dry run once
beforehand** — not to memorise it, but so nothing surprises you. Everything it shows is
computed live; there is no recorded output.

---

## 1. The problem (90 s)

> "A researcher picks up a new source on peptide synthesis — a paper, a vendor handbook, a
> dataset someone published. Three things reliably go wrong.
>
> **First, the same mechanism has five names.** 'Difficult sequence', 'aggregation', 'poor
> solvation', 'incomplete coupling', 'chain association' — one phenomenon, and you only
> recognise it if you already know the vocabulary.
>
> **Second, 'synthesis success' is not one quantity.** A crude HPLC area fraction, an MS1
> abundance ratio, a resin colour test and a UV deprotection-peak shape get pooled as if they
> measured the same thing. They don't.
>
> **Third — and this is the one that bites — a strong-looking effect is often an artifact.**
> Of the measurement, or of the dataset's structure, or of the lab it came from."

**Say this plainly:** the skill is not a synthesis predictor. It is a method for reading
sources critically, plus an instrument for checking sequence-level claims.

---

## 2. What it is (60 s)

Seven things an agent gets:

- **A domain primer.** How SPPS works, and why failures are mostly loss of solvation rather
  than unreactive bonds.
- **A four-axis taxonomy** for classifying any claimed factor: sequence-intrinsic,
  process/environment, **analytical/measurement**, provenance/operator.
- **A workflow** that puts the outcome definition *first*, before reading for conclusions.
- **A catalogue** of known factors with mechanisms, the vocabulary sources use, and page
  citations where they could be verified.
- **A strategy split.** Which factors are specific to Fmoc, to Boc, or neither — and
  `--chemistry` to narrow the rule set, which reports what it withheld.
- **Provenance on every single finding.** Each one is followed by the page it came from and
  the catalogue section to check it in. Twelve of twenty-one rules rest on a page you can
  open; seven rest on a source *type* with no page and **say so** rather than carrying a page
  invented to look rigorous; two make no chemistry claim. `--list-sources` prints the split.
- **Weighting, in two parts that are never collapsed.** *Consequence* (if this fires, how bad
  is it?) is mechanistic and cited. *Weight* (how much does it move your label?) is derived
  from the user's own data; none ships.

> "The one line worth remembering: **a claim is only as transferable as its weakest axis.** A
> sequence rule validated on one instrument under one protocol is a claim about that protocol
> too."

**[CUT FOR 6 MIN: skip the four-item list, say only the weakest-axis line.]**

---

## 3. Live demo (7 min; 5 with the marked cuts)

`bash demo/run_demo.sh --pause`

### Mode 1 — self-test (60 s)

> "First thing on any install. It runs the rules against sequences the literature calls
> difficult, plus benign controls. A difficult case that draws nothing, or a control that
> lights up, is a bug."

**Point at decaalanine.** `AAAAAAAAAA`:

> "This is *the* canonical difficult sequence in the reference literature — it failed on
> standard resin with β-structure and NMR line-broadening as evidence. And it contains **no
> residue from any hydrophobic set**. The standard rule — longest run of Ile, Leu, Met, Val —
> scores it **zero**.
>
> It fires here through a rule that encodes **backbone regularity** instead. I only know that
> rule needs to exist because testing found the gap. I'll come back to that."

### Mode 2 — screen sequences (90 s)

> "Eleven sequences, chosen to exercise each rule family. Findings split into three groups,
> because they answer different questions: will the chain assemble at all; cumulative yield
> loss from length, which is a *separate* mechanism; and discrete side reactions, each with a
> known fix."

**Point at the consequence block while it is on screen** — it is the half of the weighting
that needs no data, and it appears in every scan:

> "That block ranks how bad the outcome is *if* the mechanism fires. Diketopiperazine cleaves
> the chain off the resin, so `LOSS` — no product at all. Aspartimide leaves a by-product next
> to the target, so `PURITY`. It is ordinal, it cites pages, and it needs no dataset. Note it
> says **HIGH and above**: a consequence class carries no confidence of its own, so it is gated
> on the severity floor. One sequence here fires only below the floor and is counted separately
> rather than promoted."

**Then volunteer a weakness before anyone asks:**

> "Notice diketopiperazine fires on 7 of 11. It triggers on glycine or proline anywhere in the
> C-terminal dipeptide, which is common. High prevalence means low specificity — so it's a
> protocol note, not a risk score. The tool doesn't pretend otherwise."

### Mode 2b — the strategy filter (45 s) ← **the research result**

Only if you have the time. If the mentor asked specifically for Fmoc, promote this above
Mode 2 — it answers their question directly.

> "The task said Fmoc. So I classified every factor in the catalogue against the source's own
> chapter structure — Houben-Weyl §4.3.2.1 is Boc/benzyl, §4.3.2.2 is Fmoc/tBu — and added a
> `--chemistry` flag. Here's Fmoc."

```
Chemistry filter: FMOC
  withheld: none
```

**Do not apologise for that output. Lead with it.**

> "Nothing is withheld. That's the finding, not a bug. Almost every *sequence-detectable*
> liability is strategy-independent — aggregation, hydrophobic runs, pyroglutamate, arginine
> lactam, disulfide handling, oxidation all behave the same whichever strategy you use. What
> differs is the **mitigation and the magnitude**, not whether the sequence is at risk. There
> is exactly **one** Fmoc-exclusive sequence rule — base-catalysed elimination of a
> C-terminal cysteine ester, page 748 — and **zero** Boc-exclusive ones, because Boc's
> hazards are process-level. So instead of inventing rules it can't support, the tool names
> those four hazards and says no rule covers them."

**If asked "so is anything different at all?"** — yes, and say it precisely, because this is
where a careless version of the answer would be wrong:

> "Diketopiperazine and aspartimide are the interesting cases. Both happen in either
> strategy, so neither is Fmoc-specific and neither gets filtered out. But the source grades
> DKP as 'much more severe in Fmoc chemistry', because there the ring closes *during* the
> deprotection step — a step you cannot skip. Same mechanism, different magnitude, different
> fix. That is a fourth class, and flattening it either way would be an error."

**Why this is the right card to play:** it is a negative result, reported as a negative
result, with the classification that produced it available for checking. It also shows
restraint — the obvious move was to tag a dozen features "Fmoc" and claim a feature.

### Mode 3 — calibrate on real data (2.5 min) ← **the moment**

> "This is the mode that matters, and the reason the scanner ships **no hardcoded effect
> sizes.** Predictive power belongs to a dataset and its outcome definition, not to the
> chemistry. So it derives them for the data in front of you."

**Three beats, in order. Don't rush the third.**

**(a) Per-rule lift.**
> "Lift 3.19 on the hydrophobic window — a real effect. Lift **0.58** on the arginine rule: it
> fires *more often on successes*. That's not chemistry. This label is MS-derived, and basic
> residues ionise well in positive-mode ESI, so the 'effect' is plausibly in the detector. And
> the homopolymer rule shows lift 2.55 but fires on **3 of 1771 rows** — the tool marks it
> **UNTESTED**, because it expects 0.4 failures. Untested is not refuted."

**(b) Severity tiers.**
> "Severity is assigned from mechanism, so whether it ranks *risk on your data* is an empirical
> question. Here CRITICAL is 1.57× base rate, HIGH is 1.24× — and **MEDIUM is 0.81×, below
> base.** MEDIUM means 'unremarkable', not 'at risk'. So the default threshold is HIGH, and the
> tool prints this rather than quietly flagging 90% of sequences."

**(c) The cohort check.** Let it land.
> "Now the headline. Length looks like the strongest single feature — AUC **0.639**. The tool
> notices that length-15 peptides are 58% of the rows and carry **87% of the failures**, so it
> re-checks every feature inside that one cohort.
>
> Length goes to **0.500**. No information at all. It was standing in for a sub-library.
>
> Mean hydrophobicity goes from 0.734 to **0.740** — slightly *stronger*. One of those is
> chemistry. The other was never a chemical signal, and the published paper this dataset comes
> from reports length as its best single feature."

**[CUT FOR 6 MIN: show Mode 1 for 30 s and Mode 3(c) only. Skip Mode 2 entirely.]**

---

### Mode 4 — weight the rules (90 s) ← **the second-strongest card**

> "A reviewer will say: you treat every factor as equal. Correct, and that was wrong. But the
> fix is not to invent numbers. 'How much does this matter' is **two** questions."

> "**Consequence** is mechanistic and cited: diketopiperazine cleaves the chain off the resin,
> so `LOSS`; aspartimide leaves a by-product next to the target, so `PURITY`. Needs no data.
> **Weight** is how much it moves *your* label, derived by `--derive-weights`. Nothing ships."

Then show the derived table and **point at one row**:

> "Diketopiperazine. Consequence `LOSS` — total loss of the chain — and it derives a weight
> *below six aggregation rules*. That is not a bug, it is **survivorship**. The label is MS1
> crude purity, and a peptide DKP destroyed is absent from the spectrum, not impure in it. The
> assay cannot count what it lost. That is exactly why I did not collapse the two numbers into
> one."

Then the refusal, and **state the price**:

> "Arginine lactam comes out at lift 0.58 — it fires *more* on successes. I clamp that to
> zero instead of giving it a negative weight, because basic residues ionise well in ESI and
> this label is MS-derived, so the 'effect' is probably the detector. A negative weight would
> make this tool tell a chemist to **add arginine to fix a synthesis**. The clamp costs
> **0.007 AUC** — 0.7125 unclamped against 0.7057 clamped. I am telling you the price rather
> than hiding it."

Then the numbers:

> "Held out, not fitted: **0.706 against 0.598** for the severity tiers it replaces, and
> **0.679 against 0.585** inside the length-15 cohort — so the gain is not the cohort again.
> The tiers deserved replacing: their ordering was not even monotone."

**[CUT FOR 6 MIN: show only the derived table and the DKP row. Skip the clamp and the AUCs.]**

### The slide to linger on, if they are skeptical

The `gap` column, on the demo file:

| Sequence | Score | What it is |
|---|---|---|
| `VQAAIDYING` | 0.92 | ACP(65–74), the standard difficult-coupling benchmark |
| `YGRKKRRQRRRC` | 0.15 | C-terminal Cys, consequence `CAP` — rule withheld as untested |
| `AAAAAAAAAA` | 3.57 | Decaalanine; its **own** rule contributed nothing |

> "A weighting that quietly ranked decaalanine and ACP(65–74) as low-risk would be worse than
> no weighting at all. I cannot fix it — this dataset genuinely cannot weight those rules. So
> the tool marks every one of them and prints, in as many words, that a score of zero is not a
> clean bill of health."

## 4. How it was validated (3 min) — your strongest card

> "Six rounds. Three on sources the skill had not been built from, and three on the skill's own
> claims and code. Every one found real defects, which were then fixed."

| Round | What was tested | What it found |
|---|---|---|
| 1 | Houben-Weyl E22a–c, ~2500 pages | **16 defects.** Including that the hydrophobic-run rule scored decaalanine zero, and that the racemization list named the wrong residues — the measured data puts **Ser** highest, and Ser wasn't in my list at all |
| 2 | A public ML codebase, **with a no-skill control** | The skill arm beat the control. Decisive finding: a curve the repo labelled "aggregation" is pure multiplicative yield loss — flat per-step ratio at every cycle |
| 3 | A 2026 *Nature Chemistry* paper, **full skill vs trimmed skill** | The trimmed arm matched the full one, so I **cut 1,300 words** |
| 4 | **The catalogue's own citations**, re-read page by page | Two section numbers wrong; one claim demoted to `[uncited]` because the page says something narrower; and two bugs in my own code that the self-test passed |
| 5 | **The weighting, before building it** | The severity tiers were not even monotone (MEDIUM 0.78× below LOW 0.90×), so the premise held. It also refuted one of **my own** objections: I expected summing correlated rules to double-count badly, and 167 of 171 rule pairs came in below φ 0.3 |

**[CUT FOR 6 MIN: show the table and read rounds 1 and 5 only. The table does the work --
you do not have to narrate every row.]**

**The part worth a sentence of its own:**

> "The tests are themselves tested. `test_mutations.py` disables each of **fifteen** guards in a
> copy of the scanner and requires the named check to fail. A suite that has never failed has
> not been tested. And it caught a real near-miss: one mutation silently failed to match the
> code, which looks exactly like a test that caught nothing — so every mutation now asserts it
> applied before the suite runs."

**The honest framing — use it, it's the point:**

> "Round 1 found that my racemization list came from *which residues get special protecting
> groups in practice*, not from measured rates. That's a mistake you cannot see from inside.
>
> Round 3's paper **contradicts the skill's central claim.** I argue position beats
> composition; it reports composition dominating, with 40 synthesised peptides behind it. I
> recorded that as an **open question with the evidence on both sides**, not as a defeat and
> not as something to dismiss.
>
> And `references/validation.md` records where each test was *weak*: my trimmed test file was
> broken, I leaked three scoring criteria into both arms of Round 2, and two of the three
> agent-test rounds were n=1. Round 4 records two bugs my own self-test could not catch."

**If you want one more, it is recent and it is the best of them:**

> "Writing the walkthrough for the weighting found a defect I had shipped an hour earlier. The
> consequence roll-up ignored severity, so one LOW-severity finding promoted a deliberately
> *benign* control to the second-worst class — and five of seven `LOSS` findings were MEDIUM, a
> tier I had already measured at 0.78× base rate. The headline read `LOSS 7` while resting on
> the weakest evidence. It is now gated on the severity floor, `LOSS` 7 to 2, with a test and a
> ninth mutation so it cannot come back. **Documenting the feature is what caught it.**"

> "That last part is deliberate. The failure mode for work like this is a document that only
> records its successes."

---

## 5. Limits — say these before you're asked (60 s)

- **Mechanistic flags, not calibrated probabilities.** Thresholds come from published
  mechanism, not from fitting.
- **The guidance wording was never pressure-tested.** The rules are validated against labelled
  data; whether the *prose* binds under competing incentives is unmeasured.
- **n=1 per arm** in two of the three agent-test rounds.
- The Fmoc/Boc split rests on **one reference work's chapter structure**, and three of its
  Fmoc-specific entries are Fmoc-associated by convention, not by a mechanism that *requires*
  base deprotection. That is a weaker claim than the C-terminal Cys case and is labelled so.
- **51 citation instances across 24 pages and 9 chapter sections**, each checked against the
  source; two claims are tagged `[uncited]`. Absence of a reference is the mark — I didn't
  manufacture any.
- **The weights come from one dataset and one outcome definition.** Held-out AUC 0.706 is for
  MS1 crude purity on 1771 peptides from one source. It is not a number for your assay, which
  is why the tool ships none and makes you derive your own.
- **Six of nineteen rules could not be weighted at all** on that data — two for too few rows,
  four for an inverted lift. The tool marks the gap; it cannot fill it.
- **Evidence base skews short.** Therapeutic peptides run 30–40 residues; much of this
  transfers only partly.

---

## Questions you should expect

**"How do you know the rules are right?"**
> For the most part I don't, and the tool says so. That's what calibration mode is for — it
> derives lift on your data and marks a rule UNTESTED when the data can't exercise it. Two of
> my own rules scored near chance on the one labelled set I had; both turned out to be
> underpowered or degenerate on short peptides rather than wrong, and the output names which.

**"Isn't this just a lookup table?"**
> The catalogue is the smallest part of it. A strong model already knows that Asp-Gly causes
> aspartimide — I tested that, and the no-skill control produced most of the catalogue's
> side-reaction content unprompted. What it did *not* produce was the measurement axis: that
> the aspartimide motif scores AUC 0.504 on this dataset because an MS1 abundance ratio
> largely cannot see isobaric by-products. Absence of signal as evidence about the *assay*
> rather than the chemistry — that's the method, and it's where the value is.

**"Did you validate it?"**
> Six rounds, documented including their flaws -- three against sources the skill was not
> built from, two against its own claims and its own code. Point at
> `references/validation.md`. Round 4 re-read every citation and found two wrong section
> numbers and one claim with no support behind it; Round 5 refuted an objection I had raised
> myself. And `scripts/test_mutations.py` tests the tests: it disables each of fifteen guards in
> turn and requires the suite to fail.

**"MEDIUM below base rate — isn't that a bug?"**
> It's a measurement. Severity comes from mechanism; whether a tier ranks risk on a given
> dataset is empirical. The tool measures it and changes its own default threshold rather than
> relabelling the rules to look better.

**"That 2026 paper contradicts you. Is your skill wrong?"**
> Partly, and it's recorded as an open question with both sides. Their shuffle experiment is
> real work. But the aggregate hides a 95%/70% asymmetry — shuffling *created* aggregation 30%
> of the time — there are no replicate syntheses to separate that from label noise, the effect
> is ~9 points over an unstated baseline, and shuffling has *zero* power on low-complexity
> sequences, so decaalanine is invisible to that design by construction. The defensible reading
> is that composition carries more than the field assumed and order carries less, **but not
> zero**, in one narrow scope.

**"Why so few citations?"**
> Because I only cited what I could verify. There are 51 page- or section-level citations
> across 24 pages and 9 chapter sections, each checked against the source text. The rest are
> standard knowledge I couldn't trace to a checked location, and they say so. A
> plausible-looking citation on an unchecked claim is worse than an admitted gap: one
> fabricated reference discredits the real ones. Re-reading the pages for the Fmoc
> classification also cost me one claim — I had attributed premature Fmoc removal to aged
> DMF; the page says dimethylamine impairs *coupling*, so that claim is now tagged uncited.

**"Is this Fmoc-specific or not?"** ← likely, if the brief said Fmoc
> Both, deliberately. `--chemistry fmoc` narrows the rule set and names what it withheld.
> But the honest answer is that almost nothing needed withholding: there is **one**
> Fmoc-exclusive sequence rule and **no** Boc-exclusive ones, because Boc's distinctive
> hazards — trifluoroacetylation, HF cleavage — are process-level and invisible to a
> sequence scan. What the strategies really differ in is **mitigation and magnitude**. The
> source grades diketopiperazine as "much more severe in Fmoc chemistry" without making it
> exclusive, which is why there is a fourth class, *Fmoc-aggravated*, that the filter
> deliberately does not remove.

**"Couldn't a model just do this without the skill?"**
> Partly — and I measured it rather than guessing. In Round 2 a no-skill control matched the
> skill arm on several findings. The skill arm won on the things that came from reading the
> primary literature: separating aggregation from cumulative yield, stratifying before
> believing a feature, and reading absence of signal as a statement about the assay.

**"Aren't your weights just made up?"**
> No, and that is the one thing I was most careful about. There are **no** weights in the
> tool. `--derive-weights` computes them from your labelled data, writes them to a JSON file
> with their own provenance — which dataset, which outcome column, which failure value, the
> cross-validated AUC, every withheld rule and its lift — and the file says not to carry them
> to another assay. What I did author is the **consequence** ordering, and that is ordinal and
> cited: chain-off-the-resin outranks a by-product. No number invented.

**"Why not just one risk score?"**
> Because the two components disagree, and the disagreement is the useful part. Measured: the
> only `LOSS`-class rule derived a weight below six `ASSEMBLY` rules, because an MS-purity
> label cannot see a chain that was never completed. One number would have hidden that. Two
> numbers make a reviewer ask the right question.

**"What would you do next?"**
> Pressure-test the wording — that's the one methodological gap I know about and haven't
> closed. Then repeat the two-arm tests with more than one run per arm, because n=1 can't
> distinguish a real difference from agent variance.

**"How does this relate to your ML project?"**
> The skill was tested *against* the project, and found two critical defects in it: the
> compositional feature columns were mislabelled — eight of nine held a different quantity
> than their name — and the headline feature was a cohort artifact. Both are fixed, with a
> 46,046-cell regression test proving the rebuild reproduces the original data.

---

## One-minute version, if the slot collapses

> "It's a method plus an instrument for finding what affects peptide synthesis in any source,
> and for checking whether the source's claims hold.
>
> The single demo: on a published dataset, chain length looks like the best predictor at AUC
> 0.639. The tool notices one length accounts for 87% of the failures, re-checks inside that
> cohort, and length drops to **0.500** — no information. Hydrophobicity holds at 0.740. One is
> chemistry; the other was a sub-library indicator.
>
> And it weights factors rather than treating them as equals — but in two parts, because they
> disagree. *Consequence* is mechanistic: chain-off-the-resin outranks a by-product. *Weight*
> is derived from your data, and none ships. Weighting beats the mechanism-assigned severity
> tiers by **0.108 AUC held-out**, and it holds inside a single-length cohort, so it is not the
> cohort.
>
> It was tested six times — three on sources it wasn't built from, three on its own claims and
> code. Each round found defects in it. They're all written down, including where the tests
> themselves were weak."
