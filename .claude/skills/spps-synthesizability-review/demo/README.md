# Demo — five minutes, three modes

Every command below runs from the skill directory with no setup beyond Python 3.8+.
The outputs shown are **real output, trimmed for length** — not illustrations.

```bash
cd spps-synthesizability-review
```

**Prefer it paced and narrated?** `bash demo/run_demo.sh --pause` runs all three modes
live, waiting for Enter between sections. Speaker notes with timings and anticipated
questions are in [`PRESENTATION.md`](PRESENTATION.md).

---

## 1. Self-test — does the rule set behave?

Run this first on any new install, and whenever you change a rule.

```bash
python3 scripts/scan_peptides.py --selftest
```

It scans sequences the literature names as known-difficult, plus benign controls.
**A difficult case that draws nothing, or a control that lights up, is a rule defect.**

```
AAAAAAAAAA                       CRITICAL  decaalanine - the canonical difficult
                                           sequence; beta-structure and severe resin
                                           shrinkage, NMR line-broadening 8-10 residues
                                           from resin
    [CRITICAL] agg.homopolymer_run
    [MEDIUM  ] agg.hydrophobic_window
    [MEDIUM  ] agg.no_disruptor_window
...
YGRKKRRQRRRC                     HIGH      TAT(47-57) with a C-terminal Cys for
                                           conjugation - a very common construct, and
                                           the one Fmoc-SPECIFIC sequence hazard: base-
                                           catalysed elimination of the C-terminal Cys
                                           ester
    [HIGH    ] side.cterm_cys
    [MEDIUM  ] side.racemization
...
AGSGAGSGAK                       INFO      benign control - Gly/Ser rich, should stay
                                           quiet
    (nothing)
```

Decaalanine is the case worth watching. It contains no residue from any hydrophobic set, so a
rule set built on hydrophobic-residue identity scores it zero — and it is the founding
difficult sequence in the reference literature (HW-E22a p726). It fires here through
`agg.homopolymer_run`, which encodes **backbone regularity** instead.

---

## 2. Screen sequences

```bash
python3 scripts/scan_peptides.py demo/example.fasta
```

`demo/example.fasta` holds eleven sequences chosen to exercise each rule family: two
literature-named difficult cases, a natural 30-mer, contrived aliphatic runs, three
side-reaction motifs, a real conjugation construct ending in Cys, and two benign controls.

Findings are split into three groups that answer **different questions** — this separation is
the point, not decoration:

```
CHAIN-ASSEMBLY DIFFICULTY  (solvation / steric access)
  agg.hydrophobic_window          7  ( 63.6% of sequences)
  agg.anchor_zone                 5  ( 45.5% of sequences)
  agg.h_stretch                   4  ( 36.4% of sequences)
  agg.pseudoproline_site          2  ( 18.2% of sequences)
  agg.homopolymer_run             1  (  9.1% of sequences)

CUMULATIVE YIELD  (length; distinct from aggregation)
  agg.length                      1  (  9.1% of sequences)

PROCESS LIABILITIES  (discrete, each with a mitigation)
  side.diketopiperazine           7  ( 63.6% of sequences)
  side.racemization               4  ( 36.4% of sequences)
  side.aspartimide                3  ( 27.3% of sequences)
  side.pyroglutamate              3  ( 27.3% of sequences)
  side.cterm_cys                  1  (  9.1% of sequences)
```

Per-sequence output names positions and mechanisms, worst first:

```
QLLLLVDGKP   (len 10, h_stretch 5, Janin -0.050)
  [CRITICAL] Aliphatic-hydrophobic run of 5 (I/L/M/V) at position 2. Strong on-resin
             aggregation risk; expect incomplete couplings through this region.
  [CRITICAL] Asp-G at position 7 (sensitivity +++++). Cumulative piperidine exposure
             moderate: this Asp sits through ~3 further Fmoc-removal cycles out of 9.
  [HIGH    ] Hydrophobic 5-residue window (mean Kyte-Doolittle 3.88) at position 2:
             LLLLV
  [HIGH    ] N-terminal Gln. Cyclises to pyroglutamate, capping the chain.
  [HIGH    ] Pro at C-terminal position 10. DKP cyclisation cleaves the chain off the
             resin - a loss, not an impurity. Occurs in both strategies but "much more
             severe in Fmoc chemistry" (HW-E22a p728-729), where it runs inside the
             deprotection step itself. Use 2-chlorotrityl resin; see catalogue 1.3 for
             alternatives.
```

Two details in that one finding are worth pointing at. The **aspartimide** line counts the
deprotection cycles this particular Asp will sit through, because the hazard is cumulative
piperidine exposure and therefore positional — an Asp installed early is exposed far longer
than one near the N-terminus. The **DKP** line quotes the source's own strategy grading
rather than flattening it: the mechanism exists in both strategies, and is graded worse in
one.

**Two things to notice, both honest limitations rather than selling points:**

- `side.diketopiperazine` fires on 7 of 11. It triggers on Gly or Pro anywhere in the
  C-terminal dipeptide, which is common. High prevalence means low specificity — treat it as
  a protocol note (use 2-chlorotrityl resin when Pro is C-terminal) rather than a risk score.
- `agg.anchor_zone` on a 10-mer reports a zone of **two residues**, because the window is
  measured 8–25 positions from the C-terminal anchor and a 10-mer barely has one. This is the
  degeneracy the catalogue warns about, visible in the output. The rule is near-useless on
  short peptides and says so when you calibrate.

Other formats: `--format json` for machine consumption, `--format csv` for a per-sequence
feature table. Input can be CSV, TSV, XLSX, FASTA or plain text; the sequence column is
auto-detected, or name it with `--column`.

---

## 2b. Narrow to one Nalpha-protection strategy

Fmoc/tBu removes the Nα group with base each cycle; Boc/Bzl removes it with acid. A few
mechanisms belong to one strategy only, so advice can be right in general and wrong for
the chemistry in front of you.

```bash
python3 scripts/scan_peptides.py demo/example.fasta --chemistry fmoc
```

```
Chemistry filter: FMOC
  withheld: none -- every sequence rule here is strategy-independent,
  or belongs to FMOC.
```

**That "none" is the research result, not an empty feature.** Classifying every catalogue
entry against the source's own chapter split (Houben-Weyl §4.3.2.1 is Boc/Bzl, §4.3.2.2 is
Fmoc/tBu) showed that almost every *sequence-detectable* liability is strategy-independent.
Aggregation, hydrophobic and homopolymer runs, pyroglutamate, Arg δ-lactam, disulfide
handling and oxidation work the same way in both. What differs is the **mitigation and the
magnitude**, not whether the sequence is at risk.

The asymmetry shows up the other way round:

```bash
python3 scripts/scan_peptides.py demo/example.fasta --chemistry boc
```

```
Chemistry filter: BOC
  withheld (belong to the other strategy): side.cterm_cys
  NOTE: Boc/Bzl hazards are process-level and invisible to a sequence
  scan. No rule below covers them. They are:
    - trifluoroacetylation: residual TFA from Nalpha-deprotection is
      activated by diimide reagents and caps the chain irreversibly;
      quaternary ammonium groups on chloromethyl resins bind TFA strongly
      and make it worse
    - aspartimide via the ACID route (HF, TFMSA, 6N HCl) rather than the
      base route
    - HF / TFMSA final cleavage and its own side reactions
```

Three things to take from that output:

- **There is exactly one Fmoc-exclusive sequence rule.** `side.cterm_cys` — base-catalysed
  elimination of a C-terminal Cys ester to dehydroalanine, then piperidine addition
  (HW-E22a p748). It needs piperidine, so Boc chemistry does not have it.
- **There are no Boc-exclusive sequence rules at all**, so rather than invent some, the
  tool names the four process-level Boc hazards and says no rule covers them.
- **The filter reports what it withheld** instead of silently narrowing the output. Default
  is `any`: a withheld rule you did not ask about is worse than a tagged superset.

`references/factor-catalogue.md` opens with the full classification and the page citations
behind each assignment. It has a fourth class the flag deliberately does **not** filter on:
*Fmoc-aggravated* — same mechanism in both strategies, but graded worse in one. DKP is the
clearest case: "the problem is much more severe in Fmoc chemistry, where secondary amines are
used to deprotect the Fmoc group and cyclization-cleavage proceeds during the deprotection
step" (HW-E22a p728–729). Filtering those out would lose a real hazard, so the rule stays on
under every setting and the grading is recorded in the catalogue instead.

---

## 3. Calibrate on your own labelled data

This is the mode that matters, and the reason the scanner ships **no hardcoded effect sizes**.

```bash
python3 scripts/scan_peptides.py mydata.csv --label-column outcome
```

Any table with a sequence column and an outcome column works. The worked example below uses
1771 peptides labelled by MS1 crude purity:

```
n = 1771   outcome column = 'target_col'   value counted as failure = '0'
failures = 232 (13.1%)   successes = 1539
```

### It measures its own severity tiers

Severity labels are assigned from mechanism, so whether they rank *risk on your data* is an
empirical question:

```
worst tier      n   fail  fail rate  vs base
CRITICAL       73     15      0.205    1.57x
HIGH          851    140      0.165    1.26x
MEDIUM        674     69      0.102    0.78x   <- at or below base rate
LOW            34      4      0.118    0.90x   <- at or below base rate
INFO          139      4      0.029    0.22x   <- at or below base rate
(all)        1771    232      0.131
```

On this dataset **MEDIUM sits below the base rate** — it means "unremarkable", not "at risk".
That is why the default listing floor is HIGH, and why the tool prints this instead of quietly
flagging 90% of sequences.

### It runs a cohort check automatically

```
WARNING: length 15 holds 87% of all failures and 58% of all rows.
That is a distinct sub-library, not a chain-length effect.
WARNING: failure rate varies strongly across length bands:
    len  8-13  n=442    fail rate 0.034
    len 13-15  n=442    fail rate 0.052
    len 15-15  n=442    fail rate 0.319
    len 15-25  n=445    fail rate 0.119
Length carries much of the signal even though no single value dominates.

Any feature correlated with length may be acting as a cohort indicator
rather than a chemical signal. Re-checking within length == 15 (n=1036):

  FEATURE            AUC all AUC in-stratum
  --------------------------------------
  length              0.6391    0.5000
  janin_mean          0.7336    0.7398
  kd_mean             0.7169    0.7270
  h_stretch           0.6057    0.5811
  max_kd_window       0.7152    0.6965
```

**This is the single most useful thing the tool does.** Length looks like the strongest
feature at AUC 0.639 and carries no information at all within a homogeneous cohort — it was
acting as an indicator for a sub-library. Mean hydrophobicity holds up, slightly higher
in-stratum. A feature whose AUC collapses was riding the cohort; one that holds is measuring
something real.

The check fires on two different structures: one value dominating both rows and failures, and
a monotone gradient across length bands where no single value dominates.

### It says when a rule could not have been tested

```
RULE                       fires fail|fire  fail|not    lift power
agg.hydrophobic_window       608     0.238     0.075    3.19
agg.homopolymer_run            3     0.333     0.131    2.55 UNTESTED (exp. 0.4 failures)
side.cterm_cys                16     0.312     0.129    2.42 UNTESTED (exp. 2.1 failures)
side.arg_lactam              923     0.098     0.167    0.58
```

Four readings, all needed:

- `agg.hydrophobic_window` at **lift 3.19** is a real effect on this data.
- `agg.homopolymer_run` shows lift 2.55 but fires on **3 of 1771 rows** — it expects 0.4
  failures, so the number is counting noise. **Untested, not refuted.** The tool will not let
  you read it as a result, and the correct response is not to retune the threshold.
- `side.cterm_cys`, the Fmoc-specific rule, lands in the same category: lift 2.42, but on
  **16 rows** expecting 2.1 failures. The mechanism is well documented and the direction is
  right; this dataset still cannot test it. A rule added on mechanistic grounds does not
  acquire evidence by being added — so it ships labelled UNTESTED rather than quietly
  counted as a hit.
- `side.arg_lactam` at **lift 0.58** fires *more* often on successes. Arg is basic, basic
  residues ionise well in positive-mode ESI, and this label is MS-derived — so the "effect"
  is plausibly in the detector. The tool flags the inversion; diagnosing it is yours.

---

## What to try next

| Goal | Command |
|---|---|
| Check the rules still behave after an edit | `--selftest` |
| Screen a candidate set before synthesis | `scan_peptides.py peptides.fasta` |
| Find out which rules work on *your* assay | `--label-column <col>` |
| Feed another tool | `--format json` |
| See every option | `--help` |

If you have no labelled data, the documented fallback is to **run the scanner on the failure
cases a source itself names** — free validity checking against ground truth the author hands
you. That is how two defects in this rule set were found; see `references/validation.md`.
