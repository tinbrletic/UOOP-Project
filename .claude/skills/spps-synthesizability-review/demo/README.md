# Demo — five minutes, four modes plus the strategy filter

Every command below runs from the skill directory with no setup beyond Python 3.8+.
The outputs shown are **real output, trimmed for length** — not illustrations.

```bash
cd spps-synthesizability-review
```

**Prefer it paced and narrated?** `bash demo/run_demo.sh --pause` runs every mode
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
  agg.hydrophobic_window           7  ( 63.6%)  prior  60
  agg.anchor_zone                  5  ( 45.5%)  prior  60
  agg.no_disruptor_window          4  ( 36.4%)  prior  60
  agg.sheet_propensity_window      4  ( 36.4%)  prior  41
  agg.h_stretch                    4  ( 36.4%)  prior  80
  agg.pseudoproline_site           2  ( 18.2%)  prior  41
  agg.homopolymer_run              1  (  9.1%)  prior  80

CUMULATIVE YIELD  (length; distinct from aggregation)
  agg.length                       1  (  9.1%)  prior  60

PROCESS LIABILITIES  (discrete, each with a mitigation)
  side.diketopiperazine            7  ( 63.6%)  prior 100
  side.racemization                4  ( 36.4%)  prior  27
  stability.deamidation_cterm      3  ( 27.3%)  prior  14
  stability.deamidation            3  ( 27.3%)  prior   8
  side.arg_lactam                  3  ( 27.3%)  prior   1
  side.oxidation                   3  ( 27.3%)  prior   1
  side.aspartimide                 3  ( 27.3%)  prior  54
  side.pyroglutamate               3  ( 27.3%)  prior  80
  side.cterm_cys                   1  (  9.1%)  prior  80

  prior = impact prior, 1-100 (consequence rank x severity ceiling, rescaled).
  Mechanistic and citable, NOT a measured effect size. It ranks
  outcome at AUC 0.690 on 1771 labelled peptides against 0.598 for
  the severity tiers alone -- but below 0.706 for weights derived
  from a labelled set. Use --derive-weights to measure yours.
```

Per-sequence output names positions and mechanisms, worst first — and **every finding carries
the source it came from**, so a reviewer can check the claim without opening the catalogue:

```
QLLLLVDGKP   (len 10, h_stretch 5, Janin -0.050)
  [CRITICAL] Aliphatic-hydrophobic run of 5 (I/L/M/V) at position 2. Strong on-resin
             aggregation risk; expect incomplete couplings through this region.
             src: catalogue 1.1 | HW-E22a p24 mechanism only; run detector textbook
  [CRITICAL] Asp-G at position 7 (sensitivity +++++). Cumulative piperidine exposure
             moderate: this Asp sits through ~3 further Fmoc-removal cycles out of 9.
             src: catalogue 1.2 | GPT p70 - base route piperidine, acid route HF/TFMSA
  [HIGH    ] Hydrophobic 5-residue window (mean Kyte-Doolittle 3.88) at position 2:
             LLLLV
             src: catalogue 1.1 | HW-E22a p24 mechanism only; window detector textbook
  [HIGH    ] Collapse zone (residues 8-10 from the C-terminal anchor, "QL") is 50%
             hydrophobic/beta-branched with no Gly or Pro. This is the window the
             literature reports aggregation onset in; position is measured from the
             resin, not globally.
             src: catalogue 1.1 | HW-E22a p726 "8-10 residues out"; HW-E22b p66 "rarely
             after 25"
  [HIGH    ] N-terminal Gln. Cyclises to pyroglutamate, capping the chain.
             src: catalogue 1.5 | GPT p65
  [HIGH    ] Pro at C-terminal position 10. DKP cyclisation cleaves the chain off the
             resin - a loss, not an impurity. Occurs in both strategies but "much more
             severe in Fmoc chemistry" (HW-E22a p728-729), where it runs inside the
             deprotection step itself. Use 2-chlorotrityl resin; see catalogue 1.3 for
             alternatives.
             src: catalogue 1.3 | HW-E22a p728-729; GPT p63 - C-terminal dipeptide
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

### Where every rule came from, and how strong that is

A finding a reviewer cannot check is an assertion, so the whole provenance table is one
command:

```bash
python3 scripts/scan_peptides.py --list-sources
```

```
PAGE-LEVEL CITATION  (12)
  agg.anchor_zone              catalogue 1.1
                                 HW-E22a p726 "8-10 residues out"; HW-E22b p66 "rarely
                                 after 25"
  agg.beta_branched_run        catalogue 1.1
...
SOURCE TYPE ONLY, NO PAGE  (7)
  agg.length                   catalogue 1.1
                                 textbook - multiplicative stepwise yield, NOT
...
MAKES NO CHEMISTRY CLAIM  (2)
  seq.empty                    -
                                 input validation - makes no chemistry claim
```

The grouping is the useful part, and it is deliberately unflattering:

| Group | Rules | What a reviewer can do |
|---|---|---|
| Page-level citation | **12** | Open the page and check the claim |
| Source *type* only, no page | **7** | Nothing — and the tool says so rather than inventing a page |
| Makes no chemistry claim | **2** | Input validation; nothing to check |

Two conventions make this honest rather than decorative:

- **`vendor` and `textbook` are admissions, not citations.** Seven rules have no page behind
  them. An admitted `vendor` is more useful to a reviewer than a page invented to look
  rigorous, which is unfalsifiable *and* wrong.
- **"mechanism only" marks the gap between a mechanism and its detector.** `HW-E22a p24`
  establishes β-sheet association and inaccessible N-termini verbatim. It names **no run
  lengths and no window sizes.** So the three rules that operationalise it are cited as
  "mechanism only; detector textbook". Citing p24 for "hydrophobic run of 5" would be the
  Grade-E move this skill exists to catch — and Round 4 of validation found exactly one such
  claim already in the catalogue, which is now marked `[uncited]`.

`scripts/test_scan.py` fails if any rule loses its source, if a rule falls back to the
`UNSOURCED` default, or if the catalogue's copy of this table stops matching the code.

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

Any table with a sequence column and an outcome column works. Every output block in sections
3 and 4 below comes from one dataset: 1771 peptides labelled by MS1 crude purity. The command
lines show the generic form, so the real column name (`target_col`) appears in the output
rather than the placeholder (`outcome`). To reproduce any of them from this directory,
substitute `../../../data/raw/peptide_baza.csv` for `mydata.csv` and `target_col` for
`outcome`; `scripts/verify_docs.py` does exactly that and fails if a documented line has
drifted from live output.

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

## 4. Weight the rules — not all factors matter equally

Treating every finding as an equal is wrong. Answering it with one invented number is also
wrong. The tool splits it into two questions with different evidence.

### Consequence — mechanistic, cited, needs no data

Shown in every scan, labelled or not -- no dataset involved:

```bash
python3 scripts/scan_peptides.py demo/example.fasta
```

```
WORST CONSEQUENCE IF IT HAPPENS  (HIGH and above; mechanism, not measured impact)
  LOSS            2  chain cleaved off the resin - no product
  CAP             1  chain capped irreversibly - cannot grow further
  ASSEMBLY        5  incomplete coupling / deletion sequences
  PURITY          1  by-product alongside the target

  1 more sequence(s) fire only BELOW HIGH. Not counted above:
    would be CAP           1
```

This is the ordering the catalogue already implied: DKP removes the chain from the resin
entirely, pyroglutamate caps it permanently, aggregation costs yield and purity. It is
ordinal, it cites pages, and it needs no dataset.

**Note the severity gate, which was added because the first version was wrong.** A
consequence class says how bad the outcome is *if* the mechanism fires — it carries no
confidence of its own. Rolled up over every finding regardless of severity, one LOW-severity
pyroglutamate hit promoted `EEKKEEKKEEKK`, a deliberately benign control, to `CAP`; and 5 of
7 `LOSS` findings were MEDIUM — a tier measured at **0.78× base rate** on real data. So the
headline said `LOSS 7` on the strength of mostly-weak evidence. The roll-up is now gated on
the same floor as the listing, and sequences that fire only below it are counted separately
rather than silently promoted or silently dropped. `--min-severity LOW` brings them back in.

In JSON, `worst_consequence` respects the floor, `worst_consequence_any_severity` is the
ungated value for a consumer that wants it, and `consequence_severity_floor` records which
floor was applied.

### Impact prior — one number, 1 to 100, computed rather than chosen

A six-level class is correct but awkward to sort by, and most people arrive with **no labelled
data**. Every scan therefore prints a 1–100 `prior` next to each rule:

```bash
python3 scripts/scan_peptides.py demo/example.fasta
```

```
PROCESS LIABILITIES  (discrete, each with a mitigation)
  side.diketopiperazine            7  ( 63.6%)  prior 100
  side.racemization                4  ( 36.4%)  prior  27
  stability.deamidation_cterm      3  ( 27.3%)  prior  14
  stability.deamidation            3  ( 27.3%)  prior   8
  side.arg_lactam                  3  ( 27.3%)  prior   1
  side.oxidation                   3  ( 27.3%)  prior   1
  side.aspartimide                 3  ( 27.3%)  prior  54
  side.pyroglutamate               3  ( 27.3%)  prior  80
  side.cterm_cys                   1  (  9.1%)  prior  80
```

The number is `consequence rank × severity ceiling`, rescaled. **No per-factor constant was
chosen by hand or fitted to an outcome** — both inputs are classifications that already carry
page citations, and `scripts/test_scan.py` fails if the declared severity ceiling ever drifts
from what the rules actually emit, or if the catalogue's published table stops matching the
code.

It was tested against three controls built to beat it by accident:

| Ranker | AUC, all rows | AUC inside length == 15 |
|---|---|---|
| Worst severity tier — what it replaces | 0.5975 | — |
| **Impact prior** | **0.6896** | **0.6526** |
| Count control: every weight = 1 | 0.6516 | 0.6045 |
| Derived weights (use the labels) | 0.7057 | 0.6785 |

The count control is the one worth understanding. Any score that sums over fired rules can
succeed simply by counting how many fired — that alone reaches 0.6516. The prior beats
counting by **+0.038**, so the values carry information beyond sequence complexity. Reshuffling
the same nineteen values across the rules 2000 times, only **29 beat the real assignment
(p = 0.0145)**, so it is the ordering doing the work. And it holds inside the single-length
cohort that dropped chain length from 0.639 to 0.500, which is how you know it is not ranking
the sub-library.

It stays **below** the derived weights, and that is the point: a mechanistic prior beats
mechanism-assigned severity tiers by a lot, and still loses to measuring on your own data.

### Weight — derived from your labelled data, never shipped

```bash
python3 scripts/scan_peptides.py mydata.csv --label-column outcome --derive-weights w.json
```

```
  RULE                           weight  prior  consequence if it fires
  --------------------------------------------------------------------
  agg.hydrophobic_window           2.19     60  ASSEMBLY
  agg.no_disruptor_window          1.38     60  ASSEMBLY
  agg.sheet_propensity_window      1.33     41  ASSEMBLY
  agg.h_stretch                    1.16     80  ASSEMBLY
  agg.beta_branched_run            0.93     60  ASSEMBLY
  agg.pseudoproline_site           0.58     41  ASSEMBLY
  side.diketopiperazine            0.46    100  LOSS
  agg.anchor_zone                  0.39     60  ASSEMBLY
  side.aspartimide                 0.37     54  PURITY
  side.disulfide                   0.34     27  PURITY
  side.pyroglutamate               0.16     80  CAP
  side.oxidation                   0.15      1  STABILITY
  stability.deamidation_cterm      0.07     14  STABILITY

PRIOR vs MEASURED
--------------------------------------------------------------------------
  Spearman rho = +0.42 over 13 weighted rules.

  Largest disagreements, by percentile of prior vs of weight:
    side.pyroglutamate           prior  80  weight  0.16  prior too HIGH
    agg.sheet_propensity_window  prior  41  weight  1.33  prior too LOW
    agg.hydrophobic_window       prior  60  weight  2.19  prior too LOW
    side.diketopiperazine        prior 100  weight  0.46  prior too HIGH
  A prior that over-rates a rule is either a mechanism that does not
  reach this outcome measure, or a measurement that cannot see it. Check
  which before changing either number.
```

**Look at `side.diketopiperazine`.** Consequence `LOSS` — it cleaves the peptide off the resin
— yet it derives a weight *below six merely-`ASSEMBLY` rules*. That is not a contradiction to
smooth over; it is **survivorship**. This label is MS1 crude purity, and a peptide DKP
destroyed is **absent from the spectrum**, not present-but-impure. The assay cannot count the
chains it lost. A derived weight therefore systematically under-weights the worst consequence
classes, which is precisely why the two quantities are kept apart.

### It refuses to weight two kinds of rule, and says so

```
WITHHELD - fires MORE on successes, so a weight would be backwards:
  agg.length                     fires   58, lift 0.52
  side.arg_lactam                fires  923, lift 0.58
  side.racemization              fires  634, lift 0.91
  stability.deamidation          fires  145, lift 0.40
```

Clamped to zero, never negative. On an MS-derived label the usual cause is the **detector**:
basic residues ionise well in positive-mode ESI, so Arg-rich peptides measure as purer. A
negative weight would have the tool advise **adding arginine to improve a synthesis** — the
opposite of the chemistry, since Arg δ-lactam causes substoichiometric coupling and des-Arg
deletion peptides.

**The clamp costs accuracy and the number is stated:** trusting the inverted sign held out at
**0.7125** against **0.7057** clamped. Paying 0.007 AUC not to encode a detector artifact as
chemistry is a trade, not a free win, and you can disagree with it now that you can see it.

Rules with too few firing rows are withheld separately — `agg.homopolymer_run` on 3 rows,
`side.cterm_cys` on 16. **Untested, not refuted.**

### What the weighting is worth

```
  held-out AUC  0.7056  +-0.0018   (5-fold CV x 5 seeds)
  the thing it beats: severity tiers alone, AUC 0.5975
  gain over mechanism-assigned tiers: +0.1081
  held-out AUC within length == 15: 0.6785
```

Cross-validated, not fitted — a weight scored on the rows that produced it always flatters
itself. **+0.108 AUC over the severity tiers, and +0.093 inside a single-length cohort**, so
the gain is not the length sub-library again.

The tiers deserved replacing: on this data their ordering was not even monotone, with MEDIUM
at 0.78× base rate sitting *below* LOW at 0.90×. Severity is assigned from mechanism, so it
was never built to rank measured impact.

### The failure mode, visible in the demo file

```bash
python3 scripts/scan_peptides.py demo/example.fasta --weights w.json
```

```
  SEQUENCE                         score  gap  top contributors
  --------------------------------------------------------------------
  VQLLLLSIDYING                     7.56    !  agg.hydrophobic_window 2.19, agg.no_...
  AAAAAAAAAA                        3.57    !  agg.hydrophobic_window 2.19, agg.no_...
  VQAAIDYING                        0.92    !  side.diketopiperazine 0.46, agg.anch...
  EEKKEEKKEEKK                      0.16       side.pyroglutamate 0.16
  YGRKKRRQRRRC                      0.15  !!!  side.oxidation 0.15
  AGSGAGSGAK                        0.00       (nothing weighted)
```

Three of these are alarming until you read the `gap` column:

| Sequence | Score | What it actually is |
|---|---|---|
| `VQAAIDYING` | 0.92 | **ACP(65–74)**, the standard difficult-coupling benchmark |
| `YGRKKRRQRRRC` | 0.15 | C-terminal Cys, consequence `CAP`; its rule was withheld as untested |
| `AAAAAAAAAA` | 3.57 | **Decaalanine**; its own `agg.homopolymer_run` contributed **nothing** |

`gap` marks a rule that fired but **could not be weighted on this data**, one mark per rule,
with the rules named underneath. So these score low for want of evidence, not want of risk —
and the output says that in as many words:

```
  1 of 11 sequences score 0: no rule with a derived weight fired.
  That is not a clean bill of health. Check the consequence classes
  above and the gap marks.
```

**This is the part to show a skeptic.** A weighting scheme that quietly ranked decaalanine and
ACP(65–74) as low-risk would be worse than no weighting at all. The tool cannot avoid the gap
— the data genuinely cannot weight those rules — so it makes the gap impossible to miss.

Weights live in a JSON file carrying their own provenance: which dataset, which outcome
column, which failure value, the held-out AUC, and every withheld rule with its lift. They
belong to that dataset and that outcome definition. **Do not carry them to another assay
without re-deriving.**

---

## What to try next

| Goal | Command |
|---|---|
| Check the rules still behave after an edit | `--selftest` |
| Screen a candidate set before synthesis | `scan_peptides.py peptides.fasta` |
| Find out which rules work on *your* assay | `--label-column <col>` |
| Weight the rules by measured impact | `--label-column <col> --derive-weights w.json` |
| Rank candidates with those weights | `--weights w.json` |
| Feed another tool | `--format json` |
| See every option | `--help` |

If you have no labelled data, the documented fallback is to **run the scanner on the failure
cases a source itself names** — free validity checking against ground truth the author hands
you. That is how two defects in this rule set were found; see `references/validation.md`.
