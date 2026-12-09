# Catalogue of factors affecting peptide synthesis outcome

A lookup table for recognising a factor when a source names it — often obliquely, and rarely
with the same vocabulary twice. Organised by the four axes in SKILL.md.

Each entry gives the **mechanism**, the **vocabulary** sources use for it, and whether it is
**sequence-detectable** (computable before the peptide exists) or only observable after the
fact. `→ rule` names the corresponding check in `../scripts/scan_peptides.py` where one exists.

---

## Sources and how they are cited

Four sources are cited by location so a claim can be checked. Anything **not** carrying one of
these tags is marked `[uncited]` and should be treated as background knowledge of unverified
provenance — see "Uncited entries" below.

| Tag | Source | Citation form |
|---|---|---|
| **HW-E22a**, **HW-E22b**, **HW-E22c** | Houben-Weyl, *Methods in Organic Chemistry* Vol. E22a–c, *Synthesis of Peptides and Peptidomimetics*, Thieme 1999 | `HW-E22a p726` |
| **GPT** | Gyros Protein Technologies, *SPPS Tips For Success: A Guide to Better Peptide Synthesis* (vendor deck) | `GPT p70` |
| **Gutman-2022** | Gutman et al., *Predicting the Success of Fmoc-Based Peptide Synthesis*, ACS Omega 2022 | `Gutman-2022 p2` |
| **Tamás-2026** | Tamás, Alberts, Laino & Hartrampf, *Amino acid composition drives aggregation during peptide synthesis*, Nat. Chem. 18(4):677–685, 2026, doi:10.1038/s41557-026-02090-0 | by section name |

> ### ⚠ Page numbers are PDF pages, not printed pages
>
> Every `pN` above refers to the **page of the PDF file** as distributed, not the printed page
> number of the published volume. The two differ, substantially in the Houben-Weyl volumes. A
> reader cannot check a citation without knowing which is meant, so this is stated once here
> rather than repeated.
>
> Houben-Weyl pages were located in text extracted with `pdftotext`; the OCR reorders lines on
> two-column pages and joins adjacent words, so a quotation may not appear contiguously on the
> page. Each quotation below was confirmed by fixed-string search before use.
>
> Tamás-2026 was read as PubMed Central full text, which carries no page numbers, so it is
> cited by section (Main / Results / Conclusion / Methods / Experimental).

### Source *types*, for grading

`textbook` (reference works and monographs), `vendor` (manufacturers' handbooks and application
notes), `primary` (peer-reviewed studies). Most mechanism here is textbook-grade; most graded
motif tables are vendor-grade. Neither substitutes for a controlled experiment — see the
evidence ladder in SKILL.md.

### Uncited entries

**Most entries in this catalogue carry no page citation.** They are standard peptide-chemistry
knowledge, not traceable by the author of this file to a specific location in a source held
to hand. The absence of a citation IS the mark: if an entry carries no `HW-`, `GPT`, `Gutman-2022`
or `Tamás-2026` reference, treat it as orientation — usable for recognising a factor,
**not** quotable as established, and worth verifying against a primary source before they go
into anything that will be reviewed.

This is a deliberate choice. Attaching a plausible-looking reference to a claim whose source
has not been checked is worse than admitting the gap, because it defeats the reader's ability
to verify. Where a citation appears below, it was located in the text and confirmed.

### Provenance of every scanner rule

The scanner emits this with every finding, so a reviewer can check a claim without reading
this file end to end:

```bash
python3 scripts/scan_peptides.py <file>            # each finding carries its own src: line
python3 scripts/scan_peptides.py --list-sources    # the whole table, grouped by strength
```

The table below is the same data, and `scripts/test_scan.py` **fails if it stops matching the
code** — a hand-maintained provenance table that drifts from the rules is worse than none.

| Rule | Source strength | Where it came from | Catalogue |
|---|---|---|---|
| `agg.anchor_zone` | **page** | HW-E22a p726 "8-10 residues out"; HW-E22b p66 "rarely after 25" | 1.1 |
| `agg.beta_branched_run` | **page** | HW-E22a p24 mechanism only; steric argument textbook | 1.1 |
| `agg.h_stretch` | **page** | HW-E22a p24 mechanism only; run detector textbook | 1.1 |
| `agg.homopolymer_run` | **page** | HW-E22a p726 - decaalanine, the founding example | 1.1 |
| `agg.hydrophobic_window` | **page** | HW-E22a p24 mechanism only; window detector textbook | 1.1 |
| `agg.length` | `textbook` | textbook - multiplicative stepwise yield, NOT aggregation | 1.1 |
| `agg.no_disruptor_window` | `textbook` | textbook - Gly and Pro as the two beta-sheet disruptors | 1.1 |
| `agg.pseudoproline_site` | **page** | HW-E22a p24, p31; HW-E22b p64 | 1.1 |
| `agg.sheet_propensity_window` | `textbook` | textbook - Chou-Fasman beta-sheet propensity | 1.1 |
| `seq.empty` | — | input validation - makes no chemistry claim | — |
| `seq.nonstandard` | — | input validation - makes no chemistry claim | — |
| `side.arg_lactam` | **page** | GPT p66 - substoichiometric coupling, des-Arg deletion | 1.5 |
| `side.aspartimide` | **page** | GPT p70 - base route piperidine, acid route HF/TFMSA | 1.2 |
| `side.cterm_cys` | **page** | HW-E22a p748 and p751 - elimination and racemisation | 1.5 |
| `side.diketopiperazine` | **page** | HW-E22a p728-729; GPT p63 - C-terminal dipeptide | 1.3 |
| `side.disulfide` | `textbook` | textbook - orthogonal protection and a defined oxidation order | 1.5 |
| `side.oxidation` | `vendor` | vendor - Met/Trp/Cys drive scavenger choice | 1.5 |
| `side.pyroglutamate` | **page** | GPT p65 | 1.5 |
| `side.racemization` | **page** | GPT p57 oxazolone; HW-E22b p665, p668 measured propensity | 1.4 |
| `stability.deamidation` | `vendor` | vendor - Asn-Gly and Asn-Ser motif hotspots | 1.5 |
| `stability.deamidation_cterm` | `vendor` | vendor - positional; Asx within 3 of the C-terminus | 1.5 |

**Read the middle column first.** Twelve rules rest on a page that can be opened and checked.
Seven rest on a source *type* with no page behind it, and say so rather than carrying a page
invented to look rigorous. Two make no chemistry claim at all — they report that the input is
malformed.

**Two entries deserve their qualifier.** `HW-E22a p24` establishes the aggregation *mechanism*
verbatim — β-sheet association, inaccessible N-termini — and names **no run lengths and no
window sizes**. So the three rules that operationalise it are cited as "mechanism only;
detector textbook". Citing p24 for "hydrophobic run of 5" would be precisely the Grade-E move
this skill exists to catch, and Round 4 of validation found one such claim already in here.

---

## Which factors are Fmoc-specific?

This catalogue covers SPPS generally. Most of it applies whichever Nα-protection strategy you
use, but not all of it, and conflating them produces advice that is wrong for your chemistry.

The two strategies differ in **how the Nα group comes off each cycle**:

| | Nα removal, every cycle | Side chains | Final cleavage |
|---|---|---|---|
| **Fmoc/tBu** | **base** — 20% piperidine | tBu, Trt, Pbf, Boc | TFA |
| **Boc/Bzl** | **acid** — TFA | benzyl-based | HF, TFMSA |

### The honest finding: almost every *sequence* liability is strategy-independent

Classifying the catalogue against the Houben-Weyl chapter structure — **§4.3.2.1 is the
Boc/Bzl strategy (HW-E22a p729–739)** and **§4.3.2.2 is Fmoc/tBu (p740–754)** — gives a result
worth stating plainly:

> **What differs between the strategies is the mitigation and the magnitude, not whether the
> sequence is at risk.** Aggregation, hydrophobic and homopolymer runs, pyroglutamate, Arg
> δ-lactam, disulfide handling, oxidation and deamidation operate the same way in both. Only a
> handful of mechanisms actually *name* piperidine or TFA.

So a sequence flagged as difficult is difficult in either strategy. Treat the strategy axis as
determining **what you do about it**, not **whether to worry**.

### Fmoc-specific — the mechanism requires base-mediated Nα removal

| Factor | Why it is Fmoc-only | Source |
|---|---|---|
| **C-terminal Cys β-elimination** | "A reaction **specific to C-terminal esters of Cys**… base-catalyzed elimination… formation of dehydroalanine, which is followed by **nucleophilic addition of piperidine** to the alkene" | HW-E22a p748, §4.3.2.2.7.1 |
| **C-terminal Cys racemisation** | "promoted by **repetitive Fmoc removal**" — so it accumulates with cycle count, i.e. with chain length | HW-E22a p751, §4.3.2.2.7.5 |
| **Multiple addition (+1 insertion)** | "can occur when the acylation conditions are **basic enough to lead to premature Fmoc removal** during [coupling]" | HW-E22a p750, §4.3.2.2.7.4 |
| **Aspartimide, base route** | Driven by repeated **piperidine** exposure. Fmoc-specific in a second way: the chain is deprotected once per coupling, so an Asp installed early sits through every remaining cycle while one near the N-terminus sees almost none — a **positional** term with no acid-route equivalent | GPT p70 (bases: piperidine, DIEA, TEA) |
| **Deprotection-regime levers** | Piperidine/DMF gives an Fmoc-removal half-life of **under 6 seconds**; the chapter tabulates conditions by base, most reactive first. Less polar solvents slow it | HW-E22a p746, §4.3.2.2.4 "Fmoc Removal" |
| **Dibenzofulvene UV monitoring** | The released adduct forms a yellow anion read at **440 nm**; its disappearance marks completion. Dibenzofulvene *is* the Fmoc by-product, so the diagnostic cannot exist in Boc chemistry | HW-E22a p747 |
| **Asp PG alternatives** OMpe, OEpe, OPhp, OBno | Alternatives to OtBu, i.e. Fmoc-era side-chain protection | `vendor` |
| **Hmb/Dmb backbone protection, pseudoprolines** | Discussed as Fmoc tools; coupling onto Hmb is the Fmoc chapter's own caveat | HW-E22a p750; HW-E22b p64 |
| **Acid-labile resins** Wang, Rink amide, CTC, HMFS | TFA-cleavable, so compatible with base Nα removal | `textbook` |

### Fmoc-**aggravated** — same mechanism, worse in Fmoc

A three-way split (Fmoc / Boc / independent) is not quite enough, because the source grades
at least one shared mechanism explicitly:

> "The problem is **much more severe in Fmoc chemistry**, where secondary amines are used to
> deprotect the Fmoc group and cyclization-cleavage proceeds during the deprotection step."
> — HW-E22a p728–729, on **piperazine-2,5-dione (DKP)** formation

DKP happens in both strategies, so it is not Fmoc-specific and the scanner keeps it under
every setting. But in Fmoc chemistry the cleavage runs *during* each deprotection step, which
is why the mitigations are Fmoc-shaped: 2-chlorotrityl resin, 1% DBU in place of prolonged
piperidine, or adding residues 2 and 3 as a preformed dipeptide (p729).

Aspartimide sits across both tables for the same reason, and the distinction is worth keeping
straight. The **base route** above is genuinely Fmoc's, because it needs piperidine. But the
`side.aspartimide` **rule** fires on an Asp-Xaa motif, and that motif is at risk in Boc work
too by the acid route, so the rule is never withheld — only its magnitude and its fix change
with the strategy.

**This is the class to expect most often.** When a source grades a hazard by strategy it is
almost always grading *magnitude*, not existence. Record the grading; do not promote it into
an exclusivity claim.

### Boc-specific — and none of it is visible to a sequence scan

| Factor | Why it is Boc-only | Source |
|---|---|---|
| **Trifluoroacetylation** | "**In Boc/Bzl syntheses**, if TFA is used for deprotection and is not totally removed from the resin, it can be activated by diimide coupling agents and form a stable trifluoroacetylated chain which can grow no further." Quaternary ammonium groups formed on chloromethyl resins "bind TFA strongly and **may** be a cause of trifluoroacetylation" — the source hedges, so this catalogue does too. In Fmoc chemistry TFA appears only at final cleavage, after the chain is finished | HW-E22a p729, verbatim |
| **Aspartimide, acid route** | Driven by HF, TFMSA, 6N HCl — Boc/Bzl cleavage reagents | GPT p70 |
| **HF/TFMSA cleavage side reactions** | §4.3.5.1 "Cleavage after Boc/Bzl" runs from p814 and its procedures are HF, TfOH, TMSOTf, TMSBr, BBr₃. Fmoc/tBu has its own cleavage section, §4.3.5.2 from p822, which is TFA-based | HW-E22a p814–822 vs p822–824 |
| **HF-cleavable resins** MBHA, PAM | Require the Boc cleavage route | `textbook` |

**All four are process-level.** No sequence feature predicts them, so the scanner has no
Boc-exclusive rules and says so rather than inventing them.

### A provenance caveat on two entries

The **Kaiser/ninhydrin test** material cited at HW-E22a p736–737 sits inside §4.3.2.1 — the
**Boc chapter**. The test itself detects a free primary amine and works identically in Fmoc
work, so the false-negative caveat transfers; but the protocol as cited is Boc-chapter
material, and p738's DMF-purity section is likewise Boc-chapter. The claim sometimes made that
secondary-amine impurities in aged DMF cause *premature Fmoc removal* is **not** what p738
says — p738 requires DMF free of dimethylamine for *coupling*. Treat the premature-deprotection
version as `[uncited]`.

### Selecting a strategy

```bash
python3 scripts/scan_peptides.py <file> --chemistry fmoc    # withhold Boc-only rules
python3 scripts/scan_peptides.py <file> --chemistry boc     # withhold Fmoc-only rules
python3 scripts/scan_peptides.py <file>                     # 'any' (default): everything
```

The filter **reports what it withheld** rather than silently narrowing the output, and under
`--chemistry boc` it names the four process-level Boc hazards above, since no rule covers them.

Default is `any` deliberately: a withheld rule you did not ask about is worse than a tagged
superset. Entries below are **unmarked when strategy-independent** — the same convention as
citations, where the exception carries the mark.

---

## Not all factors weigh the same — but weight is two questions, not one

Treating every finding as equally important is wrong. So is answering it with one number.
"How much does this factor matter?" is really two questions with different answers, different
evidence, and different failure modes:

| | Question | Where it comes from | Can it be wrong? |
|---|---|---|---|
| **Consequence** | If this mechanism fires, how bad is the outcome? | Cited mechanism | Only if the mechanism is misread |
| **Weight** | On *your* data and *your* outcome measure, how much does it move the label? | Derived from labelled data | Constantly — see below |

Collapsing them loses information in both directions, and the catalogue keeps them apart.

Between them sits a third quantity, the **impact prior**, which exists because the first two
do not cover the common case: you want a single number to sort by, and you have no labelled
data. It is **computed from the consequence class**, not invented, and it is never an effect
size. It is described in its own section below.

### Consequence classes — ordinal, mechanistic, no data needed

| Class | Meaning | Rules | Source |
|---|---|---|---|
| **LOSS** | The chain is cleaved off the resin. **No product at all** | `side.diketopiperazine` | HW-E22a p728–729 |
| **CAP** | The chain is capped irreversibly and "can grow no further" | `side.pyroglutamate`, `side.cterm_cys` | HW-E22a p729, p748 |
| **ASSEMBLY** | Incomplete coupling and deletion sequences; less product, and the by-products are near-isobaric | the `agg.*` family, `side.arg_lactam` | HW-E22a p726, p749; GPT p66 |
| **PURITY** | A by-product forms **alongside** the target; the target is still there | `side.aspartimide`, `side.racemization`, `side.disulfide` | GPT p70, p57 |
| **STABILITY** | Post-synthesis degradation, not a synthesis failure | `stability.deamidation*`, `side.oxidation` | `vendor` |
| **ARTIFACT** | The input or the measurement is suspect — **not** a damage level | `seq.nonstandard`, `seq.empty` | — |

This is the ordering §1.7 already implies: *"DKP cleaves the peptide from the resin, and
pyroglutamate and trifluoroacetylation cap it permanently — those are chain-destroying, not
purity-reducing."* The classes make that machine-readable.

### The impact prior — 1 to 100, computed, and not an effect size

A six-level ordinal class is correct but hard to sort by, and most people meet this catalogue
with **no labelled data at all**. The impact prior is a 1–100 number for that case. Two things
about it matter more than its value:

> **It is computed, not chosen.** Every number in the table below comes out of one published
> formula applied to two inputs that are already in this catalogue and already cited:
>
> ```
> impact prior  =  consequence rank  ×  severity ceiling,  rescaled to 1–100
> ```
>
> where **consequence rank** is the class above (LOSS 5 … STABILITY 1, ARTIFACT 0) and
> **severity ceiling** is the worst severity that rule is capable of emitting. Nothing is
> fitted to an outcome. No per-factor constant was picked by hand. Change a consequence class
> or a rule's severity and the prior moves with it — and `scripts/test_scan.py` fails if the
> declared ceiling and the rule's actual behaviour ever drift apart.

> **It is a prior, so it is the thing that is wrong.** It is not a probability, not a
> calibrated effect size, and not a substitute for measuring. Where a derived weight exists,
> the scan prints both, and where they disagree the prior is the side to doubt first.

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

`seq.nonstandard` ("unreadable residue letter") and `seq.empty` ("no sequence given") carry
**no prior**: they report that the *input* is suspect, which is not a point on the damage scale.

> The **"What it detects"** column is a plain-language label, not a definition. Each one
> paraphrases the message the rule itself emits; the rule's own text and its catalogue
> section below remain the definition. The labels live in `RULE_PLAIN_NAME` in
> `scripts/scan_peptides.py`, and `scripts/test_scan.py` fails if this table and that
> mapping disagree — so the column cannot drift from the code either.

**Does it work?** It was tested the same way everything else here was — on the 1771-peptide
set, against the thing it replaces and against controls designed to make it look good by
accident.

| Ranker | AUC, all rows | AUC inside length == 15 |
|---|---|---|
| Worst severity tier — what the prior replaces | 0.5975 | — |
| **Impact prior** | **0.6896** | **0.6526** |
| Count control: every weight set to 1 | 0.6516 | 0.6045 |
| Weights derived from the labels | 0.7057 | 0.6785 |

Four things that had to hold, and did:

1. **It beats what it replaces** by +0.092 AUC, using nothing but citable mechanism.
2. **It beats the count control** by +0.038. Scores that sum over fired rules can succeed just
   by counting how many fired; this does better than counting, so the values carry information.
3. **The ordering is what works, not the range.** Reshuffling the same nineteen 1–100 values
   across the rules 2000 times, only **29 shuffles matched or beat the real assignment
   (p = 0.0145)**. Adjusted for the three formulas tried, p ≈ 0.044.
4. **It survives the cohort check that destroyed chain length.** Length scores 0.639 overall
   and **0.500** inside the single length that holds 87% of the failures. The prior holds at
   0.6526 there, against the count control's 0.6045 in the same stratum — so it is ranking
   chemistry, not the sub-library.

And it stays **below** the derived weights (0.7057), which is the result that keeps the three
quantities honest: a mechanistic prior is worth a lot more than mechanism-assigned severity
tiers, and still less than measuring on your own data.

**One candidate was dropped.** Multiplying by "does the catalogue document a mitigation?"
scored *worse* (0.6849). It was also the only input that was my judgement rather than
something a source states, so it fails on both counts and is not in the formula.

**Where the prior is wrong on this dataset**, as the scan itself reports — Spearman ρ = **+0.42**
between prior and derived weight over the 13 weighted rules:

| Rule | Prior | Derived weight | Verdict |
|---|---|---|---|
| `side.pyroglutamate` | 80 | 0.16 | prior too HIGH |
| `agg.sheet_propensity_window` | 41 | 1.33 | prior too LOW |
| `agg.hydrophobic_window` | 60 | 2.19 | prior too LOW |
| `side.diketopiperazine` | 100 | 0.46 | prior too HIGH |

Both "too HIGH" rows are `LOSS`/`CAP` class — the survivorship effect in the next section,
visible as a number. That is the prior working as intended: it disagrees with the data in the
direction the mechanism predicts it must.

### Why a measured weight cannot replace this: survivorship

> **A crude-purity or MS-abundance label cannot see a chain that was never completed.** A
> peptide cleaved off the resin by DKP, or capped by pyroglutamate, is **absent from the
> spectrum** — not present-but-impure. So an empirically derived weight systematically
> **under-weights exactly the worst consequence classes.**

This is measurable, not hypothetical. On a 1771-peptide set labelled by MS1 crude purity,
`side.diketopiperazine` — the one `LOSS`-class rule — derived a weight of **0.46**, below six
aggregation rules whose consequence is only `ASSEMBLY`. Read naively that says chain loss
matters less than a hydrophobic window. What it actually says is that the assay cannot count
the peptides DKP destroyed.

So: **never let a derived weight be the only thing ranking a sequence.** The consequence class
is the check on it.

### Weights — derived from your data, never shipped

No weights are hardcoded anywhere in this skill, and none ever will be. A weight is a property
of a dataset *and* its outcome definition, so a number baked into a tool is a number that is
wrong for everyone else's assay.

```bash
# derive them from labelled outcomes, and find out what they are worth
python3 scripts/scan_peptides.py mydata.csv --label-column outcome \
        --derive-weights weights.json

# then rank with them
python3 scripts/scan_peptides.py candidates.fasta --weights weights.json
```

Weight = `lift - 1`, and derivation **refuses** in two cases, both of which it reports rather
than hides:

1. **Too few firing rows** (expected failures under 5). The lift is counting noise. On the set
   above this withheld `agg.homopolymer_run` (3 rows) and `side.cterm_cys` (16 rows) —
   **untested, not refuted.**
2. **Lift below 1.0**, i.e. the rule fires *more* on successes. Clamped to zero, never
   negative. On an MS-derived label the usual cause is the **detector**: basic residues ionise
   well in positive-mode ESI, so Arg-rich peptides measure as purer. `side.arg_lactam` came
   out at lift **0.58** on 923 rows. A negative weight would make the tool advise **adding
   arginine to improve a synthesis**, which is backwards — Arg δ-lactam causes
   substoichiometric coupling and des-Arg deletion peptides (GPT p66).

Refusal 2 costs accuracy, and the honest figure is: trusting the inverted sign scored
**0.7125** held-out against **0.7057** clamped. Paying 0.007 AUC to avoid encoding a detector
artifact as chemistry is the right trade, but it *is* a trade, and anyone is free to disagree
once they can see the number.

### What the weighting is worth, measured

5-fold cross-validation × 10 seeds, weights derived on training folds only:

| ranker | held-out AUC | within length == 15 |
|---|---|---|
| severity tier alone (mechanism-assigned) | 0.5975 | 0.5854 |
| count of rules fired | 0.6516 | 0.6045 |
| **sum of weights (what the tool does)** | **0.7057 ± 0.0018** | **0.6785 ± 0.0020** |
| max of weights | 0.6814 | 0.6637 |

Three things follow:

- **Weighting is a real improvement** over the severity tiers, +0.108 AUC, and it **survives
  the cohort confound** (+0.093 in-stratum). It is not riding the length sub-library.
- **The severity tiers were genuinely bad at ranking risk.** They are assigned from mechanism,
  and on this data the ordering is not even monotone — MEDIUM sat at 0.78× base rate, *below*
  LOW at 0.90×. That is the evidence for doing this at all.
- **Summing beats taking the maximum**, which answers the obvious objection empirically. The
  `agg.*` rules do overlap, so summing them should double-count one mechanism — but only 1 of
  171 rule pairs exceeded |φ| = 0.5, none exceeded 0.7, and 167 were below 0.3. The
  double-counting is not severe enough to hurt on this data. Re-check on yours.

### The failure mode to watch

A sequence whose liabilities are all in the withheld set scores **low for want of evidence,
not for want of risk.** Three of the eleven demo sequences show it:

| Sequence | Score | What it actually is |
|---|---|---|
| `VQAAIDYING` | 0.92 | **ACP(65–74)** — the standard difficult-coupling benchmark |
| `YGRKKRRQRRRC` | 0.15 | C-terminal Cys, consequence `CAP`; its rule was withheld as untested |
| `AAAAAAAAAA` | 3.57 | **Decaalanine**, the canonical difficult sequence; its own `agg.homopolymer_run` contributed **nothing** |

The tool marks these with a `gap` column and names the unweighted rules that fired, so a low
score cannot quietly pass for a safe sequence. **A score of zero is not a clean bill of
health**, and the output says so.

---

## Axis 1 — Sequence-intrinsic factors

> ### 1.0 The protected residue, not the residue, is the unit
>
> Twelve of the twenty residues carry a side-chain protecting group during synthesis, so the
> entity whose behaviour you are reasoning about is **not the free amino acid**. Two
> consequences, both easy to get wrong:
>
> **A protecting group can invert a residue's character.** `Ser(tBu)` and `Thr(tBu)` are
> polar residues wearing a *tert*-butyl ether, and they have been reported as among the
> strongest aggregation promoters — behaving aliphatically, because the tBu group is what the
> neighbouring chain actually encounters. Reasoning from "Ser is polar, therefore solubilising"
> gets this backwards. Any composition or hydrophobicity feature computed on unprotected
> residues is computing the wrong molecule.
>
> **SPPS is not physiological folding, so native-peptide intuitions can reverse.** In water,
> aromatic side chains *promote* β-sheet aggregation. On resin in DMF, Phe and Tyr(tBu) have
> been reported to *reduce* it, plausibly by increasing inter-chain spacing. Arg(Pbf) likewise.
> Treat aggregation propensities imported from the protein-folding literature as hypotheses
> about SPPS, not as facts.
>
> **Grade C, and the caveats matter.** The per-residue ranking behind this comes from SHAP
> values on a model about nine points above its majority-class baseline, in a dataset where
> reagent equivalents are a deterministic function of residue identity (so residue and
> residue-specific protocol are not separable), and where His and Cys deprotection peaks were
> excised from the label before the ranking was computed — which biases exactly those two
> residues toward "non-aggregating", where they duly appear. The **principle** is sound and
> mechanistically well-motivated. The **ordering** is a hypothesis. Do not quote individual
> residue propensities as measured values, and treat His(Trt), Cys(Trt) and Gln(Trt) as
> uninterpretable in any direction.
>
> Source: Tamás et al., *Nat. Chem.* 2026, doi:10.1038/s41557-026-02090-0 (`primary`).

### 1.1 On-resin aggregation ("difficult sequences") — the dominant mechanism

**Mechanism.** As the protected chain grows, sequence-dependent poor solvation drives
intermolecular association into β-sheet-like structures. In these aggregates the reactive
N-termini become inaccessible, so deprotection and coupling cannot go to completion. This is
a *solvation* failure, not a reactivity failure — which is why the remedies are mostly about
disrupting the structure rather than activating harder.

> **HW-E22a p24**, §1.2.1.3 "Difficult Sequences", verbatim: "the most serious potential
> problem facing both synthesis in solution and on solid support is the sequence-dependent
> poor solubility or solvation of the protected peptides, which prevents reactions from
> proceeding to completion. In solution and on resin, this phenomenon, described as
> **difficult sequences**, derives from the intermolecular association of the protected
> peptide derivatives into β-sheet-like structures... In these aggregates the N-termini
> become inaccessible for further chemistry."
>
> Remedies listed there: solvent composition changes ("magic mixtures"), chaotropic salts,
> higher temperature, solubilising protecting groups, backbone amide protection, and
> pseudoprolines. (`textbook`)

**Vocabulary.** "difficult sequence", "difficult coupling", "aggregation", "β-sheet
formation", "poor solvation", "incomplete coupling", "chain association", "onset of
aggregation", sometimes "sequence-dependent synthesis failure".

**Sequence-detectable signals:**

Aggregation needs **two** things together: a backbone free to adopt regular extended
structure, **and** poor solvation. Either alone is insufficient — which is why a
disruptor-free run of charged residues does not aggregate, and why the hydrophobic-run
signal alone misses the canonical case.

| Signal | Note | → rule |
|---|---|---|
| Runs of consecutive aliphatic-hydrophobic residues (I, L, M, V) | The classic indicator, but **not a closed list** — see the poly-Ala note below. Run length, not total count. | `agg.h_stretch` |
| Localised hydrophobicity over a sliding window | Better than a whole-sequence mean, because it preserves position | `agg.hydrophobic_window` |
| Runs of β-branched residues (I, V, T) | Steric hindrance compounds the solvation problem | `agg.beta_branched_run` |
| **Homopolymer runs** | Maximal backbone regularity, no disruption. Catches poly-Ala, which the I/L/M/V rule scores zero. | `agg.homopolymer_run` |
| **Stretches containing no Gly or Pro** | Gly and Pro are the two β-sheet disruptors: Pro cannot donate a backbone NH and is conformationally restricted, Gly is entropically costly to order. Gate on charge density — a charged disruptor-free stretch is soluble. | `agg.no_disruptor_window` |
| **β-sheet propensity over a window** | Independent of hydrophobicity; the two **dissociate** for Ala, Thr and Gln | `agg.sheet_propensity_window` |
| **Hydrophobic/β-branched content 8–25 residues from the C-terminal anchor** | The reported collapse window. **Anchored, not translation-invariant** — see below. | `agg.anchor_zone` |
| Chain length | **This is cumulative-yield risk, not aggregation risk.** Kept as a separate rule for that reason. Length also frequently acts as a cohort proxy in real datasets — stratify before believing it. | `agg.length` (category `YIELD`) |

> **The poly-Ala correction.** The founding example of a difficult sequence in the primary
> reference literature is **decaalanine** (HW-E22a p726), which failed on standard polystyrene with
> β-structure, severe resin shrinkage, and NMR line-broadening as physical evidence. Alanine
> is in none of the hydrophobic sets, and its own β-sheet propensity is *low*
> (Chou-Fasman P<sub>β</sub> ≈ 0.83). It aggregates because a homopolymer of a small,
> unhindered residue gives maximal backbone regularity with no disruptor and no steric
> relief. **Any rule set built only on hydrophobic-residue identity misses the textbook case
> by construction.** Encode regularity as well as hydrophobicity.

> ### Open question: does composition outweigh sequence order?
>
> This catalogue and SKILL.md both argue that **position beats composition** — that means and
> totals discard the information that drives aggregation. **A 2026 primary paper reports the
> opposite**, and it did the experiment rather than asserting it. Record this as unsettled,
> not as settled either way.
>
> **For composition** (Tamás et al., *Nat. Chem.* 2026, doi:10.1038/s41557-026-02090-0).
> Training on shuffled sequences gave accuracy indistinguishable from the real order
> (58.0 ± 3.5% vs 57.7 ± 3.3%), a 20-dimensional composition vector matched everything up to
> a 650M-parameter protein language model (59.5 ± 1.9%), and — the real evidence —
> **40 peptides were synthesised**: 8 parents × 5 shuffles, holding composition fixed while
> randomising order. 33 of 40 kept their parent's class.
>
> **Against, or at least narrowing it:**
>
> - **The aggregate hides an asymmetry.** 19/20 aggregating shuffles stayed aggregating (95%);
>   only 14/20 non-aggregating ones stayed non-aggregating (70%). Shuffling at fixed
>   composition *created* aggregation 30% of the time. That is an order effect of practical
>   size. Composition looks like a near-necessary condition that order can trigger.
> - **No replicate syntheses.** Without re-making an unshuffled peptide, the 17.5% overall
>   flip rate cannot be separated from the label's own run-to-run noise — and the duplicate
>   syntheses that would have measured it were filtered out of the dataset.
> - **The effect size is ~9 points.** 59.5% against a majority-class baseline of 50.1% that
>   the paper never states. Label noise predicts exactly the observed signature: a
>   model-independent plateau *and* shuffle-insensitivity. The paper names this alternative
>   explanation and does not exclude it.
> - **Shuffling cannot detect the order effects at issue here.** Its power scales with sequence
>   complexity and is *identically zero* for low-complexity sequences — shuffling a homopolymer
>   returns the same string. Decaalanine and the whole backbone-regularity mechanism above are
>   invisible to that design by construction.
> - **The paper's own dipeptide result is an order effect.** It reports Gly-Ser and Leu-Leu as
>   the top aggregation-promoting pairs. A composition vector cannot see Leu-Leu.
>
> **How to hold both.** The defensible reading is that **composition carries more of the signal
> than the field assumed, and order carries less — but not zero**, within one narrow scope: 5–20
> residue prefixes, canonical residues, 90 °C flow SPPS on a PEG resin, one protecting-group
> scheme. Keep the positional features; stop assuming they dominate; and when a source claims
> either side, check whether its experiment *could* have detected the other.
>
> **Testable disagreements, if you want to settle it.** On the composition account Ala, Gly and
> Met come out near-neutral. This catalogue predicts poly-Ala is a catastrophic difficult
> sequence (decaalanine), Gly is a β-sheet *disruptor* (while the paper's own motif result makes
> Gly-Ser the top promoter — three incompatible treatments of one residue), and Met belongs in
> the aliphatic set with I/L/V. Those are the first experiments to run.

> **Position is anchored, not relative.** The literature reports aggregation onset as a
> *window measured from the resin*, and **sources disagree on where it is**:
>
> | Reported window | Source |
> |---|---|
> | "the zone about 8-10 residues out from the resin" (HW-E22a p726); "will rarely collapse after 25 residues" (HW-E22b p66) | Houben-Weyl (`textbook`) |
> | "within 5-15 amino acids from the anchoring point" | Tamás-2026, Main (`primary`, citing earlier work) |
> | positions 2-12 (the window their mitigation tool actually searches) | Tamás-2026, Results §4 — unjustified |
>
> The implementation uses 8–25 as a deliberately wide span. **Treat the exact bounds as
> unsettled** and report which source a positional claim came from. The agreement that matters
> is on the shape, not the numbers: **aggregation risk is non-monotone in chain length** — it
> rises into a window and then falls. Sliding windows, run lengths and motif presence are all
> translation-invariant and cannot express this. Index from the C-terminus.
>
> A flat "longer is riskier" rule conflates two different mechanisms — aggregation
> (non-monotone, windowed) and cumulative stepwise yield loss (monotone, multiplicative).
> Keep them apart.
>
> **Watch for a source that asserts a window and then uses a position-blind representation.**
> A normalised composition vector is explicitly length- and position-independent; a paper that
> builds one and then restricts its recommendations to positions 2–12 is relying on a premise
> its own model cannot express.

**Hydrophobicity scales.** Sources use Janin, Kyte-Doolittle, Rose, Eisenberg, Engelman GES,
Hopp-Woods, Cornette and others. They correlate strongly; a result that holds on one usually
holds on several. If a source reports only one scale and a striking result, check whether it
is scale-specific — that would be a red flag. Note the pinned `peptides==0.5.0` library has
no Cornette scale at all, so a Cornette column computed with it is not a Cornette column.

> **A hydrophobicity scale is not an aggregation scale, and the difference bites at the
> aromatics.** Every scale above rates Phe, Trp and Tyr strongly hydrophobic, so a windowed
> hydrophobicity feature penalises them. But those scales measure partitioning in *water*,
> and SPPS happens in DMF on a polymer with the side chains protected (§1.0). Phe and
> Tyr(tBu) have been reported to **reduce** on-resin aggregation, plausibly by increasing
> inter-chain spacing — the opposite of their behaviour in native peptides.
>
> The aliphatic set (I, L, M, V) is **not** in conflict: it is promoting on both accounts.
> So where a source disagrees with a hydrophobicity-window feature specifically about
> aromatics, the source may well be right and the feature wrong, because the feature is
> importing a physiological measurement into a non-physiological phase. Grade C, and worth
> taking seriously rather than scoring the source down for it.

**Mitigations a source may describe** — their presence tells you the author expected
aggregation. **Every one has a cost, and the cost is the part a reviewer needs**, because
the common failure is an author who applied a mitigation and silently paid its price
somewhere else.

| Mitigation | Cost / caveat |
|---|---|
| Solvent change, "magic mixtures" | Changes racemization and aspartimide rates at the same time; a solvent swap is never a single-variable change |
| Chaotropic salts (NaClO₄ > KSCN) — HW-E22a p727 | **Contested.** Presented as the remedy in some chapters and as "a minor effect" versus heating in others — note that these are often measured on *different steps* (coupling vs Fmoc removal), which may dissolve the conflict |
| Elevated temperature (~60 °C) | Raises racemization, aspartimide and Arg δ-lactam. Benefit against aggregation is **explicitly uncertain** in the source literature, hedged and asserted within the same chapter |
| Backbone amide protection (Hmb, Dmb) | **Costs a coupling.** Acylating *onto* an Hmb-protected residue is prohibitively slow for β-branched Val/Ile/Thr — >24 h with repeat couplings, except Hmb-Gly (HW-E22b p64). Removal fails near easily protonated residues and near His. Introduction needs the Hmb hydroxyl protected or the activated carboxyl forms an intramolecular phenyl ester. So Hmb converts an aggregation problem into a steric coupling problem one position later |
| Pseudoproline dipeptides — HW-E22a p24, p31 | Only available at Ser, Thr or Cys positions; reverts to the native residue on cleavage, so it constrains where you can intervene, not whether |
| Lower resin loading | Throughput cost; reported ranges differ by an order of magnitude between contexts (<0.15 mmol/g, 0.04–0.3 mmol/g, ~0.05 mmol/g) |
| Fragment condensation / ligation | The C-terminal residue of an activated segment is classically limited to **Gly or Pro** to avoid epimerising the junction. Upside: segment-level deletions differ by a whole segment and are *easier* to purify than single-residue deletions |
| Capping (Ac₂O, acetylimidazole) | Does not improve yield — it converts deletions into truncations, which are easier to separate. A purification aid, not a synthesis fix |
| Extended coupling time / more equivalents | Usually the first lever reached for, but **see the caveats under Axis 2** — prolonged activation dehydrates Gln and Asn, and one interlaboratory study found no correlation between coupling time and correct product |

> **Pseudoprolines are derived from Ser, Thr and Cys — which makes those positions a
> liability AND the repair site at once.**
>
> An earlier version of this entry called a Ser/Thr/Cys near a hydrophobic run "an
> *opportunity*, not a liability". That was half right and the halves matter:
>
> - **Liability.** As `Ser(tBu)`/`Thr(tBu)` these are reported among the strongest aggregation
>   promoters, for the reason in §1.0 — the tBu ether behaves aliphatically.
> - **Opportunity.** They are the *only* positions where a pseudoproline dipeptide can be
>   installed, so they are where the problem can be fixed.
>
> The two are the same fact seen twice, and it is the most actionable thing in this catalogue:
> **rank the Ser/Thr/Cys positions by their contribution to the difficulty and substitute the
> top one.** A prospective demonstration of exactly this raised crude purity from 23% to 69%
> and from 17% to 75% on two peptides (n=2, and the rank-ordering claim is p≈0.08 — the effect
> is large, the *ranking* is suggestive).
>
> This is also why composition counts of polar residues often show no signal while the
> mechanism is real: position relative to the difficult region is what matters, and the
> residue's sign depends on whether you are asking about its protected form or its
> substitutability. → `agg.pseudoproline_site`, which fires on both counts

### 1.2 Aspartimide formation

**Mechanism.** Repeated base exposure (piperidine, each deprotection cycle) on Asp-containing
sequences promotes cyclisation to a succinimide, which then opens to a family of by-products
including the β-peptide and the epimer — reported as up to nine distinct species. Risk
depends strongly on the residue **following** Asp. Graded table below from GPT p70. (`vendor`, `primary`)

**Two routes, and only one is Fmoc's.** GPT p70 lists promoters of both: bases (piperidine,
DIEA, TEA) and acids (HF, TFMSA, 6N HCl, TFA). The **base route** `[Fmoc]` is driven by
repeated piperidine exposure, so it has a **positional** term — an Asp installed early sits
through every remaining deprotection cycle, one near the N-terminus through almost none. The
**acid route** `[Boc]` runs on the HF/TFMSA cleavage reagents and has no such gradient. The
motif is at risk either way; the mitigation differs.

**Vocabulary.** "aspartimide", "succinimide", "α/β-peptide", "piperidide", "[M+67]",
"base-mediated side reaction".

**Sequence-detectable.** Asp-Xaa dipeptide motif. Published graded sensitivity (`vendor`),
highest first: **Asp-Gly** ≫ Asp-Asn > Asp-Asp ≈ Asp-Ser ≈ Asp-Thr ≈ Asp-Cys > Asp-Ala ≈
Asp-Gln ≈ Asp-His (pH-dependent). → `side.aspartimide`

**Also modulated by** (process axis): base identity, temperature, solvent (DMSO > DMF ≫ THF >
DCM), microwave, and the Asp side-chain protecting group. Backbone protection and
pseudoprolines also suppress it.

**Protecting-group mitigations are era-dependent** — date them when reviewing older material:

| Era | Asp side-chain protection offered |
|---|---|
| Late-1990s reference literature | cyclohexyl (described as "especially" efficient), fluorenylmethyl, allyl esters |
| Current vendor literature | OMpe, OEpe, OPhp, OBno; OtBu as the standard and more susceptible option |

A reviewer of pre-2000 material will not find the modern esters, and their absence is not
evidence the authors ignored the problem.

**Graded tables are not universal either.** The nine-way Asp-Xaa ranking above comes from
vendor literature. The principal reference work has **no such table** — it names
Asp-Gly/Asp-Ser/Asp-His in one chapter and Asp-Asn/Asp-Gly/Asp-Gln/Asp-Ser in another,
ungraded, and puts Asp-Gln in its "especially susceptible" list where the vendor table puts
it near the bottom. Treat the grading as one source's ordering, not a constant.

**A quantitative figure to handle carefully.** "Up to 0.3% per deprotection cycle" for
Asp-Gly appears in the reference literature on a single citation and is not reproduced there.
Compounded over 25 deprotections that is ~7% cumulative — real, but an order of magnitude
short of the difficult-sequence failures described in the same chapter. Quote it as a single
unreplicated figure.

**Note on detectability by assay.** Several aspartimide by-products are isobaric or
near-isobaric with the target. Whether this liability appears in a dataset depends entirely
on whether the analytical method resolves them. Absence of signal is evidence about the
assay.

### 1.3 Diketopiperazine (DKP) formation

**Mechanism.** The free N-terminus of the resin-bound dipeptide attacks the C-terminal ester,
forming a six-membered ring and **cleaving the peptide off the resin** — an outright loss, not
an impurity. Occurs mainly during deprotection of the second residue. Accelerated when the
two residues can adopt a cis arrangement. (`vendor`, `textbook`; GPT p63)

**Graded by strategy, and this is the clearest such grading in the sources.** `[Fmoc-aggravated]`
— the mechanism exists in both strategies, but "the problem is **much more severe in Fmoc
chemistry**, where secondary amines are used to deprotect the Fmoc group and
cyclization-cleavage proceeds during the deprotection step" (HW-E22a p728–729). In Boc work it
is contained by keeping the neutralisation step brief and adding the carbodiimide before the
Boc amino acid; in Fmoc work the loss happens inside a step you cannot skip. Keep the rule
under every chemistry setting; read the severity as higher when the source is Fmoc.

**Vocabulary.** "diketopiperazine", "DKP", "2,5-diketopiperazine", "chain loss from resin",
"first-cycle loss".

**Sequence-detectable.** Risk motifs at the C-terminal dipeptide: **Pro at position 1 or 2
from the C-terminus**, N-methylated residues, alternating D/L configuration, and Gly in the
C-terminal dipeptide (GPT p63). → `side.diketopiperazine`

**Mitigations.** 2-chlorotrityl (CTC) resin when Pro is C-terminal (steric block); shorter
deprotection; HOBt or Oxyma added to the piperidine; carbodiimide coupling to avoid tertiary
base. Fmoc-specific options from HW-E22a p729: **1% DBU**, which removes Fmoc rapidly and
"does not catalyze piperazine-2,5-dione formation", and adding residues **2 and 3 as a
preformed dipeptide** so the vulnerable dipeptide stage never exists.

### 1.4 Racemization / epimerisation

**Mechanism.** Base-mediated activation can form an oxazolone intermediate at the activated
residue, which racemises. Worst with pre-activation, strong base and heat. (`vendor`,
`textbook`; GPT p57 names His, Cys and N-alkylated residues as most prone, via the
oxazolone mechanism)

**Vocabulary.** "racemization", "epimerization", "oxazolone", "D-isomer", "diastereomer",
"chiral purity".

**Sequence-detectable.** Two orderings are in circulation and they disagree. Prefer the
measured one.

**Measured (controlled kinetics, chiral HPLC half-lives, one variable at a time):**

| Propensity | Residues |
|---|---|
| **High** | **Ser, Cys, Asp** (HW-E22b p665, p668) |
| Moderate | Phe, Ala |
| Low | Val, Ile |

The **mechanism predicts the whole ordering**, which makes it extensible to non-standard
residues in a way a list of names is not:

- *thermodynamic* — a **β-electron-withdrawing** side-chain group stabilises the α-carbanion
  and **raises** propensity (hence Ser, Cys, Asp — OH, SH, COOH at the β position)
- *kinetic* — **β-branching** sterically blocks base approach to the α-proton and **lowers**
  it (hence Val, Ile, Thr)

Reported half-lives span roughly 5000× across the series, so the *ordering* is robust even
though replication is not stated.

> **Earlier versions of this catalogue listed "His, Cys and N-alkylated" as the most prone.**
> That list omits Ser and Asp, and Ser is the worst residue in the only controlled dataset
> available. The old list was assembled from *which residues get special protecting groups
> in practice* — His(Mbom/Bum), Cys(Trt) — rather than from measured rates. Those protecting
> groups exist for good reasons, but prevalence of a workaround is not the same quantity as
> rate. His does belong in the high group on mechanism; Ala and Phe do not.

**Scope caveat that matters.** The controlled data were obtained in **solution phase**, on
urethane-protected N-carboxyanhydrides, in toluene at 20 °C. Transfer to SPPS is *asserted*
in the source in a single sentence with no supporting data. Quote these as solution-phase
kinetics; quoting them as SPPS values is a grade-E move. → `side.racemization`

**A contradiction to expect.** Older chapters of the same reference work state that
phenylalanine is the most racemization-prone natural amino acid, and that the rate is higher
in DMF than in DCM. Both are contradicted by the measured data in the same work — DCM's rate
is comparable to DMF's, because tertiary-amine hydrochlorides are soluble in DCM and
insoluble in toluene and THF, so **dielectric constant is the wrong predictor**. A
descriptor-based process model using solvent polarity will get this backwards.

**Mitigations.** Carbodiimide activation; HCTU or COMU; weaker/hindered base such as
2,4,6-collidine in place of DIPEA or NMM; alternative side-chain protection (e.g. Mbom for
His).

### 1.5 N-terminal and residue-specific liabilities

| Liability | Mechanism | Detect | → rule |
|---|---|---|---|
| **Pyroglutamate** | N-terminal Gln cyclises, capping the chain (GPT p65) | Gln at position 1 (Glu lower risk) | `side.pyroglutamate` |
| **Arg δ-lactam** | Arg side chain cyclises during activation, giving substoichiometric coupling and **des-Arg deletion peptides**; recoupling often needed; worse under microwave (GPT p66) | Arg present | `side.arg_lactam` |
| **Disulfide strategy** | ≥2 Cys requires orthogonal protection and a defined oxidation order | Cys count ≥ 2 | `side.disulfide` |
| **Oxidation** | Met, Trp, Cys are oxidation-sensitive; drives cleavage-cocktail scavenger choice | Met/Trp/Cys present | `side.oxidation` |
| **Deamidation** | Asn-Gly/Asn-Ser are motif hotspots, but deamidation is also **positional**: the same Gln has been reported to deamidate at 3 residues from the C-terminus and *not* at 3 from the N-terminus. A C-terminal Asx-α-amide is especially susceptible. Primarily a **storage/stability** liability rather than an SPPS one — but it is the cleanest published demonstration of *localisation beating composition*, so record it whichever axis it sits on | Asn-Gly/Asn-Ser motif; Asn/Gln within 3 of the C-terminus | `stability.deamidation`, `stability.deamidation_cterm` |
| **β-elimination at a C-terminal Cys ester** `[Fmoc only]` | Base-catalysed, so it needs piperidine Nα-removal (HW-E22a p748, §4.3.2.2.7.1 — "a reaction specific to C-terminal esters of Cys"). Eliminates to dehydroalanine, which then forms a piperidine adduct. A **residue × position × protecting-group** interaction: virtually avoided with Trt side-chain protection, *not* avoided with Acm. The same C-terminal Cys ester also racemizes cumulatively with the number of Fmoc-removal cycles, so risk scales with chain length (p751) | Cys at the C-terminus | `side.cterm_cys` |
| **Dehydration of Gln and Asn** | Prolonged *activation* dehydrates the side-chain amide to a nitrile. Practical consequence: **recouple rather than extend coupling time** — which cuts directly against extended coupling as the default lever for difficult positions | Gln/Asn present, with long activation | — |
| **Multiple addition (double insertion)** `[Fmoc only]` | Premature Fmoc removal *during* coupling — e.g. excess base with TBTU/DIPEA — inserts the same residue twice, giving a **+1-residue** by-product. The deletion/truncation vocabulary does not cover insertion; look for it explicitly | Needs process metadata | — |
| **Steric hindrance** | α,α-disubstituted residues (e.g. Aib) and N-methylated residues couple slowly; vendor data show crude purity roughly doubling when coupling time is extended at the hindered position | Non-standard residues; β-branched runs | `agg.beta_branched_run` |

### 1.6 Deletion vs truncation vs insertion — distinctions sources blur

- **Deletion**: one residue missing, chain continued. Nearly identical to the target and hard
  to separate. In Fmoc SPPS the dominant cause is **incomplete Fmoc removal**, not failed
  coupling — see the note at the head of Axis 2.
- **Truncation**: chain stopped. Easier to separate, and **capping** deliberately converts
  deletions into truncations for this reason.
- **Insertion (+1)**: the same residue added twice, from premature Fmoc removal during
  coupling. Frequently omitted from the vocabulary entirely.
- **Segment-level deletion**: in convergent synthesis, a whole missing segment — *easier* to
  purify than a single-residue deletion.

A source reporting "deletion sequences" without saying whether capping was used is describing
a different process from one that caps. Record it.

### 1.7 Irreversible chain termination — a family, not one reaction

These share an outcome — a chain that **can grow no further** and survives to the end of the
synthesis — but have unrelated causes, so no single check covers them.

| Route | Cause | Sequence-detectable? |
|---|---|---|
| **Guanidination** | Excess uronium/aminium reagent (e.g. HATU) relative to amino acid guanidinates the free N-terminal amine. Fixed by stoichiometry (reagent slightly sub-stoichiometric) or pre-activation — though pre-activation raises racemization | No — a stoichiometry failure |
| **Pyroglutamate** | N-terminal Gln cyclises and stops chain growth | **Yes** |
| **Trifluoroacetylation** `[Boc only]` | **"In Boc/Bzl syntheses"** (HW-E22a p729, the source's own words) residual TFA from Nα-deprotection is activated by diimide coupling agents and caps the chain irreversibly. Quaternary ammonium groups on chloromethyl resins bind TFA strongly and make this worse. **Not an Fmoc hazard:** in Fmoc chemistry TFA appears only at final cleavage, when the chain is already complete | No — a reagent/resin-history failure |
| **Diketopiperazine** | Not a cap but a loss: the chain is cleaved off the resin entirely | **Yes** (C-terminal dipeptide) |

> **This family is why the standing advice "a failure label usually means low crude purity,
> not cannot-be-made" must be applied conditionally.** For an outcome measured as crude
> purity, that advice holds. But DKP cleaves the peptide from the resin, and pyroglutamate
> and trifluoroacetylation cap it permanently — those are chain-destroying, not
> purity-reducing. **Condition the wording on the outcome measure rather than applying it as
> a blanket rewrite.**

---

## Axis 2 — Process and environment factors

These are what a source must disclose for its sequence-level claims to be interpretable. When
reviewing, **record which of these the source states and which it omits.**

> **Which step actually loses material — and why the field's vocabulary points at the wrong
> one.** The language of the field is coupling-centric: "coupling efficiency", "difficult
> *coupling*", per-coupling models. The reference literature says otherwise for Fmoc SPPS:
> modern coupling reagents are efficient enough that acylation failure is "generally limited
> to cases where the amine to be acylated is extremely hindered", and the main cause of
> deletion sequences is **incomplete Fmoc removal** — aggregation hinders diffusion to and
> from the reactive sites in both directions. Separately, the one large interlaboratory
> study in this literature found that **side reactions during post-assembly (cleavage and
> deprotection) were more significant than assembly itself**.
>
> Three practical consequences: the process variables that matter most are the
> **deprotection regime, base, time and temperature**, not reagent potency; a model built
> only on assembly-step features may be modelling the wrong stage; and changing the support
> does not fix aggregation, because "the root of the problem lies in the interactions
> between peptide chains".

| Factor | Why it matters | What to extract |
|---|---|---|
| **Resin and linker** | Determines C-terminal functionality (acid vs amide), DKP susceptibility, and swelling. CTC resists DKP; Wang, Rink amide behave differently | Resin type, linker, substitution |
| **Resin loading** | Lower loading increases inter-chain spacing and reduces aggregation. A frequently decisive variable | mmol/g |
| **Coupling reagent** | Carbodiimide (DIC + HOBt/Oxyma), aminium/uronium (HBTU, HATU, HCTU, COMU), phosphonium (PyBOP, PyOxim) differ in efficiency, racemization suppression and guanidination risk | Reagent, equivalents |
| **Base** | DIPEA, NMM, 2,4,6-collidine — directly modulates racemization and aspartimide | Identity, equivalents |
| **Solvent** | DMF, NMP, DCM, DMSO and mixtures. Affects solvation and aspartimide rate. Aged DMF must be free of dimethylamine for reliable *coupling* (HW-E22a p738, a Boc-chapter section). The stronger claim that these impurities cause premature **Fmoc** removal is `[uncited]` — p738 does not say it | Solvent, grade, additives |
| **Temperature / microwave** | Speeds coupling and can overcome aggregation, but increases racemization, aspartimide and Arg lactam | Temperature, heating method |
| **Coupling time, excess, double coupling** | Usually described as *the* lever for difficult positions, and vendor data do show large crude-purity gains at hindered residues. But **two findings cut against it**: prolonged activation dehydrates Gln and Asn (recouple instead of extending), and one 33-laboratory study found **no correlation between coupling time and percent correct product**. Treat "we extended the coupling" as a claim to check, not a fix to assume | Time, equivalents, single/double |
| **Resin swelling** | Measured, quantitative, and underused. Poor swelling is "a cause or an indication of poor couplings". Note the counter-intuitive direction: **DMF swelling falls as temperature rises** for several resins while DMSO/toluene rises — so DMF is a poor choice for hot SPPS for a measurable reason | mL/100 mg, at the working temperature |
| **Deprotection regime** | Piperidine concentration and time; piperazine as an alternative; HOBt/Oxyma additives. Shorter is better for DKP and aspartimide | Reagent, concentration, duration |
| **Capping** | Converts deletions to truncations | Whether used, reagent |
| **Backbone protection / pseudoprolines** | Direct aggregation mitigation | Positions used |
| **Cleavage cocktail and scavengers** | TFA with TIS, EDT, water, thioanisole etc. Determines oxidation and alkylation side products — a source of apparent "synthesis failure" that is really a cleavage artefact | Composition, time |
| **Synthesis mode** | Batch vs flow vs microwave-assisted; manual vs automated | Platform |

> **Per-coupling vs whole-sequence modelling.** The strongest published synthesis models take
> the pre-synthesised chain, the incoming monomer and the process conditions, and predict one
> coupling step. Whole-sequence aggregate descriptors throw that structure away. When
> reviewing a model, note which framing it uses; it bounds what the model can represent.

---

## Axis 3 — Analytical and measurement factors

**Determine this first.** It bounds every conclusion a source can support.

| Outcome measure | What it actually reports | Known biases |
|---|---|---|
| **Crude HPLC purity (UV)** | Fraction of UV absorbance under the target peak | Detector response is not uniform across species; co-elution of close analogues (deletions, epimers) inflates apparent purity |
| **MS peak abundance ratio** | Target-matching m/z intensity over total | **Ionisation efficiency is strongly sequence-dependent** — basic residues (H, K, R) ionise well in positive ESI and inflate apparent purity. Isobaric by-products are invisible |
| **Isolated yield** | Mass recovered after purification | Confounds synthesis quality with purification losses and operator effort |
| **Resin colour tests** (Kaiser/ninhydrin, chloranil) | Free amine present after coupling | **Gives false negatives under aggregation or steric hindrance** (HW-E22a p737, §4.3.2.1.3.1 — a section inside the **Boc** chapter; the test detects a free primary amine and behaves the same in Fmoc work, so the caveat transfers, but the protocol as cited is Boc-chapter material) — i.e. blind in exactly the difficult sequences the difficult-sequence protocols are for. Inapplicable to N-terminal secondary amines (Pro → isatin/chloranil). N-terminal Asn/Asp/Ser give a brown colour that confounds the read. Bead colour read by eye |
| **Quantitative Fmoc release** | Per-cycle deprotection efficiency | The right measurement in principle, and the reference literature records that it was **attempted and abandoned** for insufficient accuracy. So the multiplicative-yield argument that motivates the whole field is, in that source, unmeasured |
| **Dibenzofulvene release peak shape** | Qualitative read of deprotection kinetics in continuous-flow UV | A sharp peak means rapid release; "a broad peak with extending tail is associated with the onset of aggregation problems within the matrix" (HW-E22a p747). A free, live, *qualitative* diagnostic — distinct from quantitative Fmoc release and much more available |
| **Resin shrinkage, observed** | Visible contraction of the peptide-resin during synthesis | A zero-cost live indicator of chain association. Explicitly reported alongside β-structure formation and NMR line-broadening |
| **AAA / Edman sequencing** | Composition or sequence confirmation | **Its own chemistry cleaves residual protecting groups**, which can make a poor synthesis appear correct. A confirmation method that partially repairs the sample it is confirming |

> **Three blind spots worth stating explicitly**, because each puts an unmeasured floor
> under the error rate of any dataset built on these methods:
>
> 1. **Mass and retention are not injective over sequence permutations.** In a blinded
>    interlaboratory test, a deliberately **reversed peptide of identical mass** was passed as
>    correct by 7 of 20 laboratories (HW-E22b p771); the ones that caught it used Edman sequencing. The same
>    study spiked 30% oxidised Met into another peptide and only 7 of 20 detected it. So a
>    label of "observed mass matches ordered peptide" contains a real fraction of
>    **mislabelled successes** — the target can be the wrong molecule at the right mass.
> 2. **Aspartimide and β-aspartyl by-products co-elute** with the target, so a
>    chromatographic purity measure under-reports them.
> 3. **Deamidation is invisible** to MALDI-TOF and to quadrupole ESI; detecting it needed
>    ion-trap ESI.

**Thresholding.** Many datasets binarise a continuous purity measure at an arbitrary cut
(50% is common). Two near-identical peptides either side of the cut land in opposite classes.
Always record the threshold and whether the continuous value is recoverable.

**The practical consequence.** A liability is only learnable from a dataset if the assay can
see it. When a well-established chemical liability shows no statistical signal, the ordered
explanations are: (1) the assay cannot resolve it; (2) the protocol already suppressed it;
(3) it is genuinely rare in that sequence space. Only after excluding those is "the chemistry
is wrong" on the table — and it is rarely the answer.

---

---

## Axis 4 — Provenance and operator

Added because the largest effect reported in this literature fits nowhere on the first three
axes, and leaving it out of the taxonomy means leaving it out of reviews.

The body that ran eight annual interlaboratory round-robins concluded that **peptide quality
depends as much or more on the experience and skill of the personnel than on the instrument
or method used** (HW-E22b p766, verbatim). Their distributional data are the strongest empirical material in the
reference literature:

- One year: 17% of submitted samples contained **none** of the correct peptide; 28% of crude
  and 68% of purified samples exceeded 75% correct peptide.
- Another: 48% of crude and 21% of purified samples fell below 75% of the desired product.
- A third: racemization ran 2–8% across submissions, but **only peptides from one laboratory
  carried the high values**.

**Why this is a review obligation, not a taxonomy quibble.** That last point is a cohort
effect with a named stratum. A synthesizability dataset pooled from several facilities carries
a **laboratory effect large enough to dominate any sequence feature**, and any sequence
property correlated with facility will absorb it. "Source library" in a cohort checklist is
not the same thing as "laboratory".

**What to extract:** how many labs or operators contributed; whether characterisation was
central or per-site; whether the dataset records provenance at all. **Not detectable from
sequence, and not from process metadata as usually recorded** — which is precisely why it has
to be asked about explicitly.

---

## Convergent / segment condensation

A different constraint set from linear assembly, and the catalogue above does not cover it.

- The **C-terminal residue of an activated segment is classically limited to Gly or Pro**, to
  avoid epimerising the junction. This is a sequence-intrinsic constraint on *where you may
  cut*, not on whether the peptide can be made.
- Segment-level deletions differ from the target by a **whole segment**, so they are easier to
  purify than single-residue deletions — a genuine advantage of the approach.
- Reported loadings are far lower than for linear SPPS (~50 µmol/g for segment condensation).

When a source reports a convergent synthesis, its difficulty factors are about junction
choice and segment solubility, and a linear-assembly rule set does not apply to it.

---

## Reporting template

```markdown
## Source
<citation>  type: primary|vendor|textbook|multi-author reference
For a multi-author work, one row per chapter that reports numbers:
| chapter | authors | outcome measure | threshold | evidence grade |

## Factors claimed
| factor | axis | direction | tradeoff | mechanism | evidence | scope | detectable |

## Process disclosed / omitted
<resin, loading, linker, reagent, base, solvent, temperature, deprotection regime,
 capping, cleavage cocktail, platform>
<and: any statistical treatment? replicates? per-cycle data?>

## Provenance
<how many labs/operators; central or per-site characterisation; is provenance recorded?>

## Assessment
- supported (grade A/B):
- asserted without support (grade D):
- grade-E risks if carried forward:
- contradicted — between sources OR between sections of one source:
- reported nulls:
- what the outcome measure cannot see:
```

**Field notes.** `direction` is **per axis** — a residue can help chain assembly and harm
chiral purity at the same position, and one direction field cannot say that; use `tradeoff`
to name the countervailing finding. `evidence` grades the **chapter**, never the volume.
Add a `reconstruction` note on any quotation assembled from OCR fragments.
