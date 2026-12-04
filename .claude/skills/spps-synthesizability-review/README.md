# SPPS Synthesizability Review

An agent skill for finding **what affects peptide synthesis outcome in any given content** —
a paper, a patent, a vendor handbook, a lab protocol, a codebase, a dataset or a model card —
and for judging whether what it claims is actually supported.

Paired with a deterministic scanner that screens amino-acid sequences for synthesis
liabilities and calibrates its own rules against whatever labelled data you have.

---

## What problem it solves

A researcher facing a new source on peptide synthesis has three recurring difficulties:

1. **Recognising a factor when a source names it obliquely.** The same mechanism appears as
   "difficult sequence", "aggregation", "poor solvation", "incomplete coupling" and "chain
   association" across four sources.
2. **Knowing what a source's numbers can and cannot mean.** A crude HPLC area fraction, an MS1
   abundance ratio, a resin colour test and a UV deprotection-peak shape are four different
   quantities, routinely pooled as "synthesis success".
3. **Separating a real effect from an artifact of the measurement**, the dataset's cohort
   structure, or the laboratory it came from.

The skill gives an agent a domain primer, a four-axis taxonomy for classifying any claimed
factor, a workflow that puts the outcome definition first, an evidence ladder, and a
catalogue of known factors with their mechanisms and the vocabulary sources use for them.

## Install

Drop the directory into your agent's skills folder:

```bash
cp -r spps-synthesizability-review ~/.claude/skills/        # personal
# or, for one project:
cp -r spps-synthesizability-review <your-repo>/.claude/skills/
```

**Requirements.** Python **3.8+**, standard library only. `openpyxl` is needed *only* to read
`.xlsx` input; everything else works without it.

```bash
python3 -m pip install openpyxl     # optional
```

No build step, no configuration, no network access. Verified to run from a copy outside any
repository.

## Use

**As a skill.** Point an agent at content and ask what it says about factors affecting peptide
synthesis. The agent reads `SKILL.md`, loads the references it needs, and follows the
workflow. Nothing else to invoke.

**As a tool.** The scanner is useful on its own:

```bash
# screen sequences for liabilities (CSV/TSV/XLSX/FASTA/plain text, column auto-detected)
python3 scripts/scan_peptides.py demo/example.fasta

# derive effect sizes on YOUR labelled data, with an automatic cohort check
python3 scripts/scan_peptides.py mydata.csv --label-column outcome

# sanity-check the rules against known-difficult sequences and benign controls
python3 scripts/scan_peptides.py --selftest

# restrict the rule set to one Nalpha-protection strategy (reports what it withheld)
python3 scripts/scan_peptides.py peptides.fasta --chemistry fmoc

# weight the rules from YOUR labelled data, with a cross-validated estimate of worth
python3 scripts/scan_peptides.py mydata.csv --label-column outcome \
        --derive-weights weights.json

# then rank candidates with those weights (gaps flagged where a rule could not be weighted)
python3 scripts/scan_peptides.py peptides.fasta --weights weights.json

# check the tool itself: every entry point still emits parseable, readable output
python3 scripts/test_scan.py

# check the tests: disable each guard in turn and require the suite to fail
python3 scripts/test_mutations.py

# check the docs: every output block in demo/README.md still matches live output
python3 scripts/verify_docs.py

# audit the rule set itself: where every rule came from, grouped by strength
python3 scripts/scan_peptides.py --list-sources
```

`--help` for all options.

**To see it all at once**, including on your own labelled data:

```bash
bash demo/run_demo.sh --pause        # Enter advances; everything is computed live
```

See [`demo/README.md`](demo/README.md) for the written walkthrough, and
[`demo/PRESENTATION.md`](demo/PRESENTATION.md) if you are presenting it.

## What's in here

| File | |
|---|---|
| `SKILL.md` | The method: domain primer, four axes, workflow, finding record, evidence ladder |
| `references/factor-catalogue.md` | Known factors on all four axes, with mechanisms, vocabulary, and page-level citations where they could be verified |
| `references/review-checklists.md` | Dataset/model audit (nine ordered steps); protocol for reading scanned sources without misquoting them |
| `references/validation.md` | How the skill was tested, what the tests found, **and where they were weak** |
| `references/worked-example.md` | A worked end-to-end review |
| `scripts/scan_peptides.py` | The scanner: sequence screening, calibration, self-test |
| `scripts/test_scan.py` | Interface tests — that every entry point still emits usable output |
| `scripts/test_mutations.py` | Mutation tests — that removing any guard makes the suite fail |
| `scripts/verify_docs.py` | Documentation check — that every output block in the walkthrough still matches live output |
| `demo/README.md` | Five-minute walkthrough with real output |
| `demo/run_demo.sh` | Paced live demo: four modes plus the strategy filter (`--pause` for talks) |
| `demo/PRESENTATION.md` | Speaker notes, timings, and anticipated questions |
| `demo/example.fasta` | Eleven sequences exercising each rule family |

## Design commitments

These are the choices that shaped it, and the ones worth arguing with:

**Every finding carries its own source.** A reviewer should be able to check a claim without
reading a 9800-word catalogue, so each finding is followed by a `src:` line naming the page or
the source type and the catalogue section to look in. Twelve of the twenty-one rules rest on a
page that can be opened; seven rest on a source *type* with no page behind it and **say so**;
two make no chemistry claim. `--list-sources` prints the whole table grouped that way, and
`test_scan.py` fails if any rule loses its source or if the catalogue's copy of the table
drifts from the code.

Where a page backs the mechanism but not the detector, the citation says so: `HW-E22a p24`
establishes β-sheet association and inaccessible N-termini and names **no run lengths**, so
the rules built on it are cited as "mechanism only; detector textbook". Citing p24 for
"hydrophobic run of 5" is the Grade-E move this skill exists to catch.

**No hardcoded effect sizes.** Predictive power is a property of a dataset and its outcome
definition, not of the chemistry. The scanner ships none, and `--label-column` derives them
for the data in front of you.

*This is the commitment most likely to be challenged*, because the scanner does print a 1–100
**impact prior** per rule. The distinction is load-bearing, so state it precisely: the prior is
`consequence rank × severity ceiling`, rescaled. Both inputs are classifications already in the
catalogue with pages behind them, the formula is published, and **no per-factor constant was
chosen by hand or fitted to any outcome** — change a consequence class and the prior moves with
it. It is not calibrated, not a probability, and the scan says so in the output. The test for
whether this is a dodge is simple: the prior scores AUC 0.690 and the derived weights score
0.706, and the tool reports both numbers and the gap rather than letting the shipped one stand
in for the measured one.

**Factors are weighted, but weight is two questions — plus a prior for when you have no data.** Treating every finding as equally
important is wrong; answering it with one number is also wrong. *Consequence* (if this fires,
how bad is it?) is mechanistic and cited — `LOSS` of the chain off the resin ranks above a
`PURITY` by-product. *Weight* (how much does it move your label?) is derived from your data by
`--derive-weights`, and none ships. They are kept separate because they disagree for a
measurable reason: **an MS-purity label cannot see a chain that was never completed**, so
derived weights systematically under-weight the worst consequences. On one labelled set the
only `LOSS`-class rule derived a weight *below* six merely-`ASSEMBLY` rules.

**Thresholds come from mechanism, not from fitting.** A hydrophobic run long enough to
nucleate a β-sheet is a claim about chemistry, not a hyperparameter. The scanner reports a
rule as *untested* on data that cannot exercise it rather than retuning to make it fire.

**Severity tiers are measured, not asserted.** Calibration prints failure rate per tier
against the base rate. On one labelled set the MEDIUM tier came out *below* base rate — so it
means "unremarkable", not "at risk", and the default listing floor is HIGH. On that same set
the tier ordering was not even monotone (MEDIUM 0.78× sat below LOW 0.90×), which is the
evidence for deriving weights rather than trusting the tiers: weighting held out at AUC
**0.706** against **0.598** for tiers alone, and **0.679 vs 0.585** inside a single-length
cohort, so the gain is not the cohort.

**Absence of a citation is the mark.** The catalogue carries 51 page- or section-level
citation instances across 24 distinct pages and 9 Houben-Weyl sections, each checked against
the source text; two claims are explicitly tagged `[uncited]`. Everything unmarked carries
none and says so. A plausible-looking reference to an unchecked claim is worse than an
admitted gap — one claim in this catalogue was demoted to `[uncited]` precisely because the
page it was attributed to turned out to say something narrower.

**The tests are themselves tested.** `test_mutations.py` disables each of fifteen guards in a
copy of the scanner and requires the named check to fail. A suite that has never failed has
not been tested — and this caught a real near-miss, where a mutation silently failed to apply
and so looked exactly like a test that caught nothing. The same reasoning applies to the
documentation: `verify_docs.py` re-runs every command in the walkthrough and fails if a
documented line has drifted, and it was itself checked by planting a wrong number and
confirming it was caught.

**Weak results are classified, not dismissed.** A rule showing no signal is *untested*,
*degenerate*, *invisible to the outcome measure*, or *refuted* — in that order of likelihood.
"The chemistry is wrong" comes last and rarely applies.

## Honest limits

- The scanner emits **mechanistic flags, not calibrated probabilities**.
- The evidence base skews to **short-to-medium peptides**; therapeutic peptides run 30–40
  residues and much of this transfers only partly.
- **The guidance wording has not been pressure-tested.** Whether specific phrasings bind under
  competing incentives is unmeasured.
- Validation used **n=1 per arm** in two of the three agent-test rounds. See
  `references/validation.md`, which also records the flaws in each test.
- The Fmoc/Boc classification rests on **one reference work's chapter structure**, and three
  of its Fmoc-specific entries are Fmoc-associated by era and convention rather than by a
  mechanism that requires base deprotection. Validation Round 4 says which.

## Provenance

Built from: Houben-Weyl *Methods in Organic Chemistry* Vol. E22a–c (Thieme 1999); Gyros Protein
Technologies, *SPPS Tips For Success*; Gutman et al., *Predicting the Success of Fmoc-Based
Peptide Synthesis*, ACS Omega 2022; Tamás et al., *Amino acid composition drives aggregation
during peptide synthesis*, Nat. Chem. 2026, doi:10.1038/s41557-026-02090-0.

Tested against the first of those, a public ML codebase, and the last — none of which it was
built from at the time of testing.
