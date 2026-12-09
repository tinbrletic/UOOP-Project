# How this skill was tested

Six rounds of adversarial testing, each of which found real defects that were then fixed.
Rounds 1-3 tested the skill against sources it had not been built from. Rounds 4-6 turned it on
the skill itself: Round 4 re-read every citation against the page it names, Round 5 tested the
weighting mechanism including an objection I had raised myself and then had to withdraw, and
Round 6 tested the 1-100 impact prior against three controls built to beat it by accident. This file records what was done, what was found, and — importantly — where the
tests were weak.

Nothing here is a claim that the skill is correct. It is a record of what it has survived.

---

## Round 1 — A multi-author reference work

**Source.** Houben-Weyl, *Methods in Organic Chemistry* Vol. E22a–c, *Synthesis of Peptides
and Peptidomimetics*, Thieme 1999. ~2,500 pages across three scanned volumes.

**Method.** A fresh agent with no prior context was given the skill and the volumes, asked to
review them, and then asked to criticise the skill. It was told nothing about what to find.

**Result: 16 defects, all fixed.** The four that mattered:

| Defect | Fix |
|---|---|
| "Textbook" treated as one source. Applied literally, "cite for mechanism, not effect size" would have **discarded the two grade-A evidence bodies in the work** — controlled racemization kinetics and eight years of interlaboratory round-robins | Grade per **body of results**, not per document |
| Step 2 was an unsatisfiable hard gate ("if you cannot find the outcome definition, stop") on a work with no single definition | Step 2 is now per claim-cluster |
| The hydrophobic-run rule was {I,L,M,V}, so **decaalanine — the canonical difficult sequence, with NMR and resin-shrinkage evidence — scored zero** | Added `agg.homopolymer_run`, `agg.no_disruptor_window`, `agg.sheet_propensity_window`, encoding backbone regularity rather than widening the hydrophobic set |
| The racemization list named His/Cys/N-alkylated. The only controlled kinetic dataset in the source puts **Ser highest**, then Cys and Asp — Ser and Asp were absent entirely | Replaced with the measured ordering plus the mechanism that generates it |

The old list had been assembled from *which residues get special protecting groups in
practice*, not from measured rates — a failure mode worth naming because it is invisible from
inside.

---

## Round 2 — A codebase, with a no-skill control

**Source.** `learningmatter-mit/peptimizer` (MIT), a public ML repository containing a
flow-SPPS synthesis model and 12,600 instrumented coupling steps.

**Method.** Two fresh agents, identical prompts except one line: one was given the skill, one
was told to work from its own judgement. Neither knew the other existed.

**Result.** The skill arm won, and won on content traceable to specific skill steps. It made
findings the control did not:

- **The decisive one.** `prev_area` (per-step deprotection peak ratio) is flat at ~0.99 at
  every cycle from 2 to 43, while `first_area` decays 0.945 → 0.628. So the repo's
  "Pre/Post Aggregation" curve is **pure multiplicative yield loss** — no onset, no window,
  no collapse. The control found the trend; only the skill arm decomposed it and caught the
  conflation. That distinction had been added to the catalogue in Round 1.
- **7 wrong monomer structures vs the control's 3.** The extra four (D/E/S/T/Y with the tBu on
  the α-carboxyl rather than the side chain) are formula-identical with inverted connectivity,
  so the control's heavy-atom counting passed them.
- Calibrated the rules, then **stratified**, showing length AUC 0.754 → 0.578 within a band
  while windowed hydrophobicity held at 0.640.
- Explained the aspartimide null as assay blindness rather than absent chemistry.

**The control won one:** the repo's two halves do not join up — the activity optimiser has no
synthesizability term and the alphabets are incompatible. The skill arm missed it.

**Where this test was weak.** The prompt told *both* arms to note what would make them
cautious, to mark their own background knowledge, and to cite file and line. Those three
instructions encode three of the six scoring criteria, so the control was not unaided and its
showing overstates what a naive prompt produces. The contamination favoured the control, so
the skill's margin is if anything understated.

---

## Round 3 — A primary paper, full skill vs trimmed skill

**Source.** Tamás B, Alberts M, Laino T, Hartrampf N, "Amino acid composition drives
aggregation during peptide synthesis", *Nature Chemistry* 18(4):677–685, 2026,
doi:10.1038/s41557-026-02090-0. Retrieved from PubMed Central.

Chosen because it is a primary research paper (the content type the first two rounds did not
cover) and because **it contradicts the skill's own central methodological claim** with
experiments: the skill argues position beats composition; the paper reports composition
dominating, backed by 40 synthesised peptides.

**Method.** Two fresh agents, identical prompts, differing only in which method file they
read: the full SKILL.md (3,286 words) or a trimmed variant (1,026 words) with nine advisory
sections removed. References identical.

**Result: the trimmed arm matched and arguably beat the full arm.**

Both independently found: the five non-poolable outcome definitions; that the headline
crude-purity numbers have no stated measurement method anywhere; the His/Cys label artefact;
the unstated 50.1% majority baseline; accuracy-only reporting; two-laboratory pooling with
differing base rates and no stratification; the protecting-group insight; the shuffle flip
asymmetry; absent replicates; both leakage routes.

Unique to the full arm: it ran `--selftest` to confirm the rule set was behaving *before*
treating paper-vs-catalogue disagreements as real conflicts; the "label is instrument-derived"
route for laboratory effects; and that shuffling has zero power on low-complexity sequences.

Unique to the trimmed arm, and sharper: **reagent equivalents are a deterministic function of
residue identity in that dataset** (6.4 ml for one residue set, 10.4 ml for another), so no
per-residue attribution is separable from a per-residue protocol effect. Also: the paper
dismisses a competitor's metric using null-predictor reasoning it never applies to its own
58–60% against a 50.1% baseline; and it frames that competitor as limited at 60% while its own
best is 59.5%.

**What changed as a result.** SKILL.md was cut from 3,286 to ~1,950 words. The per-source
playbooks, claims-to-challenge table and tools section were removed; the evidence ladder and
the weak-result table were kept. The catalogue gained §1.0 (the protected residue is the unit),
the composition-vs-order open question, the aromatics caveat, and the pseudoproline
liability/opportunity correction.

**Where this test was weak — three ways, all disclosed:**

1. **The trimmed file was broken.** It asked for evidence grades while omitting the ladder that
   defines them. The trimmed arm noticed, read the ladder from the full file, and said so. It
   therefore had partial access to full-skill content. The ladder is retained in the trimmed
   version now shipped.
2. **The word cut overstates the content cut.** An earlier refactor had already moved the audit
   checklist and OCR protocol into `review-checklists.md`, which *both* arms had. So the test
   measured the value of SKILL.md's advisory prose, not of that material.
3. **Reference discovery was not tested.** Both arms were handed the reference file paths
   directly. Whether an agent finds them through SKILL.md alone is untested.

---

## Round 4 — Classifying the catalogue by Nα-protection strategy

Not an agent test. A research task: separate the factors that are specific to **Fmoc** SPPS
from those that are not, and expose the split as an option rather than deleting anything.

**Method.** Classify every catalogue entry against the source's own chapter structure rather
than against memory. Houben-Weyl E22a §4.3.2.1 is the Boc/benzyl strategy (p729–739),
§4.3.2.2 is Fmoc/tBu (p740–754), and §4.3.5.1 vs §4.3.5.2 split the cleavage routes
(p814 vs p822). Section headings and the sentences themselves were re-extracted from the PDF
and matched by regex, not recalled.

### What it found about the chemistry

**The result is mostly negative, and that is the finding.** Almost every *sequence-detectable*
liability is strategy-independent. There is exactly **one** Fmoc-exclusive sequence rule
(`side.cterm_cys`, base-catalysed elimination of a C-terminal Cys ester, p748 and p751) and
**no** Boc-exclusive ones at all — Boc's distinctive hazards are process-level and invisible
to a sequence scan, so the tool names them instead of inventing rules for them.

A three-way split turned out to be the wrong shape. The sources grade some shared mechanisms
by strategy without making them exclusive, which needed a fourth class, **Fmoc-aggravated**.
The clearest instance, found only by reading the page rather than the heading:

> "The problem is much more severe in Fmoc chemistry, where secondary amines are used to
> deprotect the Fmoc group and cyclization-cleavage proceeds during the deprotection step."
> — HW-E22a p728–729, on diketopiperazine formation

Those rules stay active under every `--chemistry` setting. Filtering a hazard out because it
is *worse elsewhere* would be a straightforward error.

### Three citation defects found by re-reading rather than trusting the notes

1. **Two section numbers were wrong.** The piperidine half-life data cited to §4.3.2.2.5 is
   §4.3.2.2.4; the 440 nm monitoring claim cited to §4.3.2.2.6 sits in text spilling from
   §4.3.2.2.5, so it now carries a page number and no section number.
2. **One claim was demoted to `[uncited]`.** The catalogue asserted that secondary-amine
   impurities in aged DMF cause *premature Fmoc removal*. Page 738 says DMF must be free of
   dimethylamine for reliable **coupling**, and is in the Boc chapter. The stronger version is
   not in the source and is now tagged as unverified.
3. **One claim was correctly cited but under-attributed.** Trifluoroacetylation carried no
   strategy note, though the source opens the sentence with "In Boc/Bzl syntheses". It is now
   marked `[Boc only]` with the quotation.

A fourth was checked and **survived**: the Kaiser-test false-negative caveat is cited to p737,
inside the Boc chapter. The test detects a free primary amine and behaves the same under Fmoc,
so the caveat transfers — but the provenance is now stated rather than implied.

### Two defects in the tool, found by a test the self-test could not have caught

Adding `--chemistry` introduced two bugs that `--selftest` passed and a sweep of exit codes
passed:

1. **`--format json --chemistry boc` emitted a document no parser would accept.** The
   human-readable filter banner printed to stdout ahead of the JSON. Same for CSV.
2. **Under `--chemistry any`, where nothing is filtered, the JSON still reported every
   strategy-tagged rule as withheld** — a false statement in machine-readable output.

Neither changes an exit code, and neither is a chemistry error, so no amount of rule
self-testing would surface them. They are now covered by `scripts/test_scan.py`, which checks
that stdout stays parseable, that the filter state reported matches the filter applied, and
that no output line exceeds 100 characters — the last after a finding was found running to
**445 characters on one unwrapped line**.

**That test suite was itself verified by mutation.** Each of the three defects was
reintroduced deliberately; the suite failed on all three (4, 2 and 1 checks respectively) and
passed again on revert. A test suite that has never failed has not been tested.

### The honest limitation of this round

The classification rests on one reference work's chapter structure. A second source organised
differently might assign a factor differently, and three of the Fmoc-specific entries
(pseudoprolines, Hmb/Dmb backbone protection, Asp protecting-group alternatives) are
Fmoc-associated by **era and convention** rather than by a mechanism that *requires* base
deprotection. They are listed as Fmoc-specific because that is how the sources present them,
which is a weaker claim than the C-terminal Cys case and should not be read as equivalent.

## Round 5 — Weighting the rules

Not an agent test. The request was to stop treating every factor as equally important. The
naive implementation — authored numbers per rule — would have broken the skill's one standing
promise and fabricated precision no source supports, so the round began by measuring whether
the premise held and what the options actually cost.

### The premise held, and the evidence is specific

The severity tiers are assigned from **mechanism**, so they were never built to rank measured
impact, and on the one labelled set available they did it badly:

| worst tier | n | fail rate | vs base |
|---|---|---|---|
| CRITICAL | 73 | 0.205 | 1.57× |
| HIGH | 851 | 0.165 | 1.26× |
| MEDIUM | 674 | 0.102 | 0.78× |
| LOW | 34 | 0.118 | **0.90× — above MEDIUM** |
| INFO | 139 | 0.029 | 0.22× |

**The ordering is not monotone.** MEDIUM sits below LOW. As a ranker the tiers score AUC
**0.5975**. So the complaint was correct.

### What was measured before anything was built

5-fold cross-validation × 10 seeds, weights derived on training folds only:

| ranker | held-out AUC | within length == 15 |
|---|---|---|
| severity tier alone | 0.5975 | 0.5854 |
| count of rules fired | 0.6516 | 0.6045 |
| **sum of derived weights** | **0.7057 ± 0.0018** | **0.6785 ± 0.0020** |
| max of derived weights | 0.6814 ± 0.0044 | 0.6637 ± 0.0060 |

Weighting is worth **+0.108 AUC** over the tiers and **+0.093 in-stratum**, so it is not
riding the length sub-library the way raw length did.

### One a-priori objection of mine turned out to be wrong

I expected summing weights across the eight `agg.*` rules to double-count a single mechanism
badly enough to force a `max` aggregation. Measured on 171 rule pairs: **zero** exceeded
|φ| = 0.7, **one** exceeded 0.5 (`agg.h_stretch` ↔ `agg.pseudoproline_site`, +0.64), three
were 0.3–0.5, and 167 were below 0.3. `SUM` then beat `MAX` by 0.024 held-out. The objection
was real in principle and not supported on this data; `SUM` ships, and the reasoning is in the
code so the next person can re-check it on theirs.

### The design that survived: two quantities, never collapsed

**Consequence** is ordinal, mechanistic and cited — `LOSS` (chain off the resin) > `CAP` >
`ASSEMBLY` > `PURITY` > `STABILITY`, with `ARTIFACT` off the scale entirely because "the
measurement is suspect" is not a damage level. It needs no data and ships with the skill.

**Weight** is derived from the user's labelled outcome and nothing ships.

They are kept apart because they **disagree for a measurable reason**. `side.diketopiperazine`
is the only `LOSS`-class rule and derived a weight of **0.46**, below six merely-`ASSEMBLY`
rules. That is survivorship: the label is MS1 crude purity, and a peptide DKP cleaved off the
resin is **absent from the spectrum** rather than present-but-impure. An empirical weight
cannot see what the assay never measured, so it systematically under-weights the worst
consequence classes. One combined number would have buried that.

### Two refusals, and the price of one of them

1. **Power gate.** A rule expecting under 5 failures among its firing rows gets no weight.
   Withheld `agg.homopolymer_run` (3 rows) and `side.cterm_cys` (16 rows) — untested, not
   refuted. Cost: nothing measurable (0.7057 gated vs 0.7068 ungated, inside the spread).
2. **Sign clamp.** A lift below 1.0 is clamped to zero, never made negative. Withheld
   `side.arg_lactam` (lift 0.58 on 923 rows), `side.racemization`, `agg.length`,
   `stability.deamidation`.

**The clamp costs accuracy and the figure is on the record: 0.7125 unclamped against 0.7057
clamped.** The naive version with neither guard scored 0.7135 — the best of all. Paying 0.008
AUC is a deliberate trade, not a free win. The justification is that a negative weight on
`side.arg_lactam` would make the tool advise **adding arginine to improve a synthesis**, when
Arg δ-lactam causes substoichiometric coupling and des-Arg deletion peptides (GPT p66); the
inversion is far more likely to be positive-mode ESI favouring basic residues on an MS-derived
label. Anyone preferring the 0.008 can now see exactly what they are buying.

### The failure mode, and why it is printed instead of fixed

Six of nineteen rules could not be weighted at all. A sequence whose liabilities all sit in
that set scores low **for want of evidence, not want of risk** — and three of the eleven demo
sequences do:

| Sequence | Score | What it is |
|---|---|---|
| `VQAAIDYING` | 0.92 | ACP(65–74), the standard difficult-coupling benchmark |
| `YGRKKRRQRRRC` | 0.15 | C-terminal Cys, consequence `CAP`; rule withheld as untested |
| `AAAAAAAAAA` | 3.57 | Decaalanine; its own `agg.homopolymer_run` contributed nothing |

A weighting that quietly ranked decaalanine and ACP(65–74) as low-risk would be **worse than
no weighting**. The data cannot be made to weight those rules, so the tool prints a `gap` mark
per unweighted rule that fired, names them, and states that a score of zero is not a clean
bill of health. The JSON carries the same thing as `unweighted_rules_fired`.

### Tested by mutation, including one mutation that did not apply

Four guards were each disabled deliberately and the suite re-run:

| mutation | caught by |
|---|---|
| remove the sign clamp | `no derived weight is negative` |
| disable the power gate | `a rare rule was withheld as untested` |
| report a fitted AUC instead of held-out | `reports a cross-validated AUC, not a fitted one` |
| drop the gap flagging | `json names unweighted rules that fired` |

Worth recording: the power-gate mutation **appeared to pass on the first attempt**, and that
was wrong — the patch string did not match the real code, so nothing had been mutated. A
mutation that silently fails to apply looks exactly like a test that caught nothing.

That near-miss is why the mutations are no longer ad-hoc. `scripts/test_mutations.py` now
ships with the skill, covered **eight** guards across this round and the chemistry round
(**sixteen** as of the plain-language pass), and **asserts that each patch applied** before running the suite — a mutation whose target
text is missing or ambiguous is reported as an uncovered guard, not a pass. It also requires
the scanner to be byte-identical after the run.

The weighting tests build their own synthetic labelled set with a planted signal rather than
depending on the project's data, so the skill stays standalone and the expected answer is
known in advance.

### A defect found while demonstrating the feature

Walking through a run to document it surfaced two faults in the consequence roll-up, both the
same mistake: **a consequence class carries no confidence of its own**, and the roll-up
ignored severity.

1. `EEKKEEKKEEKK`, a deliberately benign control, reported `worst_consequence: CAP` on the
   strength of a single **LOW**-severity pyroglutamate finding (it starts with Glu, which the
   rule treats as lower risk than Gln).
2. **5 of the 7 `LOSS` findings on the demo set were MEDIUM severity** — the
   Gly-in-C-terminal-dipeptide variant of the DKP rule. MEDIUM was measured at 0.78× base
   rate, below base. So the headline read `LOSS 7` while resting mostly on the weakest tier.

The roll-up is now gated on the same severity floor as the listing (`LOSS` 7 → 2), sequences
firing only below the floor are counted separately rather than promoted or dropped, and the
floor is named in the output and recorded in the JSON. Covered by a test and by a ninth
mutation.

Worth noting what did **not** need changing: the per-finding `consequence` field was always
correct, because a single finding has both a class and a severity. Only the roll-up, which
discarded the severity, was wrong.

### What this round does not establish

- **One dataset, one outcome definition.** Every number here is MS1 crude purity on 1771
  peptides from a single source. The AUCs are not estimates for any other assay.
- **The consequence ordering is authored, not fitted.** The classes are cited, but the claim
  that `LOSS` outranks `PURITY` is a judgement about what matters to a chemist, not a measured
  effect. It is falsifiable on a dataset that can see chain loss — isolated yield rather than
  crude purity — and that test has not been run.
- **The survivorship argument is inferred, not demonstrated.** DKP's low weight on a purity
  label is consistent with survivorship, and no dataset here can separate that from DKP simply
  mattering less. Both readings are open; the catalogue says so.

## What the testing does not establish

- **n = 1 per arm in Rounds 2 and 3.** Agent-to-agent variance could account for the
  differences. The trimmed version is *not shown to be better*; it is shown not to be worse in
  one paired comparison, which is why the cut was made but the claim is kept modest.
- **No wording micro-tests.** Whether specific phrasings bind under competing incentives has
  not been measured.
- **The rules are mechanistic, not fitted.** Thresholds come from published mechanism, and two
  (`agg.anchor_zone`, `agg.beta_branched_run`) scored near chance on the one labelled dataset
  available — for reasons the calibration output now names: too few firing rows, or a feature
  definition with no room to vary on short peptides. Untested, not refuted.

## Self-check the skill runs on itself

Calibration measures its own severity tiers rather than assuming them. On a labelled set of
1771 peptides at a 13.1% base failure rate:

| worst tier | n | fail rate | vs base |
|---|---|---|---|
| CRITICAL | 73 | 0.205 | 1.57× |
| HIGH | 851 | 0.165 | 1.26× |
| MEDIUM | 674 | 0.102 | **0.78× — at or below base** |
| LOW | 34 | 0.118 | **0.90× — at or below base** |
| INFO | 139 | 0.029 | 0.22× |

That MEDIUM sits below the base rate is why the default listing floor is HIGH, and why the
output says so instead of quietly flagging 90% of sequences. Run
`--label-column` on your own data before trusting any tier.

---

## Round 6 — The impact prior, tested against controls designed to beat it

**Source of the test:** the request to put a 1–100 weight on every factor in the catalogue.
The obvious objection is that this is a hardcoded effect size wearing a different hat, so the
round was run before anything shipped, on the 1771-peptide MS1 crude-purity set.

**The design under test.** `impact prior = consequence rank × severity ceiling`, rescaled to
1–100. Both inputs already existed and both carry citations; nothing is fitted. Nineteen rules
resolve to nine distinct values.

| Ranker | AUC, all rows | AUC inside length == 15 |
|---|---|---|
| Worst severity tier — what it replaces | 0.5975 | — |
| **Impact prior** | **0.6896** | **0.6526** |
| Count control: every weight = 1 | 0.6516 | 0.6045 |
| Derived weights (use the labels) | 0.7057 | 0.6785 |

**Three controls, plus the baseline it replaces** — because a score that sums over
fired rules can succeed for the wrong reason.

1. **Against what it replaces.** +0.092 AUC over the mechanism-assigned severity tiers.
2. **Count control.** Setting every weight to 1 scores 0.6516, so a third of the apparent
   performance is just "how many rules fired". The prior beats counting by +0.038, so the
   values themselves carry information.
3. **Permutation test.** Reshuffling the same nineteen values across the rules 2000 times:
   median 0.6411, 95th percentile 0.6803, max 0.7038, and **29 of 2000 matched or beat the
   real assignment (p = 0.0145)**. Three formulas were tried before this one, so the honest
   adjusted figure is p ≈ 0.044. It holds, but it is not p < 0.001 and should not be quoted
   as though it were.
4. **Cohort check.** This is the control that killed chain length as a feature — 0.639
   overall, **0.500** inside the single length holding 87% of the failures. The prior holds at
   0.6526 in that stratum against the count control's 0.6045, so it is not a sub-library
   indicator.

**What the round rejected.** A third input — "does the catalogue document a mitigation?" —
scored *worse* (0.6849). It was also the only input that was my own judgement rather than
something a source states. Dropped on both grounds. Recorded here because the version that
shipped is the second-best of three candidates on one axis and the best on the axis that
matters, and picking the best of three on a test set is itself a selection effect.

**What the round found in the shipped result.** Spearman ρ between prior and derived weight is
**+0.42** over 13 weighted rules — a positive but loose relationship, which is the correct
shape. The two rules the prior most over-rates are `side.pyroglutamate` (prior 80, weight 0.16)
and `side.diketopiperazine` (prior 100, weight 0.46), both `CAP`/`LOSS` class. That is the
survivorship effect from Round 5 reappearing as a measured disagreement rather than an
argument, and the scan prints it.

**Where this round was weak.**

- One dataset, one outcome measure, one laboratory. Every number above inherits whatever is
  wrong with an MS1 abundance ratio as a definition of synthesis success.
- The severity ceilings were read off the rules by probing 8000 random sequences. A severity a
  rule can emit only on input the probe never generated would be missed. `test_scan.py` re-runs
  that probe and fails on drift, which catches later changes but not a gap present from the
  start.
- The prior is ordinal information dressed as a 1–100 scale. Nine distinct values across
  nineteen rules is honest resolution; the scale implies a hundred. Anyone reading 54 versus 60
  as a meaningful difference is reading more than is there.
