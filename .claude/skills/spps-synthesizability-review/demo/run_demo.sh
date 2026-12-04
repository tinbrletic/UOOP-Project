#!/usr/bin/env bash
# Paced live demo of the SPPS synthesizability review skill.
#
#   bash demo/run_demo.sh                 # auto-paced, good for screen-share
#   bash demo/run_demo.sh --pause         # waits for Enter between sections
#   bash demo/run_demo.sh --labelled X.csv --label-column outcome
#
# Run from the skill directory. Needs Python 3.8+ and nothing else.
# Mode 3 (calibration) needs a labelled dataset; it is skipped with a clear
# message if none is found, so the demo never dies in front of an audience.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE" || exit 1

PAUSE=0
LABELLED=""
LABELCOL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --pause)        PAUSE=1; shift ;;
    --labelled)     LABELLED="${2:-}"; shift 2 ;;
    --label-column) LABELCOL="${2:-}"; shift 2 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
done

PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ]; then echo "python3 not found"; exit 1; fi
SCAN="scripts/scan_peptides.py"

# Find a labelled dataset if the caller did not name one.
if [ -z "$LABELLED" ]; then
  for c in ../../../data/raw/peptide_baza.csv ../../../data/processed/peptide_features.csv; do
    if [ -f "$c" ]; then LABELLED="$c"; break; fi
  done
  if [ -n "$LABELLED" ]; then
    case "$LABELLED" in
      *peptide_baza.csv)     LABELCOL="target_col" ;;
      *peptide_features.csv) LABELCOL="targetcol" ;;
    esac
  fi
fi

hr()   { printf '\n\033[1;36m%s\033[0m\n' "────────────────────────────────────────────────────────────────────"; }
head2(){ hr; printf '\033[1;36m  %s\033[0m\n' "$1"; printf '\033[0;36m  %s\033[0m\n' "$2"; hr; }
say()  { printf '\033[0;33m  → %s\033[0m\n' "$1"; }
cmd()  { printf '\n\033[1;32m$ %s\033[0m\n\n' "$*"; }
wait_() { if [ "$PAUSE" = "1" ]; then printf '\n\033[2m   [Enter to continue]\033[0m'; read -r _; else sleep 2; fi; }

clear 2>/dev/null || true
head2 "SPPS SYNTHESIZABILITY REVIEW" "Finding what affects peptide synthesis in any given content"
say "Four modes, plus the strategy filter. Everything below is live — nothing recorded."
wait_

# ─────────────────────────────── 1
head2 "MODE 1 — Does the rule set behave?" "Run this on any new install, and after every rule change."
say "Known-difficult sequences from the literature, plus benign controls."
say "A difficult case that draws nothing, or a control that lights up, is a BUG."
cmd "python3 $SCAN --selftest"
"$PY" "$SCAN" --selftest 2>&1 | head -28
say "Watch decaalanine (AAAAAAAAAA). It is THE canonical difficult sequence —"
say "and it contains no residue from any hydrophobic set, so the standard"
say "hydrophobic-run rule scores it zero. It fires here on backbone REGULARITY."
wait_

# ─────────────────────────────── 2
head2 "MODE 2 — Screen sequences for liabilities" "Eleven sequences chosen to exercise each rule family."
cmd "python3 $SCAN demo/example.fasta"
"$PY" "$SCAN" demo/example.fasta 2>&1 | sed -n '1,38p'
say "Three groups, because they answer DIFFERENT questions:"
say "  assembly difficulty  = will the chain build at all"
say "  cumulative yield     = length; a separate mechanism, kept apart"
say "  process liabilities  = discrete side reactions, each with a fix"
wait_

say "Same command, further down its output:"
"$PY" "$SCAN" demo/example.fasta 2>&1 | sed -n '/WORST CONSEQUENCE/,/--derive-weights/p'
say "The class comes from the MECHANISM, not from any data: DKP cleaves the"
say "chain off the resin -> LOSS; aspartimide leaves a by-product beside the"
say "target -> PURITY. This half of the weighting needs no dataset at all."
say "Then read the line under the block: one sequence fires only BELOW the"
say "floor and is counted separately. That is the gate working - without it"
say "one LOW finding promoted a benign control to CAP. It did, for an hour."
wait_

cmd "python3 $SCAN demo/example.fasta --top 2"
"$PY" "$SCAN" demo/example.fasta --top 2 2>&1 | sed -n '/WORST 2 SEQUENCES/,$p' | head -24
say "Positions and mechanisms, worst first — not a score."
say "And every finding is followed by its OWN source: the page, and the"
say "catalogue section to check it in. A finding a reviewer cannot check"
say "is an assertion."
wait_

cmd "python3 $SCAN --list-sources"
"$PY" "$SCAN" --list-sources 2>&1 | sed -n '1,12p'
"$PY" "$SCAN" --list-sources 2>&1 | sed -n '/SOURCE TYPE ONLY/,+3p'
say "Grouped by how strong the source is, because that is the useful split:"
say "12 of 21 rules rest on a page you can open. 7 rest on a source TYPE"
say "with no page behind it — and SAY so, instead of carrying a page"
say "invented to look rigorous. 2 make no chemistry claim at all."
say "Note 'mechanism only' on the aggregation rules: HW-E22a p24 proves"
say "beta-sheet association and names NO run lengths. Citing it for"
say "'hydrophobic run of 5' is the exact move this skill exists to catch."
wait_

# ─────────────────────────────── 2b
head2 "MODE 2b — One strategy or both?" "Fmoc removes Nα with base; Boc with acid. A few rules care."
cmd "python3 $SCAN demo/example.fasta --chemistry fmoc"
"$PY" "$SCAN" demo/example.fasta --chemistry fmoc 2>&1 | sed -n '1,4p'
say "\"withheld: none\" IS the research result. Classifying every entry against"
say "the source's own chapter split showed almost every SEQUENCE liability is"
say "strategy-independent. Mitigation and magnitude differ; risk does not."
wait_

cmd "python3 $SCAN demo/example.fasta --chemistry boc"
"$PY" "$SCAN" demo/example.fasta --chemistry boc 2>&1 | sed -n '1,12p'
say "Asymmetric: ONE Fmoc-exclusive sequence rule (C-terminal Cys, HW p748),"
say "and ZERO Boc-exclusive ones — Boc's hazards are process-level, so the tool"
say "names them and says no rule covers them instead of inventing some."
wait_

# ─────────────────────────────── 3
if [ -n "$LABELLED" ] && [ -f "$LABELLED" ]; then
  head2 "MODE 3 — Calibrate on real labelled data" "The mode that matters. No effect sizes are hardcoded."
  say "Dataset: $LABELLED"
  cmd "python3 $SCAN $LABELLED --label-column $LABELCOL"
  OUT="$("$PY" "$SCAN" "$LABELLED" --label-column "$LABELCOL" 2>&1)"

  printf '%s\n' "$OUT" | sed -n '/^RULE /,/^power:/p' | head -14
  say "Lift 3.19 is a real effect. Lift 0.58 fires MORE on successes — the label"
  say "is MS-derived and basic residues ionise well, so that may be the detector."
  say "UNTESTED means too few firing rows to show anything — not refuted."
  wait_

  printf '%s\n' "$OUT" | sed -n '/SEVERITY TIERS/,/^Set --min/p'
  say "Severity is assigned from MECHANISM, so whether it ranks risk is empirical."
  say "Here MEDIUM sits BELOW the base rate — it means unremarkable, not at risk."
  wait_

  printf '%s\n' "$OUT" | sed -n '/^WARNING: length/,/measuring something real/p' | head -24
  say "THIS is the headline. Length looks like the strongest feature at AUC 0.639"
  say "and carries NO information inside a homogeneous cohort — it was standing in"
  say "for a sub-library. Hydrophobicity holds up. One is chemistry; one was not."
  wait_
else
  head2 "MODE 3 — Calibrate on labelled data" "SKIPPED: no labelled dataset found."
  say "Pass one explicitly to see this mode:"
  say "  bash demo/run_demo.sh --labelled mydata.csv --label-column outcome"
  say "It derives per-rule lift and per-feature AUC on your data, measures the"
  say "severity tiers against the base rate, and runs a cohort check."
  wait_
fi

# ─────────────────────────────── close
# ─────────────────────────────── 4
if [ -n "$LABELLED" ] && [ -f "$LABELLED" ]; then
  head2 "MODE 4 — Weight the rules" "Not all factors matter equally. Derive how much; don't guess."
  WJ="$(mktemp -t spps-weights-XXXXXX 2>/dev/null || echo /tmp/spps-weights.json)"
  cmd "python3 $SCAN $LABELLED --label-column $LABELCOL --derive-weights w.json"
  DERIVED="$("$PY" "$SCAN" "$LABELLED" --label-column "$LABELCOL" --derive-weights "$WJ" 2>&1)"
  printf '%s\n' "$DERIVED" | sed -n '/RULE  *weight/,/^$/p' | head -12
  say "Weight = lift - 1, derived from THIS outcome. Nothing is shipped."
  say "Note side.diketopiperazine: consequence LOSS, but weight below six"
  say "merely-ASSEMBLY rules. The assay cannot count the chains DKP destroyed."
  wait_

  printf '%s\n' "$DERIVED" | sed -n '/WITHHELD - fires MORE/,/trusting it either way/p' | head -14
  say "It REFUSES to weight an inverted rule. Arg lactam at lift 0.58 would get a"
  say "negative weight - the tool would advise adding arginine to fix a synthesis."
  say "That clamp costs 0.007 AUC. Stating the cost is the point."
  wait_

  printf '%s\n' "$DERIVED" | sed -n '/WHAT THE WEIGHTS ARE WORTH/,/ranking the sub-library/p' | head -14
  say "Held-out, not fitted. 0.706 against 0.598 for the severity tiers it"
  say "replaces, and it HOLDS inside the length-15 cohort - so it is not the cohort."
  wait_

  cmd "python3 $SCAN demo/example.fasta --weights w.json"
  "$PY" "$SCAN" demo/example.fasta --weights "$WJ" 2>&1 \
    | sed -n '/WEIGHTED RANKING/,/clean bill of health/p' | head -34
  say "Now the honest part. ACP(65-74), a literature difficult benchmark, scores"
  say "0.92. The C-terminal Cys construct scores 0.15. Decaalanine's OWN rule"
  say "contributed nothing. All three carry a 'gap' mark naming the rule that"
  say "could not be weighted. A low score is NOT a clean bill of health."
  wait_
  rm -f "$WJ"
else
  head2 "MODE 4 — Weight the rules" "SKIPPED: needs the same labelled dataset."
  say "Weights are DERIVED, never shipped:"
  say "  --label-column outcome --derive-weights w.json   then   --weights w.json"
  say "Consequence classes need no data and appear in every scan."
  wait_
fi

# ─────────────────────────────── close
head2 "WHAT TO TAKE AWAY" ""
cat <<'TXT'
  1. No hardcoded effect sizes. Predictive power belongs to a dataset and its
     outcome definition, not to the chemistry. --label-column derives them.

  2. Thresholds come from mechanism, not fitting. A rule that cannot be tested
     on your data is reported as UNTESTED, never retuned until it fires.

  3. Severity tiers are measured against the base rate, not asserted - and on
     the one labelled set they were not even monotone, which is the reason to
     derive weights rather than trust the tiers.

  4. Weight is TWO questions, kept apart. CONSEQUENCE (if it fires, how bad?)
     is mechanistic and cited. WEIGHT (how much does it move your label?) is
     derived from your data, never shipped. They disagree for a measurable
     reason: an MS-purity label cannot see a chain that was never made, so
     derived weights under-weight the worst consequences.

  4. Weak results are classified: untested, degenerate, invisible to the
     outcome measure, or refuted — in that order of likelihood.

  5. Absence of a citation is the mark. 51 citation instances across 24 pages
     and 9 chapter sections, each checked against the source; 2 claims are
     tagged [uncited]. The rest say they carry none.

  Testing record, including where the tests were weak:
    references/validation.md
TXT
hr
