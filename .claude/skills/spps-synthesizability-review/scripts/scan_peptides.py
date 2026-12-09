#!/usr/bin/env python3
"""
Scan peptide sequences for Fmoc-SPPS synthesis liabilities.

Deterministic rule engine. Every rule is sequence-computable and carries a source.
Reads CSV/TSV/XLSX/FASTA/plain-text, finds the sequence column, emits findings.

Usage:
    python scan_peptides.py <file> [--column NAME] [--sep ';'] [--format text|json|csv]
                                   [--top N] [--min-severity LOW] [--summary-only]

Exit codes: 0 = scanned, 2 = could not find sequences.

Rule sources are listed in ../references/factor-catalogue.md. This reports MECHANISTIC
RISK FLAGS, not a calibrated probability of failure. See "Honest limits" in SKILL.md.
"""

import argparse
import csv as _csv
import io
import json
import os
import random
import re
import sys
import textwrap
from collections import Counter, OrderedDict

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Kyte & Doolittle 1982, J Mol Biol 157:105 - hydropathy index
KD = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8,
    'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}

# Janin 1979, Nature 277:491 - free energy of transfer (interior/surface)
JANIN = {
    'A': 0.3, 'R': -1.4, 'N': -0.5, 'D': -0.6, 'C': 0.9, 'Q': -0.7, 'E': -0.7,
    'G': 0.3, 'H': -0.1, 'I': 0.7, 'L': 0.5, 'K': -1.8, 'M': 0.4, 'F': 0.5,
    'P': -0.3, 'S': -0.1, 'T': -0.2, 'W': 0.3, 'Y': -0.4, 'V': 0.6,
}

ALIPHATIC_H = set("ILMV")      # the classic 'h' set: aliphatic-hydrophobic
BETA_BRANCHED = set("IVT")     # slow coupling, steric
PSEUDOPRO_PRECURSOR = set("STC")  # pseudoproline building blocks derive from Ser/Thr/Cys

# Gly and Pro break beta-sheet: Pro cannot donate a backbone NH and is conformationally
# restricted; Gly is flexible and entropically costly to order. A long stretch containing
# NEITHER is free to form regular extended structure. This is why poly-Ala aggregates --
# the canonical difficult sequence is decaalanine, which the ILMV run rule scores 0.
# Ala's own beta-sheet propensity is LOW (Chou-Fasman P-beta 0.83); the driver is backbone
# regularity with no disruptor and no steric relief, not side-chain hydrophobicity.
SHEET_DISRUPTOR = set("GP")

# Chou & Fasman 1978 beta-sheet propensity (P-beta). Used for a propensity-weighted window
# that is independent of hydrophobicity, since the two dissociate (Ala, Thr, Gln).
P_BETA = {
    'V': 1.70, 'I': 1.60, 'Y': 1.47, 'C': 1.19, 'W': 1.37, 'F': 1.38, 'L': 1.30,
    'T': 1.19, 'M': 1.05, 'A': 0.83, 'R': 0.93, 'G': 0.75, 'D': 0.54, 'K': 0.74,
    'S': 0.75, 'H': 0.87, 'N': 0.89, 'Q': 1.10, 'P': 0.55, 'E': 0.37,
}

# Asp-Xaa aspartimide sensitivity (Gyros Protein Technologies, SPPS Tips For Success)
ASPARTIMIDE = OrderedDict([
    ('G', ('CRITICAL', '+++++')),
    ('N', ('HIGH', '+++')),
    ('D', ('MEDIUM', '++')),
    ('S', ('MEDIUM', '++')),
    ('T', ('MEDIUM', '++')),
    ('C', ('MEDIUM', '++')),
    ('A', ('LOW', '+')),
    ('Q', ('LOW', '+')),
    ('H', ('LOW', '+ (pH dependent)')),
])

SEV_ORDER = {'INFO': 0, 'LOW': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 4}

# Two categories, because they answer different questions.
#   ASSEMBLY - bears on whether the chain assembles cleanly (solvation/aggregation and
#              steric access). Mechanistically the dominant cause of incomplete coupling.
#   PROCESS  - a discrete side reaction with a known mitigation. Whether it shows up in a
#              given outcome measure depends entirely on what that measure detects.
#
# NO LIFT VALUES ARE HARDCODED, deliberately. Predictive power is a property of a dataset
# and its outcome definition, not of the chemistry. Derive it for your own data with
# --calibrate; see "Calibration" in SKILL.md.
RULE_CATEGORY = {
    'agg.hydrophobic_window':      'ASSEMBLY',
    'agg.h_stretch':               'ASSEMBLY',
    'agg.beta_branched_run':       'ASSEMBLY',
    'agg.homopolymer_run':         'ASSEMBLY',
    'agg.no_disruptor_window':     'ASSEMBLY',
    'agg.sheet_propensity_window': 'ASSEMBLY',
    'agg.anchor_zone':             'ASSEMBLY',
    'agg.pseudoproline_site':      'ASSEMBLY',
    # Length is about CUMULATIVE YIELD, not aggregation. Aggregation risk is reported in
    # the literature as non-monotone in length (a window measured from the resin), so the
    # two are deliberately separate rules; see agg.anchor_zone.
    'agg.length':                  'YIELD',
    'side.diketopiperazine':  'PROCESS',
    'side.aspartimide':       'PROCESS',
    'side.pyroglutamate':     'PROCESS',
    'side.oxidation':         'PROCESS',
    'side.racemization':      'PROCESS',
    'side.arg_lactam':        'PROCESS',
    'side.disulfide':         'PROCESS',
    'side.cterm_cys':         'PROCESS',
    'stability.deamidation':  'PROCESS',
    'stability.deamidation_cterm': 'PROCESS',
    'seq.nonstandard':        'DATA',
    'seq.empty':              'DATA',
}

# A plain-language name for each rule, for readers who do not work in SPPS.
#
# These are LABELS, not definitions: each one paraphrases the message the rule
# itself emits, and the rule's own text plus its catalogue section remains the
# definition. They live here rather than only in the catalogue so that the
# hand-written table in references/factor-catalogue.md can be checked against
# the code instead of drifting from it -- see test_scan.py.
#
# Keep them under about 40 characters: they are written to be read in a table
# cell or a presentation slide, beside the rule id rather than instead of it.
RULE_PLAIN_NAME = {
    'side.diketopiperazine':       'Chain cut off the resin',
    'agg.h_stretch':               'Greasy run (I/L/M/V)',
    'agg.homopolymer_run':         'Same residue repeated',
    'side.cterm_cys':              'Cysteine at the anchored end',
    'side.pyroglutamate':          'Glutamine caps the growing end',
    'agg.anchor_zone':             'Collapse window above the resin',
    'agg.beta_branched_run':       'Bulky run, hindered coupling (I/V/T)',
    'agg.hydrophobic_window':      'Water-repelling 5-residue window',
    'agg.length':                  'Too many coupling steps',
    'agg.no_disruptor_window':     'No Gly or Pro to break it up',
    'side.aspartimide':            'Aspartate rearranges under base',
    'agg.pseudoproline_site':      'Ser/Thr/Cys: liability and repair site',
    'agg.sheet_propensity_window': 'Sheet-forming stretch',
    'side.disulfide':              'Several cysteines to pair up',
    'side.racemization':           'Residue flips to its mirror image',
    'stability.deamidation_cterm': 'Asn/Gln near the chain end',
    'stability.deamidation':       'Asn-Gly deamidation hotspot',
    'side.arg_lactam':             'Arginine missing from the chain',
    'side.oxidation':              'Air-sensitive residues (Met/Trp/Cys)',
    'seq.nonstandard':             'Unreadable residue letter',
    'seq.empty':                   'No sequence given',
}


def rule_plain_name(rule):
    """The plain-language label for a rule, or the rule id if none is set."""
    return RULE_PLAIN_NAME.get(rule, rule)

# Sequences the literature names as known-difficult, with what makes each one hard.
# Used by --selftest: when no labelled outcomes exist, the nearest available validity
# check is whether the rules fire on cases a source already calls failures.
SELFTEST = [
    ('AAAAAAAAAA', 'decaalanine - the canonical difficult sequence; beta-structure and '
                   'severe resin shrinkage, NMR line-broadening 8-10 residues from resin'),
    ('VQAAIDYING', 'ACP(65-74) - the standard difficult-coupling benchmark'),
    ('VQLLLLIDYING', 'contrived: long aliphatic run inside the collapse zone'),
    ('HAEGTFTSDVSSYLEGQAAKEFIAWLVKGR', 'a 30-mer with a C-terminal hydrophobic stretch'),
    ('QLLLLVDGKP', 'contrived: N-terminal Gln, Asp-Gly, C-terminal Pro, hydrophobic run'),
    ('YGRKKRRQRRRC', 'TAT(47-57) with a C-terminal Cys for conjugation - a very common '
                     'construct, and the one Fmoc-SPECIFIC sequence hazard: base-catalysed '
                     'elimination of the C-terminal Cys ester'),
    ('AGSGAGSGAK', 'benign control - Gly/Ser rich, should stay quiet'),
    ('EEKKEEKKEEKK', 'benign control - charged, highly soluble, should stay quiet'),
]


def rule_category(rule):
    return RULE_CATEGORY.get(rule, 'PROCESS')


# ---------------------------------------------------------------------------
# CONSEQUENCE CLASS -- what happens to the molecule when a rule fires.
#
# This is ORDINAL and MECHANISTIC, not a fitted number, and it is deliberately
# kept separate from any data-derived weight because the two answer different
# questions and can disagree:
#
#   consequence  "if this happens, how bad is it for the molecule?"
#   weight       "on YOUR data and YOUR outcome measure, how much does it move
#                 the label?"
#
# The separation matters most for a survivorship reason. A crude-purity or
# MS-abundance label cannot see a chain that was never completed: a peptide
# cleaved off the resin by DKP, or capped by pyroglutamate, is absent from the
# spectrum rather than present-but-impure. So an empirically derived weight
# systematically UNDER-weights the chain-destroying classes. Never let the
# measured weight be the only thing ranking a sequence.
#
#   LOSS      the chain is removed from the resin -- no product at all
#   CAP       the chain is capped irreversibly and can grow no further
#   ASSEMBLY  incomplete coupling / deletion sequences; reduces yield and purity
#   PURITY    a by-product forms alongside the target; target still present
#   STABILITY post-synthesis degradation, not a synthesis failure
#   ARTIFACT  bears on whether the MEASUREMENT is trustworthy, not the chemistry
# ARTIFACT sits at 0 because it is NOT a damage level -- it says the input or the
# measurement is suspect, which is a different kind of statement. It sorts last
# rather than claiming to be milder than a stability issue.
CONSEQUENCE_ORDER = {'ARTIFACT': 0, 'STABILITY': 1, 'PURITY': 2,
                     'ASSEMBLY': 3, 'CAP': 4, 'LOSS': 5}

RULE_CONSEQUENCE = {
    # LOSS -- cyclisation cleaves the peptide from the resin entirely (HW-E22a p728-729)
    'side.diketopiperazine':       'LOSS',
    # CAP -- chain can grow no further (HW-E22a p729)
    'side.pyroglutamate':          'CAP',
    'side.cterm_cys':              'CAP',
    # ASSEMBLY -- on-resin aggregation buries the termini; deletion sequences
    'agg.hydrophobic_window':      'ASSEMBLY',
    'agg.h_stretch':               'ASSEMBLY',
    'agg.beta_branched_run':       'ASSEMBLY',
    'agg.homopolymer_run':         'ASSEMBLY',
    'agg.no_disruptor_window':     'ASSEMBLY',
    'agg.sheet_propensity_window': 'ASSEMBLY',
    'agg.anchor_zone':             'ASSEMBLY',
    'agg.pseudoproline_site':      'ASSEMBLY',
    'agg.length':                  'ASSEMBLY',
    # Arg delta-lactam gives SUBSTOICHIOMETRIC coupling and des-Arg deletion
    # peptides (GPT p66), so its consequence is assembly even though on one
    # MS-derived label it correlates with success.
    'side.arg_lactam':             'ASSEMBLY',
    # PURITY -- by-product alongside the target
    'side.aspartimide':            'PURITY',
    'side.racemization':           'PURITY',
    'side.disulfide':              'PURITY',
    # STABILITY -- storage/handling rather than synthesis
    'stability.deamidation':       'STABILITY',
    'stability.deamidation_cterm': 'STABILITY',
    'side.oxidation':              'STABILITY',
    # ARTIFACT -- about the input, not the molecule
    'seq.nonstandard':             'ARTIFACT',
    'seq.empty':                   'ARTIFACT',
}


CONSEQUENCE_NOTE = {
    'LOSS':      'chain cleaved off the resin - no product',
    'CAP':       'chain capped irreversibly - cannot grow further',
    'ASSEMBLY':  'incomplete coupling / deletion sequences',
    'PURITY':    'by-product alongside the target',
    'STABILITY': 'post-synthesis degradation, not a synthesis failure',
    'ARTIFACT':  'the input or the measurement is suspect',
}


def rule_consequence(rule):
    return RULE_CONSEQUENCE.get(rule, 'PURITY')


# ---------------------------------------------------------------------------
# Impact prior (1-100)
# ---------------------------------------------------------------------------
# A mechanistic PRIOR. It is NOT a measured effect size, NOT a probability, and
# NOT calibrated to any outcome. It is COMPUTED from two things already in this
# file, each of which carries a citation:
#
#   consequence class   CONSEQUENCE_ORDER  (how bad the outcome is if it fires)
#   severity ceiling    the worst severity the rule is able to emit
#
# No per-rule number is fitted to data. The only hardcoded input is the ceiling,
# which is a property of the rule's own code, and test_scan.py checks every
# entry against what the rules actually emit so the two cannot drift apart.
#
# Measured on 1771 labelled peptides (references/validation.md, Round 6):
#
#   impact prior                AUC 0.6896   (0.6526 inside the length-15 cohort)
#   worst severity tier         AUC 0.5975   <- what it replaces
#   count control, weights = 1  AUC 0.6516   <- so the values add 0.038
#   permutation test            p = 0.0145   <- 29 of 2000 reshuffles beat it
#   derived weights (labelled)  AUC 0.7057   <- the prior stays BELOW this
#
# A candidate that also multiplied by "is a mitigation documented" scored worse
# (0.6849) and was dropped: it was judgement, not something the sources state.
#
# Where a labelled dataset exists the scan prints prior and derived weight side
# by side, because where they disagree the PRIOR is the thing that is wrong, and
# the disagreement is informative -- side.arg_lactam has prior 1 and a derived
# lift of 0.58, which is how the ESI ionisation artifact was found.
RULE_SEVERITY_CEILING = {
    'agg.anchor_zone':             'HIGH',
    'agg.beta_branched_run':       'HIGH',
    'agg.h_stretch':               'CRITICAL',
    'agg.homopolymer_run':         'CRITICAL',
    'agg.hydrophobic_window':      'HIGH',
    'agg.length':                  'HIGH',
    'agg.no_disruptor_window':     'HIGH',
    'agg.pseudoproline_site':      'MEDIUM',
    'agg.sheet_propensity_window': 'MEDIUM',
    'side.arg_lactam':             'INFO',
    'side.aspartimide':            'CRITICAL',
    'side.cterm_cys':              'HIGH',
    'side.diketopiperazine':       'HIGH',
    'side.disulfide':              'MEDIUM',
    'side.oxidation':              'INFO',
    'side.pyroglutamate':          'HIGH',
    'side.racemization':           'MEDIUM',
    'stability.deamidation':       'LOW',
    'stability.deamidation_cterm': 'MEDIUM',
    # seq.empty / seq.nonstandard are ARTIFACT: they report that the INPUT is
    # suspect, not that the peptide is at risk, so they carry no prior at all.
}

IMPACT_PRIOR_FORMULA = 'consequence rank x severity ceiling, rescaled'


def _impact_priors():
    """Rescale consequence x ceiling onto 1-100 over the non-artifact rules."""
    raw = {}
    for rule, ceiling in RULE_SEVERITY_CEILING.items():
        cons = CONSEQUENCE_ORDER.get(rule_consequence(rule), 0)
        if cons == 0:
            continue                      # ARTIFACT: not on the damage scale
        raw[rule] = cons * SEV_ORDER[ceiling]
    if not raw:
        return {}
    lo, hi = min(raw.values()), max(raw.values())
    if hi == lo:
        return dict((r, 100) for r in raw)
    return dict((r, int(round(1 + 99.0 * (v - lo) / (hi - lo))))
                for r, v in raw.items())


IMPACT_PRIOR = _impact_priors()


def impact_prior(rule):
    """1-100 mechanistic prior, or None where the rule carries no prior."""
    return IMPACT_PRIOR.get(rule)


# ---------------------------------------------------------------------------
# Where each rule came from
# ---------------------------------------------------------------------------
# Every finding carries its source so a reviewer can check the claim without
# reading a 9800-word catalogue. Two conventions matter here, and both exist
# because Round 4 of validation found a claim attached to a page that said
# something narrower than the claim:
#
#   1. Where a page backs the MECHANISM but not the specific detector, the
#      entry says so. HW-E22a p24 establishes beta-sheet association and
#      inaccessible N-termini; it names no run lengths and no window sizes.
#      Citing it for "hydrophobic run of 5" would be the Grade-E move this
#      skill is built to catch.
#   2. Where there is no page-level source, the entry carries the source TYPE
#      -- `vendor`, `textbook` -- rather than a page invented to look rigorous.
#      An admitted `vendor` is more useful to a reviewer than a false page.
#
# (citation, catalogue section). Section is None where the rule makes no
# chemistry claim at all.
RULE_SOURCE = {
    'agg.hydrophobic_window':      ('HW-E22a p24 mechanism only; window detector textbook', '1.1'),
    'agg.h_stretch':               ('HW-E22a p24 mechanism only; run detector textbook', '1.1'),
    'agg.beta_branched_run':       ('HW-E22a p24 mechanism only; steric argument textbook', '1.1'),
    'agg.homopolymer_run':         ('HW-E22a p726 - decaalanine, the founding example', '1.1'),
    'agg.no_disruptor_window':     ('textbook - Gly and Pro as the two beta-sheet disruptors', '1.1'),
    'agg.sheet_propensity_window': ('textbook - Chou-Fasman beta-sheet propensity', '1.1'),
    'agg.anchor_zone':             ('HW-E22a p726 "8-10 residues out"; HW-E22b p66 "rarely after 25"', '1.1'),
    'agg.pseudoproline_site':      ('HW-E22a p24, p31; HW-E22b p64', '1.1'),
    'agg.length':                  ('textbook - multiplicative stepwise yield, NOT aggregation', '1.1'),
    'side.aspartimide':            ('GPT p70 - base route piperidine, acid route HF/TFMSA', '1.2'),
    'side.diketopiperazine':       ('HW-E22a p728-729; GPT p63 - C-terminal dipeptide', '1.3'),
    'side.racemization':           ('GPT p57 oxazolone; HW-E22b p665, p668 measured propensity', '1.4'),
    'side.pyroglutamate':          ('GPT p65', '1.5'),
    'side.arg_lactam':             ('GPT p66 - substoichiometric coupling, des-Arg deletion', '1.5'),
    'side.disulfide':              ('textbook - orthogonal protection and a defined oxidation order', '1.5'),
    'side.oxidation':              ('vendor - Met/Trp/Cys drive scavenger choice', '1.5'),
    'stability.deamidation':       ('vendor - Asn-Gly and Asn-Ser motif hotspots', '1.5'),
    'stability.deamidation_cterm': ('vendor - positional; Asx within 3 of the C-terminus', '1.5'),
    'side.cterm_cys':              ('HW-E22a p748 and p751 - elimination and racemisation', '1.5'),
    'seq.nonstandard':             ('input validation - makes no chemistry claim', None),
    'seq.empty':                   ('input validation - makes no chemistry claim', None),
}

CATALOGUE = 'references/factor-catalogue.md'


def rule_source(rule):
    """(citation, catalogue section) for a rule. Never silently empty."""
    return RULE_SOURCE.get(rule, ('UNSOURCED - this rule has no recorded origin', None))


def source_line(rule):
    """One-line provenance for a finding, always naming where to look.

    The catalogue's filename is printed once per report, not once per finding:
    repeating a 38-character path on every line buries the citation it is
    supposed to make findable.
    """
    cite, sect = rule_source(rule)
    if sect:
        # Section first. If the line wraps, the locator a reviewer navigates
        # by must still be on the first line.
        return 'src: catalogue %s | %s' % (sect, cite)
    return 'src: %s' % cite


def _spearman(xs, ys):
    """Rank correlation with mid-ranks for ties. None if undefined."""
    n = len(xs)
    if n < 3:
        return None

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n and v[order[j]] == v[order[i]]:
                j += 1
            mid = (i + j + 1) / 2.0
            for k in range(i, j):
                r[order[k]] = mid
            i = j
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def _print_prior_vs_measured(weights):
    """Where the mechanistic prior and the measured weight disagree.

    This is the point of printing both. The prior is the thing that can be
    wrong -- it is a mechanistic guess -- and a large disagreement is a lead,
    not an embarrassment: it is either a real effect the mechanism missed or an
    artifact of how the outcome was measured.
    """
    pairs = [(r, weights[r], impact_prior(r))
             for r in weights if impact_prior(r) is not None]
    if len(pairs) < 3:
        return
    print()
    print('PRIOR vs MEASURED')
    print('-' * 74)
    rho = _spearman([p[2] for p in pairs], [p[1] for p in pairs])
    if rho is None:
        print('  Rank correlation undefined on %d rules.' % len(pairs))
    else:
        print('  Spearman rho = %+.2f over %d weighted rules.' % (rho, len(pairs)))

    def pct(vals, v):
        return 100.0 * sum(1 for x in vals if x < v) / max(1, len(vals) - 1)

    pv = [p[2] for p in pairs]
    wv = [p[1] for p in pairs]
    # Sort on (-gap, rule) so a tie does not fall to dict iteration order.
    gaps = sorted(((abs(pct(pv, p[2]) - pct(wv, p[1])), p) for p in pairs),
                  key=lambda t: (-t[0], t[1][0]))
    shown = [g for g in gaps if g[0] >= 40.0][:4]
    if not shown:
        print('  No rule disagrees by more than 40 percentile points.')
        return
    print()
    print('  Largest disagreements, by percentile of prior vs of weight:')
    for gap, (r, wt, pr) in shown:
        # The prior is the thing being judged here, so name the verdict on it.
        direction = ('prior too HIGH' if pct(pv, pr) > pct(wv, wt)
                     else 'prior too LOW')
        print('    %-28s prior %3d  weight %5.2f  %s' % (r, pr, wt, direction))
    for line in textwrap.wrap(
            'A prior that over-rates a rule is either a mechanism that does not '
            'reach this outcome measure, or a measurement that cannot see it. '
            'Check which before changing either number.', 70):
        print('  ' + line)


# Weights, when present, are ALWAYS derived from a labelled dataset by
# --derive-weights. None are shipped. See derive_weights().
ACTIVE_WEIGHTS = None       # dict rule -> non-negative float
WEIGHTS_META = None         # provenance of the loaded weights

# A rule must expect at least this many failures among its firing rows before a
# weight derived for it means anything. Below it, the lift is counting noise.
MIN_WEIGHT_POWER = 5.0


def _auc(scores, labels):
    """AUC with failure as the positive class. Ties take the mid-rank."""
    pairs = sorted(zip(scores, labels))
    vals = [p[0] for p in pairs]
    ranks, i = {}, 0
    while i < len(vals):
        j = i
        while j < len(vals) and vals[j] == vals[i]:
            j += 1
        r = (i + j + 1) / 2.0
        for k in range(i, j):
            ranks[k] = r
        i = j
    pos = [ranks[k] for k, (_, l) in enumerate(pairs) if l == 1]
    npos, nneg = len(pos), len(pairs) - len(pos)
    if not npos or not nneg:
        return float('nan')
    return (sum(pos) - npos * (npos + 1) / 2.0) / (npos * nneg)


def _dominant_length(lengths):
    """The single length value holding the largest share of rows, if it is big
    enough to re-check inside. Used to report whether a weighting survives the
    cohort structure rather than riding it."""
    if not lengths:
        return None
    counts = {}
    for L in lengths:
        counts[L] = counts.get(L, 0) + 1
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] >= max(30, 0.2 * len(lengths)) else None


def _lift_weights(fired, labels, min_power=MIN_WEIGHT_POWER):
    """Per-rule weight = lift - 1, with two refusals.

    Returns (weights, untested, inverted).

    Refusal 1, power: a rule expecting fewer than `min_power` failures among its
    firing rows cannot show an effect at any strength. Its lift is noise, so it
    gets no weight rather than a weight derived from three rows.

    Refusal 2, sign: a lift below 1.0 means the rule fires MORE on successes. On
    an MS-derived label that is frequently the DETECTOR -- basic residues ionise
    well in positive-mode ESI, so Arg-containing peptides look purer. Encoding
    that as a negative weight would make the tool advise adding arginine to
    improve a synthesis. It is clamped to neutral and reported instead.
    """
    n = len(labels)
    base = sum(labels) / float(n) if n else 0.0
    rules = {r for fs in fired for r in fs}
    weights, untested, inverted = {}, {}, {}
    for r in sorted(rules):
        idx = [i for i, fs in enumerate(fired) if r in fs]
        f = len(idx)
        nn = n - f
        if f == 0 or nn == 0:
            continue
        fa = sum(labels[i] for i in idx) / float(f)
        fb = (sum(labels) - sum(labels[i] for i in idx)) / float(nn)
        if fb <= 0:
            continue
        lift = fa / fb
        power = f * base
        if power < min_power:
            untested[r] = {'fires': f, 'lift': round(lift, 3),
                           'expected_failures': round(power, 2)}
            continue
        if lift < 1.0:
            inverted[r] = {'fires': f, 'lift': round(lift, 3),
                           'expected_failures': round(power, 2)}
            continue
        weights[r] = round(lift - 1.0, 4)
    return weights, untested, inverted


def sequence_weight_score(rules_fired, weights=None):
    """Sum the weights of the rules that fired. Unweighted rules contribute 0.

    Summing rather than taking the maximum is an empirical choice, not an
    assumption of independence. On the one labelled set available, summing held
    out at AUC 0.706 against 0.681 for the maximum, and only 1 of 171 rule pairs
    exceeded |phi| = 0.5 -- so the double-counting that would justify MAX is not
    present at a level that hurts. Re-check with --derive-weights on your data.
    """
    w = weights if weights is not None else ACTIVE_WEIGHTS
    if not w:
        return None
    return round(sum(w.get(r, 0.0) for r in rules_fired), 4)


def derive_weights(pairs, label_name, failure_value, folds=5, seeds=5,
                   min_power=MIN_WEIGHT_POWER):
    """Derive per-rule weights from labelled data and say what they are worth.

    The weights are fitted on all rows; the AUC reported with them is NOT. It is
    the mean over `seeds` repeats of `folds`-fold cross-validation, deriving on
    the training folds and scoring the held-out fold, because a weight scored on
    the rows that produced it always looks better than it is.
    """
    fired, labels, lengths, severities = [], [], [], []
    for sq, lab in pairs:
        _, findings = scan_sequence(sq)
        fired.append(set(f.rule for f in findings))
        severities.append([f.severity for f in findings])
        labels.append(1 if str(lab).strip() == str(failure_value) else 0)
        lengths.append(len(sq))
    n = len(labels)
    nfail = sum(labels)
    if n == 0 or nfail == 0 or nfail == n:
        return None

    weights, untested, inverted = _lift_weights(fired, labels, min_power)

    # held-out performance
    aucs, aucs_in = [], []
    strat = _dominant_length(lengths)
    idx_in = [i for i, L in enumerate(lengths) if L == strat] if strat else []
    for seed in range(seeds):
        rnd = random.Random(seed)
        order = list(range(n))
        rnd.shuffle(order)
        part = [order[i::folds] for i in range(folds)]
        sc = [0.0] * n
        for k in range(folds):
            test = set(part[k])
            tr = [i for i in range(n) if i not in test]
            w, _, _ = _lift_weights([fired[i] for i in tr],
                                    [labels[i] for i in tr], min_power)
            for i in part[k]:
                sc[i] = sum(w.get(r, 0.0) for r in fired[i])
        aucs.append(_auc(sc, labels))
        if len(idx_in) > 30 and 0 < sum(labels[i] for i in idx_in) < len(idx_in):
            aucs_in.append(_auc([sc[i] for i in idx_in],
                                [labels[i] for i in idx_in]))
    mean = lambda v: sum(v) / float(len(v)) if v else None
    sd = lambda v: ((sum((x - mean(v)) ** 2 for x in v) / len(v)) ** 0.5) if v else None

    # The thing a weight has to beat: the severity tiers the scanner assigns from
    # mechanism alone. Recomputed here from the same scan, not re-scanned.
    tier = [float(max([SEV_ORDER[x] for x in sev] or [0])) for sev in severities]

    return {
        'derived_from': None,
        'label_column': label_name,
        'failure_value': str(failure_value),
        'n': n,
        'failures': nfail,
        'base_rate': round(nfail / float(n), 4),
        'min_power': min_power,
        'weights': weights,
        'withheld_untested': untested,
        'withheld_inverted': inverted,
        'held_out_auc': (None if mean(aucs) is None else round(mean(aucs), 4)),
        'held_out_auc_sd': (None if sd(aucs) is None else round(sd(aucs), 4)),
        'held_out_auc_in_stratum': (None if mean(aucs_in) is None
                                    else round(mean(aucs_in), 4)),
        'stratum': strat,
        'baseline_auc_severity_tier': round(_auc(tier, labels), 4),
        'cv': {'folds': folds, 'seeds': seeds},
    }


# Which Nalpha-protection strategy a rule belongs to.
#
#   'any'   the mechanism does not depend on how the Nalpha group is removed
#   'fmoc'  the mechanism REQUIRES base-mediated Fmoc removal (piperidine)
#   'boc'   the mechanism requires acid-mediated Boc removal (TFA each cycle)
#
# The honest finding from classifying these: almost every SEQUENCE-detectable
# liability is strategy-independent. What differs between Fmoc/tBu and Boc/Bzl is the
# MITIGATION and the MAGNITUDE, not whether the sequence is at risk. Only the rules
# below carry a mechanism that names piperidine or TFA, and there are no Boc-exclusive
# sequence rules at all -- Boc's own hazards (trifluoroacetylation from residual TFA,
# the HF/TFMSA cleavage route to aspartimide) are process-level and invisible to a
# sequence scan. See references/factor-catalogue.md, "Which factors are Fmoc-specific".
RULE_CHEMISTRY = {
    'side.cterm_cys':   'fmoc',   # piperidine adds to the dehydroalanine; racemisation
                                  # is promoted by REPETITIVE Fmoc removal (HW-E22a
                                  # p748 and p751, sections 4.3.2.2.7.1 and .7.5)
}

# Deliberately NOT in the map above: rules the sources grade by strategy but which exist
# in both. Filtering these on --chemistry would hide a real hazard.
#
#   side.diketopiperazine  "much more severe in Fmoc chemistry, where secondary amines
#                          are used to deprotect the Fmoc group and cyclization-cleavage
#                          proceeds during the deprotection step" (HW-E22a p728-729)
#   side.aspartimide       base route (piperidine) vs acid route (HF/TFMSA) - GPT p70
#                          lists promoters of both; the motif is at risk either way
#
# A grading is a statement about MAGNITUDE, not existence. It belongs in the finding
# text and the catalogue, not in a filter.


def rule_chemistry(rule):
    return RULE_CHEMISTRY.get(rule, 'any')


# Set from --chemistry. Findings whose rule does not apply to the selected strategy are
# withheld, and the report says how many were withheld rather than hiding the filter.
ACTIVE_CHEMISTRY = 'any'

BOC_PROCESS_ONLY = [
    "trifluoroacetylation: residual TFA from Nalpha-deprotection is activated by diimide "
    "reagents and caps the chain irreversibly; quaternary ammonium groups on chloromethyl "
    "resins bind TFA strongly and make it worse",
    "aspartimide via the ACID route (HF, TFMSA, 6N HCl) rather than the base route",
    "HF / TFMSA final cleavage and its own side reactions",
]


class Finding:
    __slots__ = ('rule', 'severity', 'message', 'positions')

    def __init__(self, rule, severity, message, positions=None):
        self.rule = rule
        self.severity = severity
        self.message = message
        self.positions = positions or []

    def as_dict(self):
        return {'rule': self.rule, 'severity': self.severity,
                'message': self.message, 'positions': self.positions,
                'consequence': rule_consequence(self.rule),
                'impact_prior': impact_prior(self.rule),
                'source': rule_source(self.rule)[0],
                'catalogue_section': rule_source(self.rule)[1]}


# ---------------------------------------------------------------- rules

def longest_run(seq, members):
    """Return (length, start_index_1based) of the longest run of residues in `members`."""
    best = best_start = 0
    cur = cur_start = 0
    for i, aa in enumerate(seq):
        if aa in members:
            if cur == 0:
                cur_start = i
            cur += 1
            if cur > best:
                best, best_start = cur, cur_start
        else:
            cur = 0
    return best, best_start + 1


def longest_homopolymer(seq):
    """Return (length, start_index_1based) of the longest run of one identical residue."""
    best = best_start = 0
    i = 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        if j - i > best:
            best, best_start = j - i, i
        i = j
    return best, best_start + 1


def window_means(seq, scale, w=5):
    """Mean scale value over every window of width w. Returns list of (start_1based, mean)."""
    if len(seq) < w:
        vals = [scale.get(a, 0.0) for a in seq]
        return [(1, sum(vals) / len(vals))] if vals else []
    out = []
    for i in range(len(seq) - w + 1):
        chunk = seq[i:i + w]
        out.append((i + 1, sum(scale.get(a, 0.0) for a in chunk) / w))
    return out


def check_validity(seq):
    f = []
    if not seq:
        f.append(Finding('seq.empty', 'CRITICAL', 'Empty sequence'))
        return f
    bad = sorted({a for a in seq if a not in STANDARD_AA})
    if bad:
        f.append(Finding('seq.nonstandard', 'HIGH',
                         'Non-standard residue letters: %s. Descriptor scales are undefined '
                         'for these; they silently contribute 0 to every hydrophobicity mean.'
                         % ', '.join(bad)))
    return f


def check_aggregation(seq):
    """Chain-assembly difficulty: beta-sheet association makes termini inaccessible."""
    f = []
    n = len(seq)

    run, pos = longest_run(seq, ALIPHATIC_H)
    if run >= 5:
        f.append(Finding('agg.h_stretch', 'CRITICAL',
                         'Aliphatic-hydrophobic run of %d (I/L/M/V) at position %d. Strong '
                         'on-resin aggregation risk; expect incomplete couplings through '
                         'this region.' % (run, pos), [pos]))
    elif run >= 3:
        f.append(Finding('agg.h_stretch', 'HIGH' if run == 4 else 'MEDIUM',
                         'Aliphatic-hydrophobic run of %d (I/L/M/V) at position %d.'
                         % (run, pos), [pos]))

    bb, bpos = longest_run(seq, BETA_BRANCHED)
    if bb >= 3:
        f.append(Finding('agg.beta_branched_run', 'HIGH',
                         'Run of %d beta-branched residues (I/V/T) at position %d. Sterically '
                         'hindered couplings; extended coupling time or double coupling '
                         'indicated.' % (bb, bpos), [bpos]))

    wins = window_means(seq, KD, 5)
    if wins:
        start, mx = max(wins, key=lambda t: t[1])
        if mx >= 2.5:
            f.append(Finding('agg.hydrophobic_window', 'HIGH',
                             'Hydrophobic 5-residue window (mean Kyte-Doolittle %.2f) at '
                             'position %d: %s' % (mx, start, seq[start - 1:start + 4]),
                             [start]))
        elif mx >= 1.8:
            f.append(Finding('agg.hydrophobic_window', 'MEDIUM',
                             'Moderately hydrophobic window (mean KD %.2f) at position %d: %s'
                             % (mx, start, seq[start - 1:start + 4]), [start]))

    if n >= 30:
        f.append(Finding('agg.length', 'HIGH',
                         'Length %d. Cumulative stepwise yield dominates at this length; '
                         'consider fragment condensation or ligation.' % n))
    elif n >= 20:
        f.append(Finding('agg.length', 'MEDIUM',
                         'Length %d. Cumulative stepwise yield loss grows with length.' % n))

    # --- backbone regularity: catches poly-Ala, which the ILMV run rule cannot see ----
    homo, hpos = longest_homopolymer(seq)
    if homo >= 5:
        f.append(Finding('agg.homopolymer_run', 'CRITICAL' if homo >= 8 else 'HIGH',
                         'Run of %d identical residues (%s) at position %d. Maximal backbone '
                         'regularity with no disruption; homopolymer stretches of small '
                         'residues aggregate even when not hydrophobic.'
                         % (homo, seq[hpos - 1], hpos), [hpos]))

    # Regularity alone is not enough: aggregation needs regular backbone AND poor
    # solvation. A disruptor-free stretch of charged residues (e.g. EEKKEEKKEEKK) is
    # highly soluble and does not aggregate, so gate on charge density.
    dfree, dpos = longest_run(seq, STANDARD_AA - SHEET_DISRUPTOR)
    if dfree >= 10:
        stretch = seq[dpos - 1:dpos - 1 + dfree]
        charged_frac = sum(1 for a in stretch if a in 'DEKR') / len(stretch)
        if charged_frac < 0.40:
            f.append(Finding('agg.no_disruptor_window', 'HIGH' if dfree >= 14 else 'MEDIUM',
                             'Stretch of %d residues from position %d with no Gly or Pro and '
                             'only %.0f%% charged. Neither beta-sheet disruptor is present and '
                             'solvation is not assured, so the backbone is free to adopt '
                             'regular extended structure.'
                             % (dfree, dpos, 100 * charged_frac), [dpos]))

    pw = window_means(seq, P_BETA, 6)
    if pw:
        pstart, pmax = max(pw, key=lambda t: t[1])
        if pmax >= 1.30:
            f.append(Finding('agg.sheet_propensity_window', 'MEDIUM',
                             'High beta-sheet propensity over 6 residues (mean P-beta %.2f) at '
                             'position %d: %s. Independent of hydrophobicity - the two '
                             'dissociate for Ala, Thr and Gln.'
                             % (pmax, pstart, seq[pstart - 1:pstart + 5]), [pstart]))

    # --- anchored position: risk is reported as a WINDOW measured from the resin --------
    # Houben-Weyl E22: "the critical region was the zone about 8-10 residues out from the
    # resin"; "the synthesis will rarely collapse after 25 residues". Aggregation risk is
    # NON-MONOTONE in length, so this is indexed from the C-terminal anchor, not global.
    if n >= 8:
        lo_i, hi_i = max(0, n - 25), n - 8   # residues 8..25 out from the C-terminal anchor
        zone = seq[lo_i:hi_i]
        if zone:
            zh = sum(1 for a in zone if a in ALIPHATIC_H or a in BETA_BRANCHED)
            frac = zh / len(zone)
            zd = sum(1 for a in zone if a in SHEET_DISRUPTOR)
            if frac >= 0.40 and zd == 0:
                f.append(Finding('agg.anchor_zone', 'HIGH',
                                 'Collapse zone (residues 8-%d from the C-terminal anchor, '
                                 '"%s") is %.0f%% hydrophobic/beta-branched with no Gly or '
                                 'Pro. This is the window the literature reports aggregation '
                                 'onset in; position is measured from the resin, not globally.'
                                 % (min(25, n), zone, 100 * frac), [lo_i + 1]))
            elif frac >= 0.40:
                f.append(Finding('agg.anchor_zone', 'MEDIUM',
                                 'Collapse zone (residues 8-%d from the C-terminal anchor) is '
                                 '%.0f%% hydrophobic/beta-branched.'
                                 % (min(25, n), 100 * frac), [lo_i + 1]))

    # Liability AND repair site, which are the same fact seen twice. As Ser(tBu)/Thr(tBu)
    # these are reported among the strongest aggregation promoters -- the tBu ether behaves
    # aliphatically -- and they are also the only positions where a pseudoproline dipeptide
    # can be installed. So this is the most actionable finding the scanner emits: rank these
    # positions and substitute the top one. Reported at MEDIUM so it surfaces by default.
    if run >= 3:
        lo, hi = max(1, pos - 2), min(n, pos + run + 1)
        sites = [i for i in range(lo, hi + 1) if seq[i - 1] in PSEUDOPRO_PRECURSOR]
        if sites:
            f.append(Finding('agg.pseudoproline_site', 'MEDIUM',
                             'Ser/Thr/Cys at position(s) %s sits in or beside the difficult '
                             'region. This is BOTH a liability and the repair site: as '
                             'Ser(tBu)/Thr(tBu) these residues promote aggregation, and they '
                             'are the only positions where a pseudoproline dipeptide can be '
                             'installed to disrupt beta-sheet association. Substituting the '
                             'top-ranked one is the highest-value intervention available.'
                             % ', '.join(map(str, sites)), sites))
    return f


def check_side_reactions(seq):
    f = []
    n = len(seq)

    # Aspartimide: Asp-Xaa, graded by the following residue.
    #
    # In Fmoc chemistry the driver is CUMULATIVE base exposure: the chain is deprotected
    # once per coupling, so an Asp installed early (near the C-terminal anchor) sits through
    # every remaining piperidine cycle, while one near the N-terminus sees almost none.
    # Chains are built C-to-N, so residue i is installed at cycle i and thereafter sees
    # (n - i) further deprotections. That positional term is Fmoc-specific; the acid route
    # in Boc chemistry has no equivalent per-cycle accumulation.
    for i in range(n - 1):
        if seq[i] == 'D':
            nxt = seq[i + 1]
            if nxt in ASPARTIMIDE:
                sev, mark = ASPARTIMIDE[nxt]
                cycles = n - (i + 1)
                f.append(Finding('side.aspartimide', sev,
                                 'Asp-%s at position %d (sensitivity %s). Cumulative '
                                 'piperidine exposure %s: this Asp sits through ~%d further '
                                 'Fmoc-removal cycles out of %d.'
                                 % (nxt, i + 1, mark,
                                    'HIGH' if cycles >= n * 0.6 else 'moderate',
                                    cycles, n - 1),
                                 [i + 1]))

    # Pyroglutamate from N-terminal Gln.
    if seq and seq[0] == 'Q':
        f.append(Finding('side.pyroglutamate', 'HIGH',
                         'N-terminal Gln. Cyclises to pyroglutamate, capping the chain.', [1]))
    elif seq and seq[0] == 'E':
        f.append(Finding('side.pyroglutamate', 'LOW',
                         'N-terminal Glu. Lower but non-zero pyroglutamate risk.', [1]))

    # Diketopiperazine: C-terminal dipeptide cyclises and cleaves the chain off the resin.
    if n >= 2:
        c1, c2 = seq[-1], seq[-2]
        if c1 == 'P' or c2 == 'P':
            f.append(Finding('side.diketopiperazine', 'HIGH',
                             'Pro at C-terminal position %d. DKP cyclisation cleaves the '
                             'chain off the resin - a loss, not an impurity. Occurs in both '
                             'strategies but "much more severe in Fmoc chemistry" (HW-E22a '
                             'p728-729), where it runs inside the deprotection step itself. '
                             'Use 2-chlorotrityl resin; see catalogue 1.3 for alternatives.'
                             % (n if c1 == 'P' else n - 1),
                             [n if c1 == 'P' else n - 1]))
        elif 'G' in (c1, c2):
            f.append(Finding('side.diketopiperazine', 'MEDIUM',
                             'Gly in the C-terminal dipeptide (%s%s). Flexible C-terminus '
                             'raises DKP risk.' % (c2, c1), [n - 1]))

    # Racemization-prone residues.
    for aa, label in (('H', 'His'), ('C', 'Cys')):
        pos = [i + 1 for i, a in enumerate(seq) if a == aa]
        if pos:
            f.append(Finding('side.racemization', 'MEDIUM',
                             '%s at position(s) %s. Prone to epimerisation under base-mediated '
                             'activation.' % (label, ', '.join(map(str, pos))), pos))

    # Arg: delta-lactam during activation -> des-Arg deletion peptides.
    rpos = [i + 1 for i, a in enumerate(seq) if a == 'R']
    if len(rpos) >= 2:
        f.append(Finding('side.arg_lactam', 'INFO',
                         '%d Arg residues at %s. delta-lactam formation during activation can '
                         'give des-Arg deletions; recoupling is commonly required. CAUTION: if '
                         'the outcome measure derives from positive-mode MS, Arg content '
                         'inflates apparent purity (basic residues ionise well), so this rule '
                         'can correlate with SUCCESS. Calibrate before using it as a signal.'
                         % (len(rpos), ', '.join(map(str, rpos))), rpos))
    elif rpos:
        f.append(Finding('side.arg_lactam', 'INFO',
                         'Arg at position %d; watch for des-Arg deletion.' % rpos[0], rpos))

    # C-terminal Cys ester: two Fmoc-specific hazards on the same residue, both reported
    # in the Fmoc chapter of the reference literature and both driven by piperidine.
    #   (1) base-catalysed elimination of the protected sulfhydryl gives dehydroalanine,
    #       which then adds piperidine -- a reaction "specific to C-terminal esters of Cys"
    #   (2) racemisation of that Cys is "promoted by repetitive Fmoc removal", so the risk
    #       accumulates with the number of cycles, i.e. with chain length
    # Trt side-chain protection largely avoids (1); Acm does not.
    if n and seq[-1] == 'C':
        f.append(Finding('side.cterm_cys', 'HIGH' if n >= 12 else 'MEDIUM',
                         'Cys at the C-terminus (position %d), anchored as an ester. Two '
                         'Fmoc-specific hazards: base-catalysed elimination to '
                         'dehydroalanine followed by piperidine addition, and racemisation '
                         'promoted by REPETITIVE Fmoc removal - so risk grows with the ~%d '
                         'deprotection cycles this residue will see. Trt side-chain '
                         'protection largely avoids the elimination; Acm does not. Consider '
                         'anchoring through the side chain instead.' % (n, n - 1), [n]))

    # Cys pairs: disulfide strategy needed.
    cpos = [i + 1 for i, a in enumerate(seq) if a == 'C']
    if len(cpos) >= 2:
        f.append(Finding('side.disulfide', 'MEDIUM',
                         '%d Cys residues at %s. Orthogonal protection and a defined oxidation '
                         'order are needed.' % (len(cpos), ', '.join(map(str, cpos))), cpos))

    # Oxidation-sensitive residues affect cleavage cocktail choice.
    ox = [(i + 1, a) for i, a in enumerate(seq) if a in 'MWC']
    if ox:
        f.append(Finding('side.oxidation', 'INFO',
                         'Oxidation-sensitive residues (%s). Scavenger choice at cleavage '
                         'matters. Fires on a large fraction of typical sets, so it is a '
                         'protocol note rather than a discriminating signal.'
                         % ', '.join('%s%d' % (a, p) for p, a in ox)))

    # Deamidation. Both a motif effect and a POSITIONAL effect: the same Gln has been
    # reported to deamidate at 3 residues from the C-terminus and not at 3 from the
    # N-terminus, so proximity to the C-terminus is a signal in its own right.
    for m in re.finditer('N(?=[GS])', seq):
        f.append(Finding('stability.deamidation', 'LOW',
                         'Asn-%s at position %d. Classic deamidation hotspot.'
                         % (seq[m.start() + 1], m.start() + 1), [m.start() + 1]))
    tail = [(i + 1, a) for i, a in enumerate(seq) if a in 'NQ' and n - i <= 3]
    if tail:
        f.append(Finding('stability.deamidation_cterm', 'MEDIUM',
                         'Asn/Gln within 3 residues of the C-terminus (%s). Deamidation is '
                         'position-dependent, not only motif-dependent: the same residue can '
                         'deamidate near the C-terminus and not near the N-terminus. A '
                         'C-terminal Asx-alpha-amide is especially susceptible.'
                         % ', '.join('%s%d' % (a, p) for p, a in tail),
                         [p for p, _ in tail]))
    return f


def scan_sequence(seq):
    seq = (seq or '').strip().upper()
    findings = check_validity(seq)
    if any(f.rule == 'seq.empty' for f in findings):
        return seq, findings
    findings += check_aggregation(seq)
    findings += check_side_reactions(seq)
    # Chemistry filter. Applied here so scan, calibration and selftest all respect it.
    if ACTIVE_CHEMISTRY != 'any':
        findings = [f for f in findings
                    if rule_chemistry(f.rule) in ('any', ACTIVE_CHEMISTRY)]
    findings.sort(key=lambda f: -SEV_ORDER[f.severity])
    return seq, findings


def baseline_features(seq):
    """The two features the source paper showed actually predict (AUC 0.773 combined)."""
    if not seq:
        return {}
    jan = [JANIN.get(a, 0.0) for a in seq]
    kd = [KD.get(a, 0.0) for a in seq]
    h_run, _ = longest_run(seq, ALIPHATIC_H)
    return {
        'length': len(seq),
        'janin_mean': round(sum(jan) / len(jan), 4),
        'kd_mean': round(sum(kd) / len(kd), 4),
        'h_stretch': h_run,
    }


# ---------------------------------------------------------------- calibration

def auc_rank(scores, labels):
    """Rank-based AUC for predicting label==1. Ties get average ranks."""
    pairs = sorted(zip(scores, labels))
    n = len(pairs)
    rk = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + j + 1) / 2.0
        for k in range(i, j):
            rk[k] = avg
        i = j
    pos = sum(1 for _, l in pairs if l == 1)
    neg = n - pos
    if pos < 3 or neg < 3:
        return None
    s = sum(rk[k] for k in range(n) if pairs[k][1] == 1)
    return (s - pos * (pos + 1) / 2.0) / (pos * neg)


CONT_FEATURES = ('length', 'janin_mean', 'kd_mean', 'h_stretch', 'max_kd_window')


def _cont(seq):
    ft = baseline_features(seq)
    w = window_means(seq, KD, 5)
    ft['max_kd_window'] = round(max(v for _, v in w), 4) if w else 0.0
    return ft


def calibrate(pairs, label_name, failure_value):
    """pairs: list of (sequence, raw_label). Derive rule lift and feature AUC on THIS data."""
    data = []
    for seq, raw in pairs:
        seq = (seq or '').strip().upper()
        if not seq:
            continue
        fail = 1 if str(raw).strip() == str(failure_value) else 0
        _, findings = scan_sequence(seq)
        data.append((seq, fail, {f.rule for f in findings}, _cont(seq)))

    n = len(data)
    nfail = sum(d[1] for d in data)
    print('=' * 74)
    print('CALIBRATION ON THIS DATASET')
    print('=' * 74)
    print('n = %d   outcome column = %r   value counted as failure = %r'
          % (n, label_name, failure_value))
    if not nfail or nfail == n:
        print('\nAll rows have the same outcome. Cannot calibrate.')
        print('Check --failure-value against the actual column values.')
        return
    print('failures = %d (%.1f%%)   successes = %d' % (nfail, 100.0 * nfail / n, n - nfail))
    print()
    print('Lift = P(failure | rule fires) / P(failure | it does not). 1.0 = no signal.')
    print('Below 1.0 means the rule fires MORE often on successes - investigate why.')
    print()
    base = nfail / n
    print('%-26s %5s %9s %9s %7s %s' %
          ('RULE', 'fires', 'fail|fire', 'fail|not', 'lift', 'power'))
    print('-' * 72)
    rows = []
    skipped = []
    for rule in sorted(RULE_CATEGORY):
        fires = [d for d in data if rule in d[2]]
        rest = [d for d in data if rule not in d[2]]
        if not fires or not rest:
            skipped.append((rule, len(fires), 'never fires' if not fires else 'always fires'))
            continue
        a = sum(d[1] for d in fires) / len(fires)
        b = sum(d[1] for d in rest) / len(rest)
        # Expected failures among the firing rows under the null. Below ~10 the lift is
        # dominated by counting noise and the rule is UNTESTED on this data, not refuted.
        exp_fail = len(fires) * base
        rows.append((a / b if b else float('inf'), rule, len(fires), a, b, exp_fail))
    for lift, rule, nf, a, b, exp in sorted(rows, reverse=True):
        if exp < 5:
            tag = 'UNTESTED (exp. %.1f failures)' % exp
        elif exp < 10:
            tag = 'weak (exp. %.1f failures)' % exp
        else:
            tag = ''
        print('%-26s %5d %9.3f %9.3f %7.2f %s' % (rule, nf, a, b, lift, tag))
    for rule, nf, why in skipped:
        print('%-26s %5d %9s %9s %7s %s' % (rule, nf, '-', '-', '-', why))
    print()
    print('power: expected failures among the firing rows under the null (fires x base rate).')
    print('A rule marked UNTESTED could not have shown an effect on this data at any')
    print('strength. That is a statement about the dataset, not about the chemistry --')
    print('do not read it as the rule being disproved.')

    # Do the severity tiers mean anything on this data? The tiers are assigned from
    # mechanism, so whether they rank risk is an empirical question, not a given. A tier
    # whose failure rate sits at or below the base rate is not a risk tier, whatever its
    # name says -- and that is a reason to change where you set --min-severity, not a
    # reason to relabel the rules.
    print()
    print('SEVERITY TIERS — measured, not assumed')
    print('%-10s %6s %6s %10s %8s' % ('worst tier', 'n', 'fail', 'fail rate', 'vs base'))
    print('-' * 46)
    inv = {v: k for k, v in SEV_ORDER.items()}
    tiers = {}
    for seq, fail, rules, _ in data:
        _, findings = scan_sequence(seq)
        worst = max((SEV_ORDER[x.severity] for x in findings), default=0)
        b = tiers.setdefault(inv[worst], [0, 0])
        b[0] += 1
        b[1] += fail
    for t in ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'INFO'):
        if t in tiers:
            cnt, fl = tiers[t]
            rate = fl / cnt
            mark = '%.2fx' % (rate / base) if base else '-'
            flag = '' if rate > base else '   <- at or below base rate'
            print('%-10s %6d %6d %10.3f %8s%s' % (t, cnt, fl, rate, mark, flag))
    print('%-10s %6d %6d %10.3f' % ('(all)', n, nfail, base))
    print()
    print('Set --min-severity to the lowest tier whose rate is clearly above the base rate.')

    labels = [d[1] for d in data]
    print()
    print('%-16s %9s %8s %7s %s' % ('FEATURE', 'AUC(fail)', 'distinct', 'zeros', 'note'))
    print('-' * 62)
    for f in CONT_FEATURES:
        vals = [d[3].get(f, 0) for d in data]
        a = auc_rank(vals, labels)
        distinct = len(set(vals))
        zfrac = sum(1 for v in vals if v == 0) / len(vals)
        # A feature that is constant, near-constant, or mostly zero cannot carry signal on
        # this data whatever its mechanism. Anchored-window features are the usual
        # casualty: a window measured 8-25 residues from one terminus is only a few
        # residues wide on short peptides, and empty on the shortest.
        note = ''
        if distinct <= 2:
            note = 'DEGENERATE (near-constant here)'
        elif zfrac >= 0.30:
            note = 'DEGENERATE (%.0f%% zero)' % (100 * zfrac)
        elif distinct < 8:
            note = 'coarse (%d levels)' % distinct
        print('%-16s %9s %8d %6.0f%% %s'
              % (f, '%.4f' % a if a is not None else 'n/a', distinct, 100 * zfrac, note))
    print()
    print('A DEGENERATE feature has too little variation on this data to show an effect.')
    print('Check the definition against the data range before concluding anything: an')
    print('anchored window needs peptides long enough for the window to exist.')

    # --- cohort-confound check -------------------------------------------------
    by_len = {}
    for seq, fail, _, _ in data:
        c = by_len.setdefault(len(seq), [0, 0])
        c[0] += 1
        c[1] += fail
    worst = max(by_len.items(), key=lambda kv: kv[1][1])
    L, (ln, lf) = worst
    share_fail = lf / nfail
    share_rows = ln / n
    print()
    print('COHORT CHECK')
    print('-' * 27)
    print('%-16s %6s %6s %9s' % ('length', 'n', 'fail', 'fail rate'))
    for k in sorted(by_len):
        c = by_len[k]
        print('%-16d %6d %6d %9.3f' % (k, c[0], c[1], c[1] / c[0]))
    # Two different things make length do structural work, and they need separate tests.
    #   (a) ONE length value dominates both rows and failures -> a distinct sub-library.
    #   (b) failure rate climbs MONOTONICALLY across lengths -> no single value dominates,
    #       but length still carries most of the signal. A check written only for (a)
    #       stays silent on a relationship running from 5% to 76%.
    dominant = share_fail >= 0.40 and share_rows >= 0.20

    # (b): split into length quartiles by row count and compare failure rates.
    ordered = sorted(data, key=lambda d: len(d[0]))
    q = max(1, len(ordered) // 4)
    bands = [ordered[0:q], ordered[q:2 * q], ordered[2 * q:3 * q], ordered[3 * q:]]
    bands = [b for b in bands if len(b) >= 10]
    rates = [(len(b[0][0]), len(b[-1][0]), sum(d[1] for d in b) / len(b), len(b))
             for b in bands]
    gradient = False
    if len(rates) >= 3:
        lo = min(r[2] for r in rates)
        hi = max(r[2] for r in rates)
        gradient = hi >= 0.10 and (lo == 0.0 or hi / lo >= 2.5)

    print()
    if dominant:
        print('WARNING: length %d holds %.0f%% of all failures and %.0f%% of all rows.'
              % (L, 100 * share_fail, 100 * share_rows))
        print('That is a distinct sub-library, not a chain-length effect.')
    if gradient:
        print('WARNING: failure rate varies strongly across length bands:')
        for a, b, rate, cnt in rates:
            print('    len %2d-%-2d  n=%-5d  fail rate %.3f' % (a, b, cnt, rate))
        print('Length carries much of the signal even though no single value dominates.')

    if dominant or gradient:
        # Stratify on whichever structure fired: the dominant value, else the largest band.
        if dominant:
            sub = [d for d in data if len(d[0]) == L]
            label = 'length == %d' % L
        else:
            sub = max(bands, key=len)
            label = 'len %d-%d' % (len(sub[0][0]), len(sub[-1][0]))
        sl = [d[1] for d in sub]
        print()
        print('Any feature correlated with length may be acting as a cohort indicator')
        print('rather than a chemical signal. Re-checking within %s (n=%d):'
              % (label, len(sub)))
        print()
        print('  %-16s %9s %9s' % ('FEATURE', 'AUC all', 'AUC in-stratum'))
        print('  ' + '-' * 38)
        for f in CONT_FEATURES:
            a_all = auc_rank([d[3].get(f, 0) for d in data], labels)
            a_sub = auc_rank([d[3].get(f, 0) for d in sub], sl)
            print('  %-16s %9s %9s'
                  % (f, '%.4f' % a_all if a_all is not None else 'n/a',
                     '%.4f' % a_sub if a_sub is not None else 'n/a'))
        print()
        print('  A feature whose AUC collapses in-stratum was riding the cohort.')
        print('  A feature that holds up is measuring something real.')
    else:
        print('No single length dominates the failures, and failure rate does not')
        print('vary strongly across length bands. No cohort warning.')


# ---------------------------------------------------------------- input

SEQ_COL_HINTS = ('peptide_seq', 'sequence', 'peptide', 'seq', 'aa_sequence')
SEQ_RE = re.compile(r'^[ACDEFGHIKLMNPQRSTVWYacdefghiklmnpqrstvwy]{4,}$')

# Words that pass SEQ_RE but are header labels, not peptides. "peptide" is seven valid
# one-letter codes; so are "label", "data", "test", "train", "file", "nan", "na".
HEADER_WORDS = {'peptide', 'peptides', 'label', 'labels', 'seq', 'sequence', 'sequences',
                'data', 'test', 'train', 'val', 'valid', 'id', 'name', 'index', 'file',
                'nan', 'na', 'null', 'none', 'true', 'false', 'class', 'target', 'y'}


def _is_sequence(v):
    v = str(v).strip()
    return bool(SEQ_RE.match(v)) and v.lower() not in HEADER_WORDS


def _looks_like_sequences(values):
    vals = [str(v).strip() for v in values if v is not None and str(v).strip()]
    if not vals:
        return 0.0
    return sum(1 for v in vals if _is_sequence(v)) / len(vals)


def load_sequences(path, column=None, sep=None):
    ext = os.path.splitext(path)[1].lower()

    if ext in ('.fa', '.fasta', '.faa'):
        seqs, cur = [], []
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                line = line.strip()
                if line.startswith('>'):
                    if cur:
                        seqs.append(''.join(cur))
                        cur = []
                elif line:
                    cur.append(line)
        if cur:
            seqs.append(''.join(cur))
        return seqs, 'FASTA'

    if ext in ('.xlsx', '.xlsm', '.xltx'):
        try:
            from openpyxl import load_workbook
        except ImportError:
            sys.exit('openpyxl required to read %s' % ext)
        wb = load_workbook(path, read_only=True, data_only=True)
        # Pass 1: pick the best (sheet, column) from a sample of rows.
        best_score, best_sheet, best_col = 0.0, None, None
        for ws in wb.worksheets:
            sample = [r for _, r in zip(range(400), ws.iter_rows(values_only=True))]
            if not sample:
                continue
            for c in range(max(len(r) for r in sample)):
                score = _looks_like_sequences([r[c] for r in sample if c < len(r)])
                if score > best_score:
                    best_score, best_sheet, best_col = score, ws.title, c
        if best_score < 0.3 or best_sheet is None:
            wb.close()
            return [], None
        # Pass 2: read EVERY row of that column, so nothing is silently truncated.
        ws = wb[best_sheet]
        seqs = []
        for row in ws.iter_rows(values_only=True):
            if best_col < len(row) and row[best_col] is not None:
                v = str(row[best_col]).strip()
                if _is_sequence(v):
                    seqs.append(v)
        wb.close()
        return seqs, '%s!col%d' % (best_sheet, best_col + 1)

    # Delimited text
    with open(path, 'r', encoding='utf-8', errors='replace', newline='') as fh:
        sample = fh.read(8192)
        fh.seek(0)
        if sep is None:
            try:
                sep = _csv.Sniffer().sniff(sample, delimiters=';,\t|').delimiter
            except Exception:
                sep = ';' if sample.count(';') > sample.count(',') else ','
        reader = _csv.reader(fh, delimiter=sep)
        rows = list(reader)

    if not rows:
        return [], None
    header, body = rows[0], rows[1:]
    header = [h.strip().strip('"') for h in header]

    idx = None
    if column:
        if column not in header:
            sys.exit('Column %r not in header: %s' % (column, header))
        idx = header.index(column)
    else:
        for hint in SEQ_COL_HINTS:
            for i, h in enumerate(header):
                if h.lower() == hint:
                    idx = i
                    break
            if idx is not None:
                break
    if idx is None:
        scores = []
        for i in range(len(header)):
            col = [r[i] for r in body[:400] if i < len(r)]
            scores.append((_looks_like_sequences(col), i))
        scores.sort(reverse=True)
        if not scores or scores[0][0] < 0.3:
            return [], None
        idx = scores[0][1]

    seqs = [r[idx].strip().strip('"') for r in body if idx < len(r) and r[idx].strip()]
    return seqs, header[idx]


def load_pairs(path, seq_column, label_column, sep=None):
    """Return [(sequence, raw_label)] from a delimited file or spreadsheet."""
    ext = os.path.splitext(path)[1].lower()

    if ext in ('.xlsx', '.xlsm', '.xltx'):
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True, data_only=True)
        out = []
        for ws in wb.worksheets:
            rows = list(ws.iter_rows(values_only=True))
            for hdr_i, hdr in enumerate(rows[:5]):
                cells = [str(c).strip() if c is not None else '' for c in hdr]
                if label_column in cells and (seq_column is None or seq_column in cells):
                    li = cells.index(label_column)
                    si = cells.index(seq_column) if seq_column else next(
                        (i for i, c in enumerate(cells) if c.lower() in SEQ_COL_HINTS), 0)
                    for r in rows[hdr_i + 1:]:
                        if si < len(r) and li < len(r) and r[si] and r[li] is not None:
                            v = str(r[si]).strip()
                            if _is_sequence(v):
                                out.append((v, r[li]))
                    wb.close()
                    return out
        wb.close()
        return []

    with open(path, 'r', encoding='utf-8', errors='replace', newline='') as fh:
        sample = fh.read(8192)
        fh.seek(0)
        if sep is None:
            try:
                sep = _csv.Sniffer().sniff(sample, delimiters=';,\t|').delimiter
            except Exception:
                sep = ';' if sample.count(';') > sample.count(',') else ','
        rows = list(_csv.reader(fh, delimiter=sep))
    if not rows:
        return []
    header = [h.strip().strip('"') for h in rows[0]]
    if label_column not in header:
        sys.exit('Label column %r not found. Available: %s' % (label_column, header))
    li = header.index(label_column)
    if seq_column:
        if seq_column not in header:
            sys.exit('Sequence column %r not found. Available: %s' % (seq_column, header))
        si = header.index(seq_column)
    else:
        si = next((header.index(h) for hint in SEQ_COL_HINTS for h in header
                   if h.lower() == hint), None)
        if si is None:
            scores = sorted(((_looks_like_sequences([r[i] for r in rows[1:400] if i < len(r)]), i)
                             for i in range(len(header))), reverse=True)
            if not scores or scores[0][0] < 0.3:
                return []
            si = scores[0][1]
    return [(r[si].strip().strip('"'), r[li].strip().strip('"'))
            for r in rows[1:] if si < len(r) and li < len(r) and r[si].strip()]


# ---------------------------------------------------------------- report

def report_derived_weights(meta, path):
    """Print what the derived weights are, and what they are actually worth."""
    print('=' * 74)
    print('DERIVED RULE WEIGHTS')
    print('=' * 74)
    print('source      : %s' % meta.get('derived_from'))
    print('outcome     : %s, failure value %r'
          % (meta['label_column'], meta['failure_value']))
    print('n = %d   failures = %d (%.1f%%)'
          % (meta['n'], meta['failures'], 100.0 * meta['base_rate']))
    print()
    print('Weight = lift - 1. A rule with weight 0 contributes nothing; a rule')
    print('with weight 2.0 fires on failures 3x as often as on the rest.')
    print()
    w = meta['weights']
    if w:
        print('  %-28s %8s %6s  %s'
              % ('RULE', 'weight', 'prior', 'consequence if it fires'))
        print('  ' + '-' * 68)
        for r in sorted(w, key=lambda k: -w[k]):
            pr = impact_prior(r)
            print('  %-28s %8.2f %6s  %s'
                  % (r, w[r], ('%d' % pr) if pr is not None else '-',
                     rule_consequence(r)))
        _print_prior_vs_measured(w)
    else:
        print('  (no rule on this data could carry a weight)')

    unt = meta.get('withheld_untested') or {}
    inv = meta.get('withheld_inverted') or {}
    if unt:
        print()
        print('WITHHELD - too few firing rows to weight (not refuted):')
        for r in sorted(unt):
            d = unt[r]
            print('  %-30s fires %4d, expects %.1f failures (lift %.2f)'
                  % (r, d['fires'], d['expected_failures'], d['lift']))
    if inv:
        print()
        print('WITHHELD - fires MORE on successes, so a weight would be backwards:')
        for r in sorted(inv):
            d = inv[r]
            print('  %-30s fires %4d, lift %.2f' % (r, d['fires'], d['lift']))
        print()
        for line in textwrap.wrap(
                'These are clamped to zero rather than given a negative weight. On an '
                'MS-derived label the usual cause is the detector, not the chemistry: '
                'basic residues ionise well in positive-mode ESI, so Arg-rich peptides '
                'measure as purer. A negative weight would make this tool advise adding '
                'arginine to improve a synthesis. Diagnose the inversion before trusting '
                'it either way.', 70):
            print('  ' + line)

    print()
    print('WHAT THE WEIGHTS ARE WORTH')
    print('-' * 74)
    cv = meta.get('cv', {})
    ho, sd = meta.get('held_out_auc'), meta.get('held_out_auc_sd')
    base = meta.get('baseline_auc_severity_tier')
    if ho is not None:
        print('  held-out AUC  %.4f  +-%.4f   (%d-fold CV x %d seeds)'
              % (ho, sd or 0.0, cv.get('folds', 0), cv.get('seeds', 0)))
    if base is not None:
        print('  the thing it beats: severity tiers alone, AUC %.4f' % base)
        if ho is not None:
            print('  gain over mechanism-assigned tiers: %+.4f' % (ho - base))
    inn = meta.get('held_out_auc_in_stratum')
    if inn is not None:
        print('  held-out AUC within length == %s: %.4f' % (meta.get('stratum'), inn))
        print()
        for line in textwrap.wrap(
                'That in-stratum number is the one that matters. A weighting that '
                'scores well overall but collapses inside a single-length cohort was '
                'ranking the sub-library, not the chemistry.', 70):
            print('  ' + line)
    print()
    for line in textwrap.wrap(
            'The weights above are fitted on all %d rows; the AUC is not. Scoring a '
            'weight on the rows that produced it always flatters it, so the number '
            'reported is cross-validated.' % meta['n'], 70):
        print('  ' + line)
    print()
    print('Written to %s' % path)
    print('Use it with:  --weights %s' % path)
    print()
    print('These weights belong to THIS dataset and THIS outcome definition.')
    print('Do not carry them to another assay without re-deriving.')


def _wrap_finding(severity, message, width=88, lead='  ', rule=None):
    """Render one finding as '  [HIGH    ] text', wrapped to a hanging indent.

    Findings carry mechanism, citation and mitigation, so some run past 400
    characters. Printed raw, each is a single unreadable line in any terminal.

    With `rule`, a provenance line follows the text so a reviewer can check the
    claim against its page without reading the whole catalogue.
    """
    head = '%s[%-8s] ' % (lead, severity)
    body = textwrap.wrap(message, max(20, width - len(head))) or ['']
    pad = ' ' * len(head)
    out = [head + body[0]] + [pad + line for line in body[1:]]
    if rule is not None:
        for line in textwrap.wrap(source_line(rule), max(20, width - len(head))):
            out.append(pad + line)
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?')
    ap.add_argument('--column', help='sequence column name (else auto-detected)')
    ap.add_argument('--sep', help='delimiter for text files (else sniffed)')
    ap.add_argument('--format', choices=('text', 'json', 'csv'), default='text')
    ap.add_argument('--top', type=int, default=15, help='worst N sequences to list')
    ap.add_argument('--min-severity', default='HIGH',
                    choices=tuple(SEV_ORDER),
                    help="floor for per-sequence listing (default HIGH). MEDIUM is "
                         "deliberately NOT the default: measured on a labelled set, "
                         "sequences whose worst finding is MEDIUM fail at BELOW the base "
                         "rate, so MEDIUM means 'unremarkable', not 'at risk'. Use "
                         "--label-column to measure the tiers on your own data.")
    ap.add_argument('--summary-only', action='store_true')
    ap.add_argument('--label-column',
                    help='outcome column; given, the script calibrates rules on THIS dataset '
                         'instead of reporting borrowed numbers')
    ap.add_argument('--failure-value',
                    help='value in --label-column that means "failed/problematic". '
                         'Default: the minority value, reported explicitly.')
    ap.add_argument('--chemistry', choices=('fmoc', 'boc', 'any'), default='any',
                    help="Nalpha-protection strategy to report for. 'fmoc' and 'boc' "
                         "withhold rules whose mechanism belongs to the other strategy; "
                         "'any' (default) reports everything. Almost every sequence rule is "
                         "strategy-independent, so this changes less than you might expect "
                         "-- the report says exactly what it withheld.")
    ap.add_argument('--derive-weights', metavar='OUT.json',
                    help='derive per-rule weights from labelled data (needs '
                         '--label-column) and write them to OUT.json, with a '
                         'cross-validated estimate of what they are worth')
    ap.add_argument('--weights', metavar='IN.json',
                    help='rank sequences using weights produced earlier by '
                         '--derive-weights. No weights ship with this tool.')
    ap.add_argument('--list-sources', action='store_true',
                    help='print every rule with the source it came from and the '
                         'catalogue section to check it in, then exit. Use when '
                         'auditing the rule set rather than a sequence.')
    ap.add_argument('--selftest', action='store_true',
                    help='run the rules against sequences the literature names as '
                         'known-difficult, plus benign controls. Use when no labelled '
                         'outcomes exist - it is the nearest available validity check.')
    args = ap.parse_args()

    global ACTIVE_CHEMISTRY
    ACTIVE_CHEMISTRY = args.chemistry
    # Under 'any' nothing is filtered, so nothing is withheld. Deriving this from the
    # membership test alone would wrongly list every strategy-tagged rule as withheld.
    withheld_rules = [] if ACTIVE_CHEMISTRY == 'any' else sorted(
        r for r in RULE_CATEGORY
        if rule_chemistry(r) not in ('any', ACTIVE_CHEMISTRY))
    if ACTIVE_CHEMISTRY != 'any':
        # json/csv go to stdout for another program to read, so the human-readable
        # banner must go to stderr or it corrupts them. The same facts are carried
        # inside the JSON payload instead.
        out = sys.stderr if getattr(args, 'format', 'text') in ('json', 'csv') else sys.stdout
        def emit(line=''):
            out.write(line + '\n')
        emit('Chemistry filter: %s' % ACTIVE_CHEMISTRY.upper())
        if withheld_rules:
            emit('  withheld (belong to the other strategy): %s'
                 % ', '.join(withheld_rules))
        else:
            emit('  withheld: none -- every sequence rule here is strategy-independent,')
            emit('  or belongs to %s.' % ACTIVE_CHEMISTRY.upper())
        if ACTIVE_CHEMISTRY == 'boc':
            emit('  NOTE: Boc/Bzl hazards are process-level and invisible to a sequence')
            emit('  scan. No rule below covers them. They are:')
            for b in BOC_PROCESS_ONLY:
                wrapped = textwrap.wrap(b, 68)
                emit('    - %s' % wrapped[0])
                for cont in wrapped[1:]:
                    emit('      %s' % cont)
        emit()
        out.flush()

    if getattr(args, 'list_sources', False):
        print('RULE PROVENANCE')
        print('=' * 74)
        print('Where every rule came from. A page-level citation can be checked')
        print('against the page; `vendor` and `textbook` cannot, and say so')
        print('rather than carrying a page invented to look rigorous.')
        print()
        groups = [('page-level citation', lambda c: 'HW-E22' in c or 'GPT p' in c),
                  ('source type only, no page', lambda c: c.startswith(('vendor', 'textbook'))),
                  ('makes no chemistry claim', lambda c: c.startswith('input validation'))]
        shown = set()
        for title, pred in groups:
            hits = sorted(r for r in RULE_SOURCE
                          if pred(RULE_SOURCE[r][0]) and r not in shown)
            if not hits:
                continue
            shown |= set(hits)
            print('%s  (%d)' % (title.upper(), len(hits)))
            for r in hits:
                cite, sect = RULE_SOURCE[r]
                print('  %-28s %s' % (r, ('catalogue %s' % sect) if sect else '-'))
                for line in textwrap.wrap(cite, 56):
                    print('  %-28s   %s' % ('', line))
            print()
        rest = sorted(set(RULE_CATEGORY) - shown)
        if rest:
            print('UNCLASSIFIED  (%d) -- these have no recorded origin:' % len(rest))
            for r in rest:
                print('  %s' % r)
            print()
        print('Catalogue: %s' % CATALOGUE)
        return 0

    if args.selftest:
        print('RULE SELF-TEST')
        print('=' * 74)
        print('Known-difficult sequences from the literature, and benign controls.')
        print('A difficult case that draws nothing, or a control that lights up, is a '
              'rule defect.')
        if withheld_rules:
            print()
            print('CAUTION: a chemistry filter is active, so the line above does NOT')
            print('hold as written. These rules are withheld: %s.' % ', '.join(withheld_rules))
            print('A case that depends on one of them will look quiet and is NOT a')
            print('defect. Re-run without --chemistry to exercise the whole rule set.')
        print()
        for seq, why in SELFTEST:
            _, findings = scan_sequence(seq)
            worst = max((SEV_ORDER[x.severity] for x in findings), default=0)
            inv = {v: k for k, v in SEV_ORDER.items()}
            head = '%-32s %-9s ' % (seq, inv[worst])
            why_lines = textwrap.wrap(why, 88 - len(head)) or ['']
            print(head + why_lines[0])
            for cont in why_lines[1:]:
                print(' ' * len(head) + cont)
            for x in sorted(findings, key=lambda y: -SEV_ORDER[y.severity]):
                if SEV_ORDER[x.severity] >= SEV_ORDER['MEDIUM']:
                    print('    [%-8s] %s' % (x.severity, x.rule))
            if not findings:
                print('    (nothing)')
            print()
        return 0

    if args.derive_weights and not args.label_column:
        sys.exit('--derive-weights needs --label-column: weights are derived from '
                 'labelled outcomes, never assumed.')
    if args.weights:
        global ACTIVE_WEIGHTS, WEIGHTS_META
        try:
            with io.open(args.weights, encoding='utf-8') as fh:
                WEIGHTS_META = json.load(fh)
        except (IOError, ValueError) as exc:
            sys.exit('Could not read weights file %s: %s' % (args.weights, exc))
        ACTIVE_WEIGHTS = WEIGHTS_META.get('weights') or {}
        if not ACTIVE_WEIGHTS:
            sys.exit('Weights file %s contains no usable weights.' % args.weights)

    if not args.path:
        sys.exit('A file is required unless --selftest is given.')
    if not os.path.exists(args.path):
        sys.exit('No such file: %s' % args.path)

    if args.label_column:
        pairs = load_pairs(args.path, args.column, args.label_column, args.sep)
        if not pairs:
            print('Could not read sequence+label pairs from %s' % args.path, file=sys.stderr)
            return 2
        fv = args.failure_value
        if fv is None:
            counts = Counter(str(l).strip() for _, l in pairs)
            fv = min(counts, key=counts.get)
            print('--failure-value not given; using minority value %r %s\n'
                  % (fv, dict(counts)))
        if args.derive_weights:
            meta = derive_weights(pairs, args.label_column, fv)
            if meta is None:
                print('Cannot derive weights: need both classes present.',
                      file=sys.stderr)
                return 2
            meta['derived_from'] = args.path
            with io.open(args.derive_weights, 'w', encoding='utf-8') as fh:
                fh.write(json.dumps(meta, indent=2, sort_keys=True))
            report_derived_weights(meta, args.derive_weights)
            return 0
        calibrate(pairs, args.label_column, fv)
        return 0

    seqs, where = load_sequences(args.path, args.column, args.sep)
    if not seqs:
        print('Could not identify a sequence column in %s' % args.path, file=sys.stderr)
        print('Pass --column NAME explicitly.', file=sys.stderr)
        return 2

    floor = SEV_ORDER[args.min_severity]
    results, rule_counts, sev_counts = [], Counter(), Counter()

    for s in seqs:
        seq, findings = scan_sequence(s)
        worst = max((SEV_ORDER[f.severity] for f in findings), default=0)
        for f in findings:
            rule_counts[f.rule] += 1
            sev_counts[f.severity] += 1
        results.append({'sequence': seq, 'worst': worst,
                        'features': baseline_features(seq),
                        'findings': [f.as_dict() for f in findings]})

    flagged = [r for r in results if r['worst'] >= floor]
    flagged.sort(key=lambda r: (-r['worst'], -len(r['findings'])))

    if args.format == 'json':
        for r in results:
            fired_rules = [f['rule'] for f in r['findings']]
            keep = [f['rule'] for f in r['findings']
                    if SEV_ORDER[f['severity']] >= floor]
            r['worst_consequence'] = (
                max((rule_consequence(x) for x in keep),
                    key=lambda c: CONSEQUENCE_ORDER.get(c, 0)) if keep else None)
            # Ungated, for a consumer that wants every class regardless of how
            # weakly it was indicated. Not the same question.
            r['worst_consequence_any_severity'] = (
                max((rule_consequence(x) for x in fired_rules),
                    key=lambda c: CONSEQUENCE_ORDER.get(c, 0)) if fired_rules else None)
            r['consequence_severity_floor'] = args.min_severity
            for f in r['findings']:
                f['consequence'] = rule_consequence(f['rule'])
                if ACTIVE_WEIGHTS:
                    f['weight'] = ACTIVE_WEIGHTS.get(f['rule'])
            if ACTIVE_WEIGHTS:
                r['weight_score'] = sequence_weight_score(fired_rules)
                held = set((WEIGHTS_META or {}).get('withheld_untested') or {})
                held |= set((WEIGHTS_META or {}).get('withheld_inverted') or {})
                r['unweighted_rules_fired'] = sorted(set(fired_rules) & held)
        json.dump({'source': args.path, 'sequence_field': where,
                   'n_sequences': len(results),
                   'chemistry': ACTIVE_CHEMISTRY,
                   'weights_provenance': (None if not ACTIVE_WEIGHTS else {
                       k: (WEIGHTS_META or {}).get(k) for k in
                       ('derived_from', 'label_column', 'failure_value', 'n',
                        'base_rate', 'held_out_auc', 'held_out_auc_sd',
                        'held_out_auc_in_stratum',
                        'baseline_auc_severity_tier')}),
                   'rule_sources': dict(
                       (r, {'source': RULE_SOURCE[r][0],
                            'catalogue_section': RULE_SOURCE[r][1],
                            'catalogue': CATALOGUE})
                       for r in RULE_SOURCE),
                   'impact_prior': {
                       'formula': IMPACT_PRIOR_FORMULA,
                       'scale': '1-100',
                       'is_measured_effect_size': False,
                       'auc_on_reference_set': 0.6896,
                       'auc_severity_tier_baseline': 0.5975,
                       'by_rule': IMPACT_PRIOR},
                   'rules_withheld': withheld_rules,
                   'boc_process_only_hazards': (BOC_PROCESS_ONLY
                                                if ACTIVE_CHEMISTRY == 'boc' else []),
                   'severity_counts': dict(sev_counts),
                   'rule_counts': dict(rule_counts),
                   'results': results if not args.summary_only else []},
                  sys.stdout, indent=2)
        print()
        return 0

    if args.format == 'csv':
        w = _csv.writer(sys.stdout)
        w.writerow(['sequence', 'length', 'h_stretch', 'janin_mean', 'kd_mean',
                    'worst_severity', 'n_findings', 'rules'])
        inv = {v: k for k, v in SEV_ORDER.items()}
        for r in results:
            ft = r['features']
            w.writerow([r['sequence'], ft.get('length', 0), ft.get('h_stretch', 0),
                        ft.get('janin_mean', ''), ft.get('kd_mean', ''),
                        inv.get(r['worst'], 'INFO'), len(r['findings']),
                        '|'.join(sorted({f['rule'] for f in r['findings']}))])
        return 0

    # text
    print('=' * 74)
    print('SPPS SYNTHESIZABILITY SCAN')
    print('=' * 74)
    print('Source           : %s' % args.path)
    print('Sequence field   : %s' % where)
    print('Sequences scanned: %d' % len(results))
    print()
    print('Findings by severity:')
    for sev in ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'INFO'):
        if sev_counts.get(sev):
            print('  %-9s %6d' % (sev, sev_counts[sev]))
    print()
    for cat, title in (('DATA', 'DATA INTEGRITY'),
                       ('ASSEMBLY', 'CHAIN-ASSEMBLY DIFFICULTY  (solvation / steric access)'),
                       ('YIELD', 'CUMULATIVE YIELD  (length; distinct from aggregation)'),
                       ('PROCESS', 'PROCESS LIABILITIES  (discrete, each with a mitigation)')):
        hits = [(r, c) for r, c in rule_counts.most_common() if rule_category(r) == cat]
        if not hits:
            continue
        print('%s' % title)
        for rule, cnt in hits:
            pct = 100.0 * cnt / max(1, len(results))
            pr = impact_prior(rule)
            print('  %-28s %5d  (%5.1f%%)  prior %s'
                  % (rule, cnt, pct, '%3d' % pr if pr is not None else '  -'))
        print()
    print('  prior = impact prior, 1-100 (%s).' % IMPACT_PRIOR_FORMULA)
    print('  Mechanistic and citable, NOT a measured effect size. It ranks')
    print('  outcome at AUC 0.690 on 1771 labelled peptides against 0.598 for')
    print('  the severity tiers alone -- but below 0.706 for weights derived')
    print('  from a labelled set. Use --derive-weights to measure yours.')
    print()
    print('Sequences at or above %s: %d of %d (%.1f%%)'
          % (args.min_severity, len(flagged), len(results),
             100.0 * len(flagged) / max(1, len(results))))

    # Consequence classes. Always shown, because they are mechanistic and need no
    # data -- unlike weights, which need a labelled outcome.
    # A consequence class says how bad the outcome is IF the mechanism fires. It
    # carries no confidence of its own, so rolling it up over EVERY finding lets a
    # LOW-severity hit promote a sequence to a severe class. Gated on the same
    # floor as the listing.
    worst_cons, demoted = {}, {}
    for r in results:
        keep = [f for f in r['findings'] if SEV_ORDER[f['severity']] >= floor]
        if keep:
            top = max((rule_consequence(f['rule']) for f in keep),
                      key=lambda c: CONSEQUENCE_ORDER.get(c, 0))
            worst_cons[top] = worst_cons.get(top, 0) + 1
        elif r['findings']:
            top = max((rule_consequence(f['rule']) for f in r['findings']),
                      key=lambda c: CONSEQUENCE_ORDER.get(c, 0))
            demoted[top] = demoted.get(top, 0) + 1
    if worst_cons or demoted:
        print()
        print('WORST CONSEQUENCE IF IT HAPPENS  (%s and above; mechanism, not '
              'measured impact)' % args.min_severity)
        for cons in sorted(worst_cons, key=lambda c: -CONSEQUENCE_ORDER.get(c, 0)):
            print('  %-10s %6d  %s'
                  % (cons, worst_cons[cons], CONSEQUENCE_NOTE.get(cons, '')))
        if not worst_cons:
            print('  (none at or above %s)' % args.min_severity)
        if demoted:
            print()
            tot = sum(demoted.values())
            print('  %d more sequence(s) fire only BELOW %s. Not counted above:'
                  % (tot, args.min_severity))
            for cons in sorted(demoted, key=lambda c: -CONSEQUENCE_ORDER.get(c, 0)):
                print('    would be %-10s %4d' % (cons, demoted[cons]))
        print()
        for line in textwrap.wrap(
                'A consequence class says how bad the outcome is IF the mechanism '
                'fires. It carries no confidence of its own, so it is gated on the '
                'severity floor -- otherwise one LOW finding would promote a sequence '
                'to a severe class. It needs no data. A measured weight answers the '
                'other question and needs a labelled outcome: see --derive-weights.',
                72):
            print('  ' + line)

    if ACTIVE_WEIGHTS:
        print()
        print('-' * 74)
        print('WEIGHTED RANKING')
        print('-' * 74)
        meta = WEIGHTS_META or {}
        print('weights derived from : %s' % meta.get('derived_from', '?'))
        print('outcome they predict : %s = %r'
              % (meta.get('label_column', '?'), meta.get('failure_value', '?')))
        if meta.get('held_out_auc') is not None:
            print('held-out AUC         : %.4f (vs %.4f for severity tiers alone)'
                  % (meta['held_out_auc'], meta.get('baseline_auc_severity_tier') or 0.0))
        print()
        scored = []
        for r in results:
            rules_fired = [f['rule'] for f in r['findings']]
            sc = sequence_weight_score(rules_fired)
            scored.append((sc or 0.0, r, rules_fired))
        scored.sort(key=lambda t: -t[0])
        # Any rule this dataset could not weight. A sequence whose liabilities are
        # all in here scores low for want of evidence, not for want of risk -- so
        # it is marked rather than left to look safe.
        unweighted = set(meta.get('withheld_untested') or {})
        unweighted |= set(meta.get('withheld_inverted') or {})

        print('  %-30s %7s %4s  %s'
              % ('SEQUENCE', 'score', 'gap', 'top contributors'))
        print('  ' + '-' * 68)
        flagged_gap = []
        for sc, r, rules_fired in scored[:args.top]:
            contrib = sorted(((ACTIVE_WEIGHTS.get(x, 0.0), x) for x in rules_fired),
                             reverse=True)
            named = ', '.join('%s %.2f' % (x, w) for w, x in contrib[:2] if w > 0)
            named = named or '(nothing weighted)'
            if len(named) > 39:
                named = named[:36] + '...'
            gaps = sorted(set(rules_fired) & unweighted)
            seq = r['sequence']
            if len(seq) > 30:
                seq = seq[:27] + '...'
            print('  %-30s %7.2f %4s  %s'
                  % (seq, sc, ('!' * len(gaps))[:4] if gaps else '', named))
            if gaps:
                flagged_gap.append((r['sequence'], gaps))

        if flagged_gap:
            print()
            print('  "gap" = a rule fired that this dataset could NOT weight, so the')
            print('  score above understates that sequence. One mark per such rule:')
            for seq, gaps in flagged_gap:
                sq = seq if len(seq) <= 30 else seq[:27] + '...'
                print('    %-32s %s' % (sq, ', '.join(gaps)))

        zero = sum(1 for sc, _, _ in scored if sc == 0.0)
        if zero:
            print()
            print('  %d of %d sequences score 0: no rule with a derived weight fired.'
                  % (zero, len(scored)))
            print('  That is not a clean bill of health. Check the consequence classes')
            print('  above and the gap marks.')

    if not args.summary_only and flagged:
        print()
        print('-' * 74)
        print('WORST %d SEQUENCES' % min(args.top, len(flagged)))
        print('-' * 74)
        for r in flagged[:args.top]:
            ft = r['features']
            print()
            print('%s   (len %d, h_stretch %d, Janin %.3f)'
                  % (r['sequence'], ft.get('length', 0), ft.get('h_stretch', 0),
                     ft.get('janin_mean', 0.0)))
            for f in r['findings']:
                if SEV_ORDER[f['severity']] >= floor or f['severity'] == 'INFO':
                    print(_wrap_finding(f['severity'], f['message'],
                                        rule=f['rule']))

    print()
    if ACTIVE_CHEMISTRY in ('fmoc', 'any'):
        print('Fmoc process hazard no sequence rule can see: if acylation conditions are')
        print('basic enough to remove Fmoc during the coupling, a residue is inserted twice.')
        print('That +1 by-product is invisible to deletion/truncation checks.')
        print()
    print('Risk flags are mechanistic, not calibrated probabilities.')
    # The old line pointed at ../references/, which is wrong from the skill
    # root -- the path a reader would actually type. Every finding above now
    # names its own source and section; this says where those sections live.
    print('Every "src:" above cites %s. A section number there' % CATALOGUE)
    print('takes you to the entry, its mechanism and its vocabulary. Sources')
    print('marked `vendor` or `textbook` have no page-level citation and say so.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
