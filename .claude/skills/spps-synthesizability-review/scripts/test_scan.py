#!/usr/bin/env python3
"""Interface tests for scan_peptides.py.

This is NOT the rule sanity check -- that is `scan_peptides.py --selftest`, which asks
whether the CHEMISTRY is encoded correctly. This file asks a different and more boring
question: does every entry point still produce output a consumer can actually use?

It exists because it earned its place. When --chemistry was added, `--selftest` and a
sweep of exit codes both reported success while two real defects were live:

  1. the filter banner printed to stdout ahead of the JSON, so `--format json
     --chemistry boc` emitted a document no parser would accept;
  2. under `--chemistry any`, where nothing is filtered, the JSON still reported every
     strategy-tagged rule as withheld -- a false statement in machine-readable output.

Neither changes an exit code. Checking `rc == 0` is not testing.

    python3 scripts/test_scan.py        # from the skill directory

Exits 0 on success, 1 on any failure, and names what failed.
"""

from __future__ import print_function

import csv
import io
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
SCAN = [sys.executable, os.path.join('scripts', 'scan_peptides.py')]
FASTA = os.path.join('demo', 'example.fasta')

_fails = []


def run(args):
    p = subprocess.Popen(SCAN + list(args), cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    return (p.returncode,
            out.decode('utf-8', 'replace'),
            err.decode('utf-8', 'replace'))


def check(name, cond, detail=''):
    print('%-4s %s%s' % ('ok' if cond else 'FAIL', name,
                         '' if cond else '  <- ' + detail))
    if not cond:
        _fails.append(name)
    return bool(cond)


def main():
    # --- every entry point exits cleanly -------------------------------------------
    for args in (['--selftest'],
                 ['--selftest', '--chemistry', 'fmoc'],
                 ['--selftest', '--chemistry', 'boc'],
                 ['--help'],
                 [FASTA],
                 [FASTA, '--chemistry', 'any'],
                 [FASTA, '--chemistry', 'fmoc'],
                 [FASTA, '--chemistry', 'boc'],
                 [FASTA, '--top', '2'],
                 [FASTA, '--min-severity', 'MEDIUM']):
        rc, out, err = run(args)
        check('exits 0: %s' % ' '.join(args), rc == 0,
              'rc=%d; stderr tail: %s' % (rc, err[-200:].strip()))

    # --- stdout stays machine-readable under every flag combination -----------------
    # The defect this catches: a human-readable banner written to stdout ahead of a
    # JSON or CSV document silently corrupts it for every downstream consumer.
    for chem in ('any', 'fmoc', 'boc'):
        rc, out, err = run([FASTA, '--format', 'json', '--chemistry', chem])
        try:
            doc = json.loads(out)
        except ValueError as exc:
            check('json parses (--chemistry %s)' % chem, False,
                  '%s; stdout begins %r' % (exc, out[:60]))
            continue
        check('json parses (--chemistry %s)' % chem, True)

        fired = set(f['rule'] for r in doc['results']
                    for f in r.get('findings', []))
        check('json records chemistry=%s' % chem, doc['chemistry'] == chem,
              'got %r' % doc.get('chemistry'))

        if chem == 'boc':
            # The one Fmoc-exclusive rule must be gone, and the process-level
            # hazards no rule can catch must be named in its place.
            check('boc withholds side.cterm_cys',
                  'side.cterm_cys' not in fired)
            check('boc names it as withheld',
                  doc['rules_withheld'] == ['side.cterm_cys'],
                  'got %r' % doc['rules_withheld'])
            check('boc lists its process-only hazards',
                  len(doc['boc_process_only_hazards']) == 3,
                  'got %d' % len(doc['boc_process_only_hazards']))
        else:
            check('%s keeps side.cterm_cys' % chem, 'side.cterm_cys' in fired)
            # 'any' filters nothing, so claiming a withheld rule would be a lie.
            check('%s withholds nothing' % chem, doc['rules_withheld'] == [],
                  'got %r' % doc['rules_withheld'])

    rc, out, err = run([FASTA, '--format', 'json'])
    try:
        json.loads(out)
        check('json parses with no --chemistry flag', True)
    except ValueError as exc:
        check('json parses with no --chemistry flag', False, str(exc))

    n_seq = sum(1 for line in io.open(os.path.join(ROOT, FASTA), encoding='utf-8')
                if line.startswith('>'))
    for chem in ('any', 'boc'):
        rc, out, err = run([FASTA, '--format', 'csv', '--chemistry', chem])
        rows = list(csv.reader(io.StringIO(out)))
        check('csv parses, 1 header + %d rows (--chemistry %s)' % (n_seq, chem),
              len(rows) == n_seq + 1, 'got %d rows' % len(rows))

    # --- the banner is not lost, only moved ----------------------------------------
    rc, out, err = run([FASTA, '--format', 'json', '--chemistry', 'boc'])
    check('filter banner still reaches the user on stderr',
          'Chemistry filter: BOC' in err)
    rc, out, err = run([FASTA, '--chemistry', 'boc'])
    check('filter banner on stdout in text mode',
          'Chemistry filter: BOC' in out)

    # --- bad input is refused, not silently accepted -------------------------------
    rc, out, err = run([FASTA, '--chemistry', 'nonsense'])
    check('unknown --chemistry value is refused', rc != 0)
    rc, out, err = run(['--chemistry', 'fmoc'])
    check('missing file is refused', rc != 0)

    # --- the rule fires where it should and nowhere else ---------------------------
    rc, out, err = run([FASTA, '--format', 'json'])
    doc = json.loads(out)
    hits = sorted(r['sequence'] for r in doc['results']
                  if any(f['rule'] == 'side.cterm_cys'
                         for f in r.get('findings', [])))
    expected = sorted(r['sequence'] for r in doc['results']
                      if r['sequence'].endswith('C'))
    check('side.cterm_cys fires on exactly the C-terminal-Cys sequences',
          hits == expected, 'fired on %r, expected %r' % (hits, expected))

    # --- output stays readable in a terminal ---------------------------------------
    # Findings carry mechanism, citation and mitigation. Unwrapped, one of them ran to
    # 445 characters: a single line no terminal shows usefully.
    for args in ([FASTA], [FASTA, '--top', '3'], ['--selftest']):
        rc, out, err = run(args)
        longest = max([len(l) for l in out.splitlines()] or [0])
        check('no line over 100 chars: %s' % ' '.join(args), longest <= 100,
              'longest line is %d chars' % longest)

    # --- the self-test does not assert a rule the filter has invalidated -----------
    # Under a filter, a case that depends on a withheld rule goes quiet. The
    # self-test's "a quiet difficult case is a defect" line stops being true, so it
    # has to say so or it reports a false defect.
    rc, out, err = run(['--selftest', '--chemistry', 'boc'])
    check('self-test warns that a filter changes its pass condition',
          'CAUTION' in out)
    rc, out, err = run(['--selftest'])
    check('self-test gives no such warning when unfiltered', 'CAUTION' not in out)

    # --- weighting: derived, never assumed ------------------------------------------
    # Built on a synthetic set so the test does not need the project's data, and so
    # the right answer is known in advance: hydrophobic-run sequences are labelled
    # failures, benign ones are not.
    import json as _json
    import tempfile
    tmp = tempfile.mkdtemp(prefix='scan-weights-')
    csv_path = os.path.join(tmp, 'labelled.csv')
    with io.open(csv_path, 'w', encoding='utf-8') as fh:
        fh.write('sequence,outcome\n')
        hard = ['VQLLLLIDYING', 'QLLLLVDGKP', 'VQLLLLSIDYING', 'AILVAILVAILV',
                'LLLLVVVVIIII', 'VQLLLLIDYINGK']
        easy = ['AGSGAGSGAK', 'EEKKEEKKEEKK', 'GSGSGSGSGS', 'KEKEKEKEKE',
                'SGSGKEKEGS', 'AGSGKEKEGSGS']
        for i in range(30):
            fh.write('%s,fail\n' % hard[i % len(hard)])
            fh.write('%s,ok\n' % easy[i % len(easy)])
        # a handful of failures carrying a rare rule, too few to weight
        for i in range(2):
            fh.write('AAAAAAAAAA,fail\n')

    wpath = os.path.join(tmp, 'w.json')
    rc, out, err = run([csv_path, '--label-column', 'outcome',
                        '--failure-value', 'fail', '--derive-weights', wpath])
    check('--derive-weights exits 0', rc == 0, err[-200:])
    check('--derive-weights wrote a file', os.path.exists(wpath))

    if os.path.exists(wpath):
        with io.open(wpath, encoding='utf-8') as fh:
            meta = _json.load(fh)
        w = meta.get('weights', {})
        check('derived at least one weight', len(w) > 0)
        check('no derived weight is negative',
              all(v >= 0 for v in w.values()),
              'negatives: %r' % {k: v for k, v in w.items() if v < 0})
        check('withheld rules carry no weight',
              not (set(meta.get('withheld_untested', {})) & set(w))
              and not (set(meta.get('withheld_inverted', {})) & set(w)))
        check('a rare rule was withheld as untested',
              'agg.homopolymer_run' in meta.get('withheld_untested', {}),
              'untested = %r' % sorted(meta.get('withheld_untested', {})))
        # the planted signal must come back out
        check('recovered the planted hydrophobic signal',
              w.get('agg.hydrophobic_window', 0) > 0
              or w.get('agg.h_stretch', 0) > 0,
              'weights = %r' % w)
        check('reports a cross-validated AUC, not a fitted one',
              meta.get('held_out_auc') is not None and meta.get('cv'))
        check('reports the baseline it must beat',
              meta.get('baseline_auc_severity_tier') is not None)
        check('records which outcome the weights predict',
              meta.get('label_column') == 'outcome'
              and meta.get('failure_value') == 'fail')

        # --- using them ---------------------------------------------------------
        rc, out, err = run([FASTA, '--weights', wpath])
        check('--weights exits 0', rc == 0, err[-200:])
        check('--weights prints a ranking', 'WEIGHTED RANKING' in out)
        check('--weights names where they came from', 'derived from' in out)

        rc, out, err = run([FASTA, '--weights', wpath, '--format', 'json'])
        try:
            doc = _json.loads(out)
            check('json parses with weights loaded', True)
            check('json carries weight provenance',
                  doc.get('weights_provenance', {}).get('label_column') == 'outcome')
            scored = [r for r in doc['results'] if 'weight_score' in r]
            check('json carries a per-sequence score', len(scored) == doc['n_sequences'])
            check('json names unweighted rules that fired',
                  all('unweighted_rules_fired' in r for r in doc['results']))
            check('every finding carries a consequence class',
                  all(f.get('consequence') for r in doc['results']
                      for f in r['findings']))
        except ValueError as exc:
            check('json parses with weights loaded', False, str(exc))

        rc, out, err = run([FASTA, '--weights', wpath])
        longest = max([len(l) for l in out.splitlines()] or [0])
        check('weighted output stays under 100 chars', longest <= 100,
              'longest %d' % longest)

    # weights must never be assumed
    rc, out, err = run([FASTA, '--derive-weights', os.path.join(tmp, 'x.json')])
    check('--derive-weights without --label-column is refused', rc != 0)
    rc, out, err = run([FASTA, '--weights', os.path.join(tmp, 'nope.json')])
    check('a missing weights file is refused', rc != 0)

    # consequence classes need no data, so they show up unweighted too
    rc, out, err = run([FASTA])
    check('consequence classes shown without any weights',
          'WORST CONSEQUENCE IF IT HAPPENS' in out)
    check('no ranking claimed without weights', 'WEIGHTED RANKING' not in out)

    # --- a consequence class must not outrank its own evidence ----------------------
    # A consequence says how bad the outcome is IF the mechanism fires; it carries no
    # confidence. Rolled up ungated, one LOW finding promoted a benign control to the
    # second-worst class (CAP), and 5 of 7 LOSS findings were MEDIUM -- a tier measured
    # at 0.78x base rate. The roll-up is gated on the severity floor.
    rc, out, err = run([FASTA, '--format', 'json'])
    try:
        doc = _json.loads(out)
        low_only = [r for r in doc['results']
                    if r['findings']
                    and all(f['severity'] in ('INFO', 'LOW', 'MEDIUM')
                            for f in r['findings'])]
        check('a sequence firing only below HIGH claims no consequence',
              all(r['worst_consequence'] is None for r in low_only),
              'offenders: %r' % [(r['sequence'], r['worst_consequence'])
                                 for r in low_only if r['worst_consequence']])
        check('the ungated class is still reported separately',
              all('worst_consequence_any_severity' in r for r in doc['results'])
              and any(r['worst_consequence'] is None
                      and r['worst_consequence_any_severity'] for r in doc['results']))
        check('the floor the gate used is stated',
              all(r.get('consequence_severity_floor') for r in doc['results']))
    except ValueError as exc:
        check('json parses for the consequence gate check', False, str(exc))

    # lowering the floor must bring the gated class back
    rc, out, err = run([FASTA, '--min-severity', 'LOW', '--format', 'json'])
    try:
        doc2 = _json.loads(out)
        gated_in = [r for r in doc2['results'] if r['worst_consequence']]
        check('lowering --min-severity admits the weaker findings',
              len(gated_in) > len([r for r in _json.loads(
                  run([FASTA, '--format', 'json'])[1])['results']
                  if r['worst_consequence']]))
    except ValueError as exc:
        check('json parses at --min-severity LOW', False, str(exc))

    rc, out, err = run([FASTA])
    check('the consequence block names its floor',
          'HIGH and above' in out)

    # every rule the scanner can emit must be classified
    import scan_peptides as _SP
    check('every rule has a consequence class',
          not (set(_SP.RULE_CATEGORY) - set(_SP.RULE_CONSEQUENCE)),
          'missing: %r' % sorted(set(_SP.RULE_CATEGORY) - set(_SP.RULE_CONSEQUENCE)))
    check('every consequence class has an order',
          set(_SP.RULE_CONSEQUENCE.values()) <= set(_SP.CONSEQUENCE_ORDER))

    print()
    if _fails:
        print('FAILED %d of the checks above: %s' % (len(_fails), ', '.join(_fails)))
        return 1
    print('All checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
