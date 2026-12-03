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

    print()
    if _fails:
        print('FAILED %d of the checks above: %s' % (len(_fails), ', '.join(_fails)))
        return 1
    print('All checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
