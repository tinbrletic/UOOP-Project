#!/usr/bin/env python3
"""Mutation tests: prove test_scan.py actually fails when a guard is removed.

A test suite that has never failed has not been tested. This disables one guard
at a time in a COPY of scan_peptides.py, runs the suite against it, and requires
that the named check fails. Then it restores the original and requires a pass.

    python3 scripts/test_mutations.py        # from the skill directory

It exists because of a specific near-miss. The power-gate mutation appeared to
pass on its first run -- but the patch string did not match the real code, so
nothing had been mutated. A mutation that silently fails to apply looks exactly
like a test that caught nothing. Every mutation here asserts it applied before
the suite is run.

Exits 0 if every guard is covered, 1 otherwise.
"""

from __future__ import print_function

import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TARGET = os.path.join(HERE, 'scan_peptides.py')
SUITE = os.path.join(HERE, 'test_scan.py')

# (label, old, new, the check that must fail)
MUTATIONS = [
    (
        'a plain-language label diverges from the catalogue table',
        """    'agg.length':                  'Too many coupling steps',""",
        """    'agg.length':                  'Long peptide',""",
        'the catalogue prior table matches the code',
    ),
    (
        'sign clamp removed (inverted lifts become negative weights)',
        """        if lift < 1.0:
            inverted[r] = {'fires': f, 'lift': round(lift, 3),
                           'expected_failures': round(power, 2)}
            continue
        weights[r] = round(lift - 1.0, 4)""",
        """        weights[r] = round(lift - 1.0, 4)""",
        'no derived weight is negative',
    ),
    (
        'power gate disabled (a 3-row rule gets a weight)',
        """        if power < min_power:""",
        """        if False:""",
        'a rare rule was withheld as untested',
    ),
    (
        'held-out AUC not reported (only the flattering fitted one)',
        """        'held_out_auc': (None if mean(aucs) is None else round(mean(aucs), 4)),""",
        """        'held_out_auc': None,""",
        'reports a cross-validated AUC, not a fitted one',
    ),
    (
        'gap flagging dropped (unweighted rules become invisible)',
        """                r['unweighted_rules_fired'] = sorted(set(fired_rules) & held)""",
        """                pass""",
        'json names unweighted rules that fired',
    ),
    (
        'chemistry banner back on stdout (corrupts JSON and CSV)',
        """        out = sys.stderr if getattr(args, 'format', 'text') in ('json', 'csv') else sys.stdout""",
        """        out = sys.stdout""",
        'json parses (--chemistry boc)',
    ),
    (
        'withheld-rule list not emptied under --chemistry any',
        """    withheld_rules = [] if ACTIVE_CHEMISTRY == 'any' else sorted(
        r for r in RULE_CATEGORY
        if rule_chemistry(r) not in ('any', ACTIVE_CHEMISTRY))""",
        """    withheld_rules = sorted(r for r in RULE_CATEGORY
                            if rule_chemistry(r) not in ('any', ACTIVE_CHEMISTRY))""",
        'any withholds nothing',
    ),
    (
        'finding text no longer wrapped (445-character lines)',
        """                    print(_wrap_finding(f['severity'], f['message'],
                                        rule=f['rule']))""",
        """                    print('  [%-8s] %s  %s'
                          % (f['severity'], f['message'],
                             source_line(f['rule'])))""",
        'no line over 100 chars: demo/example.fasta',
    ),
    (
        'consequence roll-up no longer gated on severity',
        """            keep = [f['rule'] for f in r['findings']
                    if SEV_ORDER[f['severity']] >= floor]""",
        """            keep = [f['rule'] for f in r['findings']]""",
        'a sequence firing only below HIGH claims no consequence',
    ),
    (
        'declared severity ceiling drifts from what the rule emits',
        """    'side.diketopiperazine':       'HIGH',""",
        """    'side.diketopiperazine':       'CRITICAL',""",
        'declared severity ceiling matches what each rule emits',
    ),
    (
        'impact prior collapses to the consequence class alone',
        """        raw[rule] = cons * SEV_ORDER[ceiling]""",
        """        raw[rule] = cons""",
        'the prior does not collapse to the consequence class alone',
    ),
    (
        'impact prior skips the rules it should score',
        """        if cons == 0:""",
        """        if cons != 0:""",
        'every non-artifact rule has an impact prior',
    ),
    (
        'findings printed without their source',
        """                    print(_wrap_finding(f['severity'], f['message'],
                                        rule=f['rule']))""",
        """                    print(_wrap_finding(f['severity'], f['message']))""",
        'every printed finding is followed by its source',
    ),
    (
        'source line no longer leads with the catalogue section',
        """        return 'src: catalogue %s | %s' % (sect, cite)""",
        """        return 'src: %s [catalogue %s]' % (cite, sect)""",
        'the source line leads with the catalogue section',
    ),
    (
        'a rule loses its recorded source',
        """    'side.pyroglutamate':          ('GPT p65', '1.5'),""",
        """""",
        'every rule has a recorded source',
    ),
    (
        'chemistry filter not applied to findings',
        """    if ACTIVE_CHEMISTRY != 'any':
        findings = [f for f in findings
                    if rule_chemistry(f.rule) in ('any', ACTIVE_CHEMISTRY)]""",
        """    if False:
        findings = [f for f in findings
                    if rule_chemistry(f.rule) in ('any', ACTIVE_CHEMISTRY)]""",
        'boc withholds side.cterm_cys',
    ),
]


def run_suite():
    p = subprocess.Popen([sys.executable, SUITE], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    return p.returncode, out.decode('utf-8', 'replace')


def main():
    with open(TARGET) as fh:
        original = fh.read()

    backup = tempfile.mkdtemp(prefix='scan-mutation-')
    shutil.copy2(TARGET, os.path.join(backup, 'scan_peptides.py'))
    failures = []

    print('Baseline: the suite must pass before any mutation.')
    rc, out = run_suite()
    if rc != 0:
        print('FAIL  baseline suite does not pass; fix that before mutating.')
        for line in out.splitlines():
            if line.startswith('FAIL'):
                print('   ' + line)
        return 1
    print('ok    baseline passes\n')

    try:
        for label, old, new, expect in MUTATIONS:
            # The near-miss this guards against: a patch that does not apply
            # looks identical to a test that caught nothing.
            if original.count(old) != 1:
                print('FAIL  %s' % label)
                print('      mutation did not apply: the target text occurs %d times, '
                      'expected 1.' % original.count(old))
                print('      scan_peptides.py has changed; update this mutation.')
                failures.append(label)
                continue

            with open(TARGET, 'w') as fh:
                fh.write(original.replace(old, new))
            rc, out = run_suite()
            failed_checks = [l.split('<-')[0].replace('FAIL', '').strip()
                             for l in out.splitlines() if l.startswith('FAIL')]

            if rc == 0:
                print('FAIL  %s' % label)
                print('      the suite still passed -- this guard is NOT covered.')
                failures.append(label)
            elif not any(expect in c for c in failed_checks):
                print('FAIL  %s' % label)
                print('      suite failed, but not on the expected check.')
                print('      expected: %s' % expect)
                print('      got     : %s' % '; '.join(failed_checks) or '(none)')
                failures.append(label)
            else:
                print('ok    %s' % label)
                print('      caught by: %s' % expect)
    finally:
        with open(TARGET, 'w') as fh:
            fh.write(original)

    with open(TARGET) as fh:
        if fh.read() != original:
            print('\nFAIL  scan_peptides.py was not restored; copy is at %s' % backup)
            return 1

    print('\nRestored. Re-running the suite to confirm.')
    rc, out = run_suite()
    if rc != 0:
        print('FAIL  suite does not pass after restore.')
        return 1
    print('ok    suite passes after restore')
    shutil.rmtree(backup, ignore_errors=True)

    print()
    if failures:
        print('%d of %d guards are not covered by a failing check:'
              % (len(failures), len(MUTATIONS)))
        for f in failures:
            print('  - %s' % f)
        return 1
    print('All %d guards are covered: each one, removed, makes the suite fail.'
          % len(MUTATIONS))
    return 0


if __name__ == '__main__':
    sys.exit(main())
