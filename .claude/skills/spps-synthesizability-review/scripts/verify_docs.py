#!/usr/bin/env python3
"""Every output block documented in demo/README.md must match live output.

Documentation drifts silently. This extracts each ```bash command block and the
output block that follows it, re-runs the command, and requires every non-elided
documented line to appear in the live output.

    python3 scripts/verify_docs.py        # from the skill directory

The documented commands use placeholder paths so the docs stay readable for
someone with their own data. The substitutions below map them onto this
repository's dataset, which is what the blocks were generated from.

Exits 0 if nothing has drifted, 1 otherwise.
"""

from __future__ import print_function

import io
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOC = os.path.join(ROOT, 'demo', 'README.md')

# placeholder in the docs -> what it means here
DATASET = os.path.join(ROOT, '..', '..', '..', 'data', 'raw', 'peptide_baza.csv')


def blocks(lines):
    """Yield (command, documented_output_lines, line_number).

    A long output is documented as several themed excerpts under their own
    headings, so an unlabelled fence belongs to the most recent command block,
    not only to the one directly above it. Attributing them that way is what
    makes this check cover the whole document rather than a sixth of it.
    """
    i, last = 0, None
    while i < len(lines):
        t = lines[i].strip()
        if t.startswith('```'):
            lang = t[3:].strip()
            j = i + 1
            body = []
            while j < len(lines) and lines[j].strip() != '```':
                body.append(lines[j])
                j += 1
            if lang == 'bash':
                cmd = '\n'.join(body).strip()
                last = (cmd if cmd.startswith('python3') and '--help' not in cmd
                        else None)
            elif lang == '' and last:
                yield last, body, i + 1
            i = j + 1
            continue
        i += 1


def main():
    if not os.path.exists(DATASET):
        print('SKIP  no labelled dataset at %s' % DATASET)
        print('      the blocks in sections 3 and 4 cannot be re-verified here.')
        return 0

    tmp = tempfile.mkdtemp(prefix='verify-docs-')
    subs = [('mydata.csv', DATASET),
            ('--label-column outcome', '--label-column target_col'),
            ('w.json', os.path.join(tmp, 'w.json'))]

    lines = io.open(DOC, encoding='utf-8').read().split('\n')
    cache, bad, checked = {}, 0, 0

    for cmd, out, ln in blocks(lines):
        c = cmd.strip()
        real = c
        for a, b in subs:
            real = real.replace(a, b)
        if real not in cache:
            p = subprocess.Popen(real, shell=True, cwd=ROOT,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
            o, _ = p.communicate()
            cache[real] = o.decode('utf-8', 'replace')
        live = cache[real]
        # a documented line ending in ... is deliberately elided
        missing = [l for l in out
                   if l.strip()
                   and not l.strip().startswith('...')
                   and not l.rstrip().endswith('...')
                   and l.rstrip() not in live]
        checked += 1
        if missing:
            bad += 1
            print('DRIFT  demo/README.md:%d  %s' % (ln, c))
            for l in missing[:8]:
                print('       documented, not in live output: %r' % l.rstrip()[:84])

    print('\n%d command block(s) checked, %d drifted.' % (checked, bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
