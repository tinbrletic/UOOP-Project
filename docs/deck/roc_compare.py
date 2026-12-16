"""Compare the skill's rankers against the project's Random Forest on one dataset.

Everything here is scored on the SAME 1771 peptides and the SAME label
(`synthesis_flag`, failure = False) that the project's classical-ML strand used,
so the AUCs are directly comparable to the 0.782 in docs/05-results.md.

Outputs: a table of ROC AUCs, and ROC curve points for the rankers that can be
computed without a fitted model, written as JSON for the deck.
"""
import json
import os
import random
import sys

SKILL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     '..', '..', '..', '..', '..', '..', '..', '..')
# Import the scanner by explicit path instead of guessing at relative depth.
SCANNER_DIR = sys.argv[2]
sys.path.insert(0, SCANNER_DIR)
import scan_peptides as sp  # noqa: E402

DATA = sys.argv[1]
OUT = sys.argv[3]

pairs = sp.load_pairs(DATA, 'peptide_seq', 'synthesis_flag', sep=';')
print('loaded %d rows' % len(pairs))

fired, labels, lengths, tiers = [], [], [], []
for seq, lab in pairs:
    _, findings = sp.scan_sequence(seq)
    fired.append(set(f.rule for f in findings))
    tiers.append(float(max([sp.SEV_ORDER[f.severity] for f in findings] or [0])))
    labels.append(1 if str(lab).strip() == 'False' else 0)
    lengths.append(len(seq))

n = len(labels)
nfail = sum(labels)
print('failures %d (%.1f%%)' % (nfail, 100.0 * nfail / n))

idx15 = [i for i, L in enumerate(lengths) if L == 15]


def auc_of(scores):
    return sp.auc_rank(scores, labels)


def auc_in15(scores):
    return sp.auc_rank([scores[i] for i in idx15], [labels[i] for i in idx15])


def roc_points(scores):
    """(fpr, tpr) of the ROC curve, failure as the positive class."""
    order = sorted(range(n), key=lambda i: -scores[i])
    P = float(nfail)
    N = float(n - nfail)
    tp = fp = 0
    pts = [(0.0, 0.0)]
    i = 0
    while i < len(order):
        j = i
        s = scores[order[i]]
        while j < len(order) and scores[order[j]] == s:
            if labels[order[j]] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        pts.append((fp / N, tp / P))
        i = j
    return pts


# --- the four rankers -------------------------------------------------------
count_score = [float(len(f)) for f in fired]
prior_score = [float(sum(sp.impact_prior(r) or 0 for r in f)) for f in fired]

# Derived weights: out-of-fold, so no row is scored by a weight it produced.
FOLDS, SEEDS = 5, 5


def oof_weight_scores(seed):
    rnd = random.Random(seed)
    order = list(range(n))
    rnd.shuffle(order)
    part = [order[i::FOLDS] for i in range(FOLDS)]
    sc = [0.0] * n
    for k in range(FOLDS):
        test = set(part[k])
        tr = [i for i in range(n) if i not in test]
        w, _, _ = sp._lift_weights([fired[i] for i in tr],
                                   [labels[i] for i in tr],
                                   sp.MIN_WEIGHT_POWER)
        for i in part[k]:
            sc[i] = sum(w.get(r, 0.0) for r in fired[i])
    return sc


weight_runs = [oof_weight_scores(s) for s in range(SEEDS)]
weight_aucs = [auc_of(sc) for sc in weight_runs]
weight_aucs15 = [auc_in15(sc) for sc in weight_runs]
mean = lambda v: sum(v) / float(len(v))
sd = lambda v: (sum((x - mean(v)) ** 2 for x in v) / len(v)) ** 0.5

rankers = [
    ('Severity tier (what it replaces)', tiers),
    ('Count of rules fired (control)', count_score),
    ('Impact prior (ships with the skill)', prior_score),
]

print()
print('%-38s %8s %8s' % ('ranker', 'AUC', 'AUC@15'))
print('-' * 56)
rows = []
for name, sc in rankers:
    a, a15 = auc_of(sc), auc_in15(sc)
    print('%-38s %8.4f %8.4f' % (name, a, a15))
    rows.append({'name': name, 'auc': round(a, 4), 'auc_len15': round(a15, 4)})

print('%-38s %8.4f %8.4f   +-%.4f / %.4f over %d seeds'
      % ('Derived weights (out-of-fold)', mean(weight_aucs), mean(weight_aucs15),
         sd(weight_aucs), sd(weight_aucs15), SEEDS))
rows.append({'name': 'Derived weights (out-of-fold)',
             'auc': round(mean(weight_aucs), 4),
             'auc_len15': round(mean(weight_aucs15), 4),
             'auc_sd': round(sd(weight_aucs), 4),
             'auc_len15_sd': round(sd(weight_aucs15), 4)})

curves = {
    'severity': roc_points(tiers),
    'count': roc_points(count_score),
    'prior': roc_points(prior_score),
    'weights': roc_points(weight_runs[0]),
}
print()
print('ROC curve for derived weights uses seed 0 out-of-fold scores, AUC %.4f'
      % weight_aucs[0])

with open(OUT, 'w') as fh:
    json.dump({'n': n, 'failures': nfail, 'rows': rows,
               'curves': {k: [[round(x, 5), round(y, 5)] for x, y in v]
                          for k, v in curves.items()},
               'curve_aucs': {'severity': round(auc_of(tiers), 4),
                              'count': round(auc_of(count_score), 4),
                              'prior': round(auc_of(prior_score), 4),
                              'weights': round(weight_aucs[0], 4)}},
              fh, indent=1)
print('wrote', OUT)
