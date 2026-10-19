"""Falsification-aware novelty constraints. A hypothetical board signal is ruled out if it is closer to a
C5-verdict signal than the site-reported nearest angle (the site reports the minimum over the whole board)."""
import sys, glob, itertools, numpy as np
sys.path.insert(0, 'research/c5')
import crowd5

VERDICTS = {'occv2': 56.38, 'dv3b': 59.19}          # C5 site-reported nearest angles
TEXTBOOK = ['B', 'upbeta', 'negfund', 'M', 'K', 'mom3', 'lo336', 'maxret', 'skew36', 'betaasym', 'vol168',
            'corrmkt168', 'hi1000', 'momv30', 'f5slow']


def build(extra_verdicts=None):
    verdicts = dict(VERDICTS)
    if extra_verdicts:
        verdicts.update(extra_verdicts)
    P = dict(crowd5.load())
    for f in glob.glob('cache/gf_cmp_*.npy'):
        P['cmp_' + f[13:-4]] = np.load(f)
    for f in glob.glob('cache/gf_absf5_*.npy'):
        P[f[9:-4]] = np.load(f)
    for k in ['occT2', 'occX2']:
        P[k] = np.load(f'cache/gf_{k}.npy')
    for f in glob.glob('cache/gf_cons_*.npy'):
        P[f[9:-4]] = np.load(f)
    for k in ['v5', 'v3', 'demo', 'demoeng']:          # v5 is a known board member; others plausible
        P['up_' + k] = np.load(f'cache/gf_{k}.npy')
    names = list(P)
    A = np.stack([P[k] for k in names]).astype(np.float32)
    T = A.shape[1]
    G = np.einsum('ktd,ltd->kl', A.astype(np.float64), A.astype(np.float64)) / T
    MV = {k: np.einsum('ktd,td->k', A, np.load(f'cache/gf_{k}.npy')) / T for k in verdicts}
    cosv = {k: np.cos(np.radians(a)) for k, a in verdicts.items()}
    alive = np.ones(len(names), bool)
    for k in verdicts:
        alive &= np.abs(MV[k]) <= cosv[k] + 1e-6
    novel = np.array([n.startswith('cmp_') and n[4:] not in TEXTBOOK for n in names])
    return dict(names=names, A=A, G=G, MV=MV, cosv=cosv, alive=alive, novel=novel)


def evaluate(s, B, top=30, ngrid=180):
    names, A, G, MV, cosv, alive, novel = (B[k] for k in ('names', 'A', 'G', 'MV', 'cosv', 'alive', 'novel'))
    T = A.shape[1]
    m = np.einsum('ktd,td->k', A, s) / T
    am = np.where(alive & ~novel, np.abs(m), -1)
    i = int(am.argmax())
    single = (float(np.degrees(np.arccos(min(1, am[i])))), names[i])
    an = np.where(novel, np.abs(m), -1)
    j = int(an.argmax())
    nov = (float(np.degrees(np.arccos(min(1, an[j])))), names[j])
    cand = [k for k in np.argsort(-np.abs(m)) if not novel[k]][:top]
    th = np.linspace(0, np.pi, ngrid, endpoint=False)
    Cth = np.stack([np.cos(th), np.sin(th)], 0)
    best = (0.0, None)
    for a, b in itertools.combinations(cand, 2):
        Gi = G[np.ix_([a, b], [a, b])]
        w, U = np.linalg.eigh(Gi)
        if w.min() < 1e-6:
            continue
        coef = (U / np.sqrt(w)) @ Cth                     # unit-norm directions in the pair subspace
        cs = np.abs(m[[a, b]] @ coef)
        ok = np.ones(len(th), bool)
        for k in MV:
            ok &= np.abs(MV[k][[a, b]] @ coef) <= cosv[k] + 1e-6
        if ok.any():
            v = float(cs[ok].max())
            if v > best[0]:
                best = (v, (names[a], names[b]))
    pair = (float(np.degrees(np.arccos(min(1, best[0])))), best[1])
    return single, nov, pair


if __name__ == '__main__':
    B = build()
    print('alive refs', int(B['alive'].sum()), 'of', len(B['names']))
    print('falsified:', [n for n, a in zip(B['names'], B['alive']) if not a])
    for k in ['v5', 'v3', 'dv3', 'tb1', 'v7', 'v9', 'v11', 'v12', 'v15']:
        s = np.load(f'cache/gf_{k}.npy')
        print(k, evaluate(s, B))
