"""Exp02 alignment engine: embedding similarity -> pair-HMM posteriors -> consistency -> progressive MSA.

ProbCons-style multiple alignment (Do et al. 2005), with the substitution score replaced by the
windowed embedding similarity of Exp01 ARIES (reciprocal term off), and an optional RNA structure
term (Phase 2). One call = one alignment; pure CPU (numba + numpy).

Parameters (dict `p`):
  w, blur        window half-width / Gaussian blur of the embedding similarity (as Exp01 ARIES)
  calib          'global' z-score of the similarity matrix, or 'rowcol' (EBA-style row+column z-scores)
  T, shift       emission log-odds = (z - shift) / T
  delta, eps     pair-HMM gap open / gap extend probabilities
  cons           rounds of probabilistic consistency (0 = none)
  tree           'upgma' (expected accuracy of posteriors, as ProbCons) or 'clustalo' (Exp01 guide tree)
  refine         rounds of iterative refinement (random bipartitions, accepted if the objective improves)
  seed           RNG seed for refinement
  mu, spass      S3 structure-consistency weight and number of passes (needs bpp)
  lam            S2 partner-embedding similarity weight (needs bpp)
  nu             M3 structure weight inside each progressive merge (needs bpp): column x of profile A
                 and column y of profile B get a bonus when their consensus pairing partners are
                 likely aligned (profile-level version of S3, consensus bpp = mean over members)
"""
import math
import os

import numpy as np
import torch
from numba import njit

NEG = -1e30
DEFAULT = dict(w=7, blur=3.0, calib="global", T=1.0, shift=0.0, delta=0.03, eps=0.8,
               cons=2, tree="upgma", refine=0, seed=0, mu=0.0, spass=1, lam=0.0, nu=0.0)


# ---------------------------------------------------------------- similarity
def similarity(e0, e1, w, blur):
    """Windowed, Gaussian-weighted negative L2 distance (Exp01 'l2-gm' with reciprocal=0).
    e0, e1: padded embeddings (L+2w, d) -> (L0, L1)."""
    d = torch.cdist(e0[None], e1[None])[0].clamp_min(1e-4).neg_()
    if w == 0:
        return d.numpy()
    win = 2 * w + 1
    L1, L2 = d.shape
    i = torch.arange(L1 - win + 1).view(-1, 1, 1)
    j = torch.arange(L2 - win + 1).view(1, -1, 1)
    t = torch.arange(win).view(1, 1, -1)
    s = d[i + t, j + t]
    m1, m2 = torch.ones(L1), torch.ones(L2)
    m1[:w], m1[-w:], m2[:w], m2[-w:] = 0, 0, 0, 0
    valid = m1.unfold(0, win, 1)[:, None, :] * m2.unfold(0, win, 1)[None, :, :]
    g = torch.exp(-0.5 * ((torch.arange(win) - w) / blur) ** 2)
    return ((s * g * valid).sum(-1) / (g * valid).sum(-1).clamp_min(1e-8)).numpy()


def calibrate(S, mode):
    if mode == "global":
        return (S - S.mean()) / (S.std() + 1e-8)
    if mode == "rowcol":
        zr = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-8)
        zc = (S - S.mean(0, keepdims=True)) / (S.std(0, keepdims=True) + 1e-8)
        return 0.5 * (zr + zc)
    raise ValueError(mode)


# ---------------------------------------------------------------- pair-HMM posteriors
@njit(cache=True)
def _lse2(a, b):
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return a + math.log1p(math.exp(b - a))


@njit(cache=True)
def _lse3(a, b, c):
    return _lse2(_lse2(a, b), c)


@njit(cache=True)
def posteriors(m, delta, eps):
    """3-state pair-HMM (M, X: gap in b, Y: gap in a); m = match log-odds (La, Lb).
    Returns P (La, Lb) posterior match probabilities and log Z."""
    La, Lb = m.shape
    lMM, lMG = math.log(1 - 2 * delta), math.log(delta)
    lGG, lGM = math.log(eps), math.log(1 - eps)
    fM = np.full((La + 1, Lb + 1), NEG)
    fX = np.full((La + 1, Lb + 1), NEG)
    fY = np.full((La + 1, Lb + 1), NEG)
    fM[0, 0] = 0.0
    for i in range(La + 1):
        for j in range(Lb + 1):
            if i == 0 and j == 0:
                continue
            if i > 0 and j > 0:
                fM[i, j] = m[i - 1, j - 1] + _lse3(fM[i - 1, j - 1] + lMM, fX[i - 1, j - 1] + lGM, fY[i - 1, j - 1] + lGM)
            if i > 0:
                fX[i, j] = _lse2(fM[i - 1, j] + lMG, fX[i - 1, j] + lGG)
            if j > 0:
                fY[i, j] = _lse2(fM[i, j - 1] + lMG, fY[i, j - 1] + lGG)
    Z = _lse3(fM[La, Lb], fX[La, Lb], fY[La, Lb])
    bM = np.full((La + 1, Lb + 1), NEG)
    bX = np.full((La + 1, Lb + 1), NEG)
    bY = np.full((La + 1, Lb + 1), NEG)
    bM[La, Lb] = bX[La, Lb] = bY[La, Lb] = 0.0
    for i in range(La, -1, -1):
        for j in range(Lb, -1, -1):
            if i == La and j == Lb:
                continue
            dM = m[i, j] + bM[i + 1, j + 1] if (i < La and j < Lb) else NEG
            gX = bX[i + 1, j] if i < La else NEG
            gY = bY[i, j + 1] if j < Lb else NEG
            bM[i, j] = _lse3(lMM + dM, lMG + gX, lMG + gY)
            bX[i, j] = _lse2(lGM + dM, lGG + gX)
            bY[i, j] = _lse2(lGM + dM, lGG + gY)
    P = np.empty((La, Lb))
    for i in range(1, La + 1):
        for j in range(1, Lb + 1):
            P[i - 1, j - 1] = math.exp(fM[i, j] + bM[i, j] - Z)
    return P, Z


# ---------------------------------------------------------------- MEA profile alignment
@njit(cache=True)
def mea_align(C):
    """Maximise the sum of C over matched columns, free gaps. Returns arrays (ia, ib), -1 = gap."""
    n, m = C.shape
    D = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a = D[i - 1, j - 1] + C[i - 1, j - 1]
            b = D[i - 1, j]
            c = D[i, j - 1]
            D[i, j] = a if (a >= b and a >= c) else (b if b >= c else c)
    ia = np.empty(n + m, np.int64)
    ib = np.empty(n + m, np.int64)
    k = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + C[i - 1, j - 1]:
            ia[k], ib[k] = i - 1, j - 1
            i -= 1
            j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j]:
            ia[k], ib[k] = i - 1, -1
            i -= 1
        else:
            ia[k], ib[k] = -1, j - 1
            j -= 1
        k += 1
    return ia[:k][::-1].copy(), ib[:k][::-1].copy()


class Profile:
    """members: sequence indices; cols: (n_members, n_cols) residue index or -1."""

    def __init__(self, members, cols):
        self.members, self.cols = list(members), cols

    @staticmethod
    def leaf(i, L):
        return Profile([i], np.arange(L)[None, :])


def column_scores(A, B, Pp):
    """C[x, y] = sum over a in A, b in B of P'_ab at the residues in columns x, y (0 where gapped)."""
    C = np.zeros((A.cols.shape[1], B.cols.shape[1]))
    for ra, a in zip(A.cols, A.members):
        for rb, b in zip(B.cols, B.members):
            C += Pp(a, b)[np.ix_(ra, rb)]  # index -1 hits the appended zero row/column
    return C


def column_bpp(prof, bpad):
    """Consensus base-pair probabilities between the columns of a profile (mean over members;
    a member gapped in either column contributes 0). bpad[i]: bpp of sequence i with a zero row/col."""
    M = np.zeros((prof.cols.shape[1], prof.cols.shape[1]))
    for r, i in zip(prof.cols, prof.members):
        M += bpad[i][np.ix_(r, r)]
    return M / len(prof.members)


def merge(A, B, Pp, bpad=None, nu=0.0):
    C = column_scores(A, B, Pp)
    if bpad is not None and nu > 0:
        n = len(A.members) * len(B.members)
        C = C + nu * n * (column_bpp(A, bpad) @ (C / n) @ column_bpp(B, bpad).T)
    ia, ib = mea_align(C)
    ca = np.where(ia[None, :] >= 0, A.cols[:, np.maximum(ia, 0)], -1)
    cb = np.where(ib[None, :] >= 0, B.cols[:, np.maximum(ib, 0)], -1)
    return Profile(A.members + B.members, np.vstack([ca, cb]))


# ---------------------------------------------------------------- guide trees
def upgma_order(D):
    """UPGMA on distance matrix D -> list of merges (cluster_a, cluster_b) over cluster ids."""
    n = len(D)
    clusters = {i: [i] for i in range(n)}
    dist = {(i, j): D[i, j] for i in range(n) for j in range(i + 1, n)}
    merges, nxt = [], n
    while len(clusters) > 1:
        (a, b), _ = min(dist.items(), key=lambda kv: kv[1])
        merges.append((a, b, nxt))
        sa, sb = len(clusters[a]), len(clusters[b])
        new = clusters.pop(a) + clusters.pop(b)
        for c in list(clusters):
            dac = dist.pop((min(a, c), max(a, c)))
            dbc = dist.pop((min(b, c), max(b, c)))
            dist[(c, nxt)] = (sa * dac + sb * dbc) / (sa + sb)
        dist.pop((a, b), None)
        clusters[nxt] = new
        nxt += 1
    return merges


def clustalo_order(dnd_path, n):
    from Bio import Phylo
    tree = Phylo.read(dnd_path, "newick")
    merges, nxt = [], [n]

    def rec(cl):
        if cl.is_terminal():
            return int(cl.name[3:])
        ids = [rec(c) for c in cl.clades]
        cur = ids[0]
        for o in ids[1:]:
            merges.append((cur, o, nxt[0]))
            cur = nxt[0]
            nxt[0] += 1
        return cur

    rec(tree.root)
    return merges


# ---------------------------------------------------------------- main entry
def partner_embeddings(embs, bpp, w):
    """S2: per position, [sum_j>i P_ij e_j ; sum_j<i P_ij e_j] (downstream / upstream partner), padded
    with w zero rows on both sides like the embeddings."""
    out = []
    for e, B in zip(embs, bpp):
        core = e[w:e.shape[0] - w].numpy().astype(np.float64)
        up, dn = np.triu(B, 1), np.tril(B, -1)
        m = np.hstack([up @ core, dn @ core]).astype(np.float32)
        pad = np.zeros((w, m.shape[1]), np.float32)
        out.append(torch.from_numpy(np.vstack([pad, m, pad])))
    return out


def align(seqs, embs, p=None, dnd_path=None, struct_bonus=None, bpp=None):
    """seqs: list of k sequences; embs: list of padded embeddings (L+2w, d) float32 tensors.
    bpp: optional list of dense base-pair probability matrices (L x L, symmetric), Phase 2.
    struct_bonus: optional callable (a, b, Z_ab) -> extra log-odds matrix.
    Returns aligned rows in input order."""
    p = {**DEFAULT, **(p or {})}
    k = len(seqs)
    L = [len(s) for s in seqs]
    P, MLO = {}, {}
    mixed = partner_embeddings(embs, bpp, p["w"]) if (bpp is not None and p["lam"] > 0) else None
    for a in range(k):
        for b in range(a + 1, k):
            z = calibrate(similarity(embs[a], embs[b], p["w"], p["blur"]), p["calib"])
            mlo = (z - p["shift"]) / p["T"]
            if mixed is not None:  # S2: similarity of the pairing partners' embeddings
                mlo = mlo + p["lam"] * calibrate(similarity(mixed[a], mixed[b], p["w"], p["blur"]), p["calib"]) / p["T"]
            if struct_bonus is not None:
                mlo = mlo + struct_bonus(a, b, z)
            MLO[(a, b)] = mlo
            P[(a, b)], _ = posteriors(np.ascontiguousarray(mlo, dtype=np.float64), p["delta"], p["eps"])
    # S3: structure consistency. i<->j gets a bonus when their pairing partners are likely aligned:
    # B = Pa @ P_ab @ Pb^T (expected number of aligned partner pairs), then recompute posteriors.
    if bpp is not None and p["mu"] > 0:
        for _ in range(p["spass"]):
            for (a, b) in P:
                B = bpp[a] @ P[(a, b)] @ bpp[b].T
                P[(a, b)], _ = posteriors(np.ascontiguousarray(MLO[(a, b)] + p["mu"] * B, dtype=np.float64),
                                          p["delta"], p["eps"])
    # guide tree from expected accuracy of the raw posteriors
    center = None
    if p["tree"] == "clustalo" and dnd_path and os.path.exists(dnd_path):
        merges = clustalo_order(dnd_path, k)
    else:
        D = np.zeros((k, k))
        for (a, b), M in P.items():
            D[a, b] = D[b, a] = 1.0 - M.sum() / min(L[a], L[b])
        if p["tree"] == "star":
            # star alignment (ablation): every sequence is aligned only to the center sequence
            # (medoid = smallest total distance), closest first; other pairs are ignored when merging
            center = int(np.argmin(D.sum(1)))
            others = sorted((i for i in range(k) if i != center), key=lambda i: D[center, i])
            merges, cur = [], center
            for n, i in enumerate(others):
                merges.append((cur, i, k + n))
                cur = k + n
        else:
            merges = upgma_order(D)
    # probabilistic consistency (ProbCons): P'_ab = (1/k) sum_c P_ac P_cb, with P_aa = I
    for _ in range(p["cons"] if k > 2 else 0):
        def get(a, b):
            return P[(a, b)] if a < b else P[(b, a)].T
        newP = {}
        for (a, b) in P:
            acc = 2.0 * P[(a, b)]
            for c in range(k):
                if c != a and c != b:
                    acc += get(a, c) @ get(c, b)
            newP[(a, b)] = acc / k
        P = newP
    # padded posteriors (extra zero row/col so that gap index -1 scores 0)
    Ppad = {}
    for (a, b), M in P.items():
        Z = np.zeros((M.shape[0] + 1, M.shape[1] + 1))
        Z[:-1, :-1] = M
        Ppad[(a, b)] = Z
        Ppad[(b, a)] = Z.T

    def Pp(a, b):
        if center is not None and center not in (a, b):
            return np.zeros_like(Ppad[(a, b)])
        return Ppad[(a, b)]

    bpad = None
    if bpp is not None and p["nu"] > 0:
        bpad = []
        for Bm in bpp:
            Z = np.zeros((Bm.shape[0] + 1, Bm.shape[1] + 1))
            Z[:-1, :-1] = Bm
            bpad.append(Z)
    prof = {i: Profile.leaf(i, L[i]) for i in range(k)}
    for a, b, new in merges:
        prof[new] = merge(prof.pop(a), prof.pop(b), Pp, bpad, p["nu"])
    final = next(iter(prof.values()))
    if p["refine"] and k > 2:
        final = refine(final, Pp, p["refine"], p["seed"], bpad, p["nu"])
    rows = [None] * k
    for idx, r in zip(final.members, final.cols):
        rows[idx] = "".join(seqs[idx][c] if c >= 0 else "-" for c in r)
    return rows


def objective(prof, Pp):
    tot = 0.0
    m = prof.members
    for x in range(len(m)):
        for y in range(x + 1, len(m)):
            ra, rb = prof.cols[x], prof.cols[y]
            tot += Pp(m[x], m[y])[ra, rb].sum()
    return tot


def project(prof, rows):
    sub = prof.cols[rows]
    keep = (sub >= 0).any(0)
    return Profile([prof.members[r] for r in rows], sub[:, keep])


def refine(prof, Pp, rounds, seed, bpad=None, nu=0.0):
    rng = np.random.default_rng(seed)
    best = objective(prof, Pp)
    n = len(prof.members)
    for _ in range(rounds):
        mask = rng.random(n) < 0.5
        if mask.all() or not mask.any():
            continue
        A = project(prof, np.where(mask)[0])
        B = project(prof, np.where(~mask)[0])
        cand = merge(A, B, Pp, bpad, nu)
        o = objective(cand, Pp)
        if o > best:
            prof, best = cand, o
    return prof
