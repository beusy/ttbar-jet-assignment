"""HyPER assignment decoder. Only the greedy result enters the comparison."""

from itertools import combinations
import numpy as np


def combo_tables(n_max=12):
    """Per node count n: hyperedge triples (itertools/awkward order) and directed edge pairs."""
    he, ed = {}, {}
    for n in range(3, n_max + 1):
        he[n] = np.array(list(combinations(range(n), 3)))
        ed[n] = np.array([(i, j) for i in range(n) for j in range(n) if i != j])
    return he, ed


def decode(he_s, ed_s, nodes, he_tab, ed_tab):
    """HyPER greedy (ttbar_single_lep) and joint decodings -> [N,4] (b_had, q, q', b_lep) jet indices."""
    N = len(nodes)
    greedy = np.full((N, 4), -1, np.int64)
    joint = np.full((N, 4), -1, np.int64)
    ho = eo = 0
    for i, n in enumerate(nodes):
        H, E = he_tab[n], ed_tab[n]
        s = he_s[ho : ho + len(H)]
        es = ed_s[eo : eo + len(E)]
        ho += len(H)
        eo += len(E)
        nj = n - 2  # nodes: jets 0..nj-1, lepton nj, MET nj+1
        nlm = (H >= nj).sum(1)  # number of {lepton, MET} in each hyperedge
        und = np.zeros((n, n))
        und[E[:, 0], E[:, 1]] += es / 2
        und[E[:, 1], E[:, 0]] += es / 2  # undirected = mean of both directions

        def had_roles(tri):
            pairs = [(tri[0], tri[1], tri[2]), (tri[0], tri[2], tri[1]), (tri[1], tri[2], tri[0])]
            qa, qb, bb = max(pairs, key=lambda p: und[p[0], p[1]])
            return bb, qa, qb

        # greedy, as HyPER
        order = np.argsort(-s, kind="stable")
        first = next(k for k in order if nlm[k] != 1)
        f = set(H[first])
        if nlm[first] == 0:
            second = next(k for k in order if nlm[k] == 2 and not f & set(H[k]))
            had, lep = H[first], H[second]
        else:
            second = next(k for k in order if not f & set(H[k]))
            had, lep = H[second], H[first]
        greedy[i, :3] = had_roles(had)
        greedy[i, 3] = lep[lep < nj][0]

        # joint: best product over disjoint (hadronic, leptonic) pairs
        hi, li = np.flatnonzero(nlm == 0), np.flatnonzero(nlm == 2)
        lj = H[li][:, 0]  # the jet of each leptonic hyperedge (sorted triples)
        clash = (H[hi][:, :, None] == lj[None, None, :]).any(1)
        prod = np.where(clash, -np.inf, s[hi][:, None] * s[li][None, :])
        a, c = np.unravel_index(np.argmax(prod), prod.shape)
        joint[i, :3] = had_roles(H[hi[a]])
        joint[i, 3] = lj[c]
    return greedy, joint
