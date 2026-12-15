"""Translate the TT2Q feature layout to the HyPER lepton+jets format."""

import os
import h5py
import numpy as np

EXTRA8 = ["PNetB", "ParTPosvsNeg", "Qk05"]
EXTRA23 = EXTRA8 + [
    "PNetCvB",
    "PNetCvL",
    "PNetQvG",
    "UParTB",
    "UParTCvB",
    "UParTCvL",
    "UParTQvG",
    "RobustParTB",
    "ParTPositive",
    "ParTNegative",
    "ParTZero",
    "Qk10",
    "lepton_charge_times_ParTPositiveMinusNegative",
    "lepton_charge_times_Qk05",
]
BTAG_THRESHOLDS = [0.1, 0.25, 0.5, 0.75]  # global b-jet multiplicities, as HyPER's nbJet_<WP> globals


def energy(pt, eta, m):
    p = pt * np.cosh(np.clip(eta, -10, 10))  # padded slots hold sentinels; masked out afterwards
    return np.sqrt(p**2 + m**2)


def convert_split(src, dst, extra):
    with h5py.File(src, "r") as f:
        mask = f["INPUTS/Jets/MASK"][:]
        N, M = mask.shape
        J = {k: f[f"PHYSICS/Jets/{k}"][:].astype(np.float64) for k in ("pt", "eta", "phi", "mass")}
        L = {
            k: f[f"PHYSICS/Lepton/{k}"][:].astype(np.float64) for k in ("pt", "eta", "phi", "mass", "charge")
        }
        MET = {k: f[f"PHYSICS/Met/{k}"][:].astype(np.float64) for k in ("pt", "phi")}
        X = {}
        for k in extra:
            v = f[f"INPUTS/Jets/{k}"][:].astype(np.float32)
            ok = f[f"INPUTS/Jets/{k}_valid"][:] > 0.5
            X[k] = np.where(ok, v, 0.0)
        tgt = {
            k: f[f"TARGETS/{p}"][:]
            for k, p in [
                ("blep", "lep_top/b"),
                ("bhad", "had_top/b"),
                ("q1", "had_top/q1"),
                ("q2", "had_top/q2"),
            ]
        }

    names = ["e", "eta", "phi", "pt"] + extra + ["charge"]
    dt = np.dtype([(n, np.float32) for n in names])
    jet = np.full((N, M), np.nan, dtype=dt)
    lep = np.full((N, 1), np.nan, dtype=dt)
    met = np.full((N, 1), np.nan, dtype=dt)

    je = energy(J["pt"], J["eta"], J["mass"])
    for n, v in (
        [("e", je), ("eta", J["eta"]), ("phi", J["phi"]), ("pt", J["pt"])]
        + [(k, X[k]) for k in extra]
        + [("charge", np.zeros((N, M)))]
    ):
        jet[n] = np.where(mask, v, np.nan)
    lep["e"][:, 0] = energy(L["pt"], L["eta"], L["mass"])
    lep["eta"][:, 0], lep["phi"][:, 0], lep["pt"][:, 0] = L["eta"], L["phi"], L["pt"]
    lep["charge"][:, 0] = L["charge"]
    met["e"][:, 0], met["eta"][:, 0], met["phi"][:, 0], met["pt"][:, 0] = (
        MET["pt"],
        0.0,
        MET["phi"],
        MET["pt"],
    )
    met["charge"][:, 0] = 0.0
    for k in extra:  # jet-only features are 0 for lepton and MET (HyPER's recommended placeholder)
        lep[k][:, 0] = 0.0
        met[k][:, 0] = 0.0

    gnames = ["njet"] + [f"nb_{t}" for t in BTAG_THRESHOLDS]
    glob = np.zeros((N, 1), dtype=np.dtype([(n, np.float32) for n in gnames]))
    glob["njet"][:, 0] = mask.sum(1)
    pnetb = np.where(mask, X["PNetB"], -1)
    for t in BTAG_THRESHOLDS:
        glob[f"nb_{t}"][:, 0] = (pnetb > t).sum(1)

    lab = np.where(mask, 0.0, np.nan)
    ar = np.arange(N)
    for k, v in [("blep", 1), ("bhad", 2), ("q1", 3), ("q2", 4)]:
        lab[ar, tgt[k]] = v
    assert np.all(~np.isnan(lab[ar, tgt["q2"]]))

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with h5py.File(dst, "w") as g:
        gi, gl = g.create_group("INPUTS"), g.create_group("LABELS")
        gi.create_dataset("JET", data=jet)
        gi.create_dataset("LEPTON", data=lep)
        gi.create_dataset("MET", data=met)
        gi.create_dataset("GLOBAL", data=glob)
        gl.create_dataset("JET", data=lab)
        gl.create_dataset("LEPTON", data=np.ones((N, 1)))
        gl.create_dataset("MET", data=np.ones((N, 1)))
    # sanity: no NaN in real objects (HyPER would silently drop them)
    for arr, m in [(jet, mask), (lep, np.ones((N, 1), bool)), (met, np.ones((N, 1), bool))]:
        for n in names:
            assert not np.isnan(arr[n][m]).any(), n
    return N, names, gnames


def write_config(out, names, gnames):
    nt = ["torch.log(x)", "x", "x", "torch.log(x)"] + ["x"] * (len(names) - 4)
    cfg = (
        [
            "input:",
            "  padding: 12  # 10 jets + 1 lepton + 1 MET",
            "  nodes:",
            "    JET: 1",
            "    LEPTON: 2",
            "    MET: 3",
            "  node_features:",
        ]
        + [f"    - {n}" for n in names]
        + ["  node_transforms:"]
        + [f"    - {t}" for t in nt]
        + [
            "  edge_features:",
            "    - delta_eta",
            "    - delta_phi",
            "    - delta_R",
            "    - M2",
            "  global_features:",
        ]
        + [f"    - {n}" for n in gnames]
        + ["  global_transforms:", "    - x/6"]
        + ["    - x/2"] * (len(gnames) - 1)
        + [
            "  pre_transform: True",
            "target:",
            "  edge:",
            "    w1: ['2-1','3-1']  # leptonic W",
            "    w2: ['1-3','1-4']  # hadronic W",
            "  hyperedge:",
            "    t1: ['1-1','2-1','3-1']  # leptonic top",
            "    t2: ['1-2','1-3','1-4']  # hadronic top",
        ]
    )
    open(os.path.join(out, "config.yaml"), "w").write("\n".join(cfg) + "\n")
