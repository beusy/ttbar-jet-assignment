"""TT2Q events as arrays of graph nodes: ten jet slots, then the lepton, then the missing momentum."""
import h5py
import numpy as np

from ..merged_graph.features import TAG_NAMES

KINEMATICS = ("log1p_pt", "log1p_mass", "eta", "sin_phi", "cos_phi")
# "charge" is filled for the lepton only. The other columns belong to the jets.
SCORES = (
    "PNetB", "ParTPosvsNeg", "Qk05", "charge", "PNetCvB", "PNetCvL", "PNetQvG", "UParTB", "UParTCvB",
    "UParTCvL", "UParTQvG", "RobustParTB", "ParTPositive", "ParTNegative", "ParTZero", "Qk10",
    "lepton_charge_times_ParTPositiveMinusNegative", "lepton_charge_times_Qk05",
)
LOG_ODDS = TAG_NAMES[:15]
FEATURES = (*KINEMATICS, *SCORES, *("lo_" + tag for tag in LOG_ODDS), "is_jets", "is_lepton", "is_met")
SLOTS, LEPTON, MET = 12, 10, 11


def log_odds(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p) - np.log1p(-p)


def read_events(path):
    """Node features [events, 12, 41] and jet counts [events]. NaN marks empty slots and missing values."""
    with h5py.File(path, "r") as h5:
        if not h5.attrs["complete"]:
            raise ValueError(f"Incomplete shard: {path}")
        mask = h5["INPUTS/Jets/MASK"][:]
        jets = mask.sum(1)
        if not np.array_equal(mask, np.arange(LEPTON) < jets[:, None]) or jets.min() < 4:
            raise ValueError("Expected 4 to 10 jets followed by padding")

        def column(group, name):
            value = h5[f"INPUTS/{group}/{name}"][:].astype(np.float32)
            value[~h5[f"VALIDITY/{group}/{name}"][:]] = np.nan
            return value

        x = np.full((len(mask), SLOTS, len(FEATURES)), np.nan, np.float32)
        tags = {name: column("Jets", name) for name in LOG_ODDS}
        for j, name in enumerate(FEATURES[:-3]):
            if name.startswith("lo_"):
                x[:, :LEPTON, j] = log_odds(tags[name[3:]])
            elif name != "charge":
                x[:, :LEPTON, j] = tags[name] if name in tags else column("Jets", name)
        x[:, :LEPTON][~mask] = np.nan

        for j, name in enumerate(("pt", "mass", "eta", "sin_phi", "cos_phi")):
            x[:, LEPTON, j] = column("Lepton", name)
            x[:, MET, j] = 0 if name in ("mass", "eta") else column("Met", name)
        # Rounding in the files leaves some lepton masses just below zero.
        x[:, LEPTON:, :2] = np.log1p(np.maximum(x[:, LEPTON:, :2], 0))
        charge = column("Lepton", "charge")
        x[:, LEPTON, FEATURES.index("charge")] = charge

    # The charge log-odds are signed by the lepton charge, as in the merged graph.
    negative = charge < 0
    versus, plus, minus = (FEATURES.index("lo_ParT" + name) for name in ("PosvsNeg", "Positive", "Negative"))
    x[negative, :, versus] *= -1
    x[negative, :, plus], x[negative, :, minus] = x[negative, :, minus], x[negative, :, plus]

    x[..., -3:] = 0
    x[:, :LEPTON, -3][mask] = 1
    x[:, LEPTON, -2] = x[:, MET, -1] = 1
    present = x[..., -3:].any(-1)
    if np.isinf(x).any() or np.isnan(x[..., :5][present]).any():
        raise ValueError("Infinite input, or missing kinematics of a jet, the lepton or the missing momentum")
    return x, jets


def batch(x, jets, rows):
    """Node features [B, J + 2, 41] with J the largest jet count in the batch. The last two are lepton and MET."""
    return x[rows][:, [*range(jets[rows].max()), LEPTON, MET]]


def batch_rows(jets, size, rng=None):
    """Event rows of each batch: file order, or with rng shuffled into full batches of similar jet count."""
    if rng is None:
        return [np.arange(i, min(i + size, len(jets))) for i in range(0, len(jets), size)]
    order = rng.permutation(len(jets))
    pools = [order[i:i + 50 * size] for i in range(0, len(order), 50 * size)]
    order = np.concatenate([pool[np.argsort(jets[pool], kind="stable")] for pool in pools])
    full = [order[i:i + size] for i in range(0, len(order) - size + 1, size)]
    return [np.sort(full[i]) for i in rng.permutation(len(full))]
