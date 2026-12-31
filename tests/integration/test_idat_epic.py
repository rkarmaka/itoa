import gzip
import struct

import numpy as np
import pytest
from scipy.stats import norm

from itoa.io.idat import read_idat
from itoa.preprocessing import epic


def _idat_bytes(address, mean, nbeads):
    n = len(address)
    payload = [(1000, struct.pack("<i", n)), (102, np.asarray(address, "<i4").tobytes()),
               (104, np.asarray(mean, "<u2").tobytes()), (107, np.asarray(nbeads, "u1").tobytes())]
    header_len = 16 + 10 * len(payload)
    table, body, offset = b"", b"", header_len
    for code, blob in payload:
        table += struct.pack("<Hq", code, offset)
        body += blob
        offset += len(blob)
    return b"IDAT" + struct.pack("<q", 3) + struct.pack("<i", len(payload)) + table + body


def test_read_idat_round_trip(tmp_path):
    path = tmp_path / "x_Grn.idat.gz"
    path.write_bytes(gzip.compress(_idat_bytes([10, 20, 30], [100, 2000, 65535], [3, 0, 12])))
    out = read_idat(path)
    assert out["address"].tolist() == [10, 20, 30]
    assert out["mean"].tolist() == [100, 2000, 65535]
    assert out["n_beads"].tolist() == [3, 0, 12]


def test_read_idat_rejects_bad_magic(tmp_path):
    path = tmp_path / "bad.idat"
    path.write_bytes(b"NOPE" + b"\x00" * 40)
    with pytest.raises(ValueError):
        read_idat(path)


def _arrays():
    manifest = {"address_a": np.array([1, 2, 4]), "address_b": np.array([-1, 3, 5]),
                "design": np.array(["II", "I", "I"]), "color": np.array(["", "Red", "Grn"])}
    addresses = np.array([1, 2, 3, 4, 5, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100])
    green = {"address": addresses, "mean": np.array([800, 50, 60, 300, 900] + [100 + i for i in range(11)], float),
             "n_beads": np.array([9, 9, 2, 9, 9] + [9] * 11)}
    red = {"address": addresses, "mean": np.array([200, 700, 100, 40, 30] + [200 + 2 * i for i in range(11)], float),
           "n_beads": green["n_beads"]}
    return manifest, green, red


def test_probe_signals_follow_infinium_design():
    manifest, green, red = _arrays()
    s = epic.probe_signals(green, red, manifest)
    assert s["m"].tolist() == [800, 100, 900]   # II: green A; I-Red: red B; I-Grn: green B
    assert s["u"].tolist() == [200, 700, 300]   # II: red A; I-Red: red A; I-Grn: green A
    assert s["beads"].tolist() == [9, 2, 9]     # Type I takes the smaller of the two bead counts
    assert epic.beta(s["m"], s["u"]).tolist() == pytest.approx([800 / 1100, 100 / 900, 900 / 1300])


def test_detection_p_matches_minfi_definition():
    manifest, green, red = _arrays()
    s = epic.probe_signals(green, red, manifest)
    neg_addr = np.arange(90, 101)
    neg = epic.negative_control_stats(green, red, neg_addr)
    g = np.array([100 + i for i in range(11)], float)
    r = np.array([200 + 2 * i for i in range(11)], float)
    assert neg["green_mu"] == np.median(g) and neg["red_sd"] == pytest.approx(1.4826 * np.median(np.abs(r - np.median(r))))
    p = epic.detection_p(s, neg)
    assert p[0] == pytest.approx(norm.sf(200 + 800, neg["red_mu"] + neg["green_mu"], neg["red_sd"] + neg["green_sd"]))
    assert p[1] == pytest.approx(norm.sf(700 + 100, 2 * neg["red_mu"], 2 * neg["red_sd"]))
    assert p[2] == pytest.approx(norm.sf(300 + 900, 2 * neg["green_mu"], 2 * neg["green_sd"]))


def test_sex_rule():
    chrom = np.array(["X", "X", "Y", "Y", "1"])
    female = epic.sex_statistic(np.array([500, 500, 5, 5, 500.0]), np.array([500, 500, 5, 5, 500.0]), chrom)
    male = epic.sex_statistic(np.array([250, 250, 200, 200, 500.0]), np.array([250, 250, 200, 200, 500.0]), chrom)
    assert epic.predicted_sex(female["y_minus_x"]) == "F" and epic.predicted_sex(male["y_minus_x"]) == "M"
