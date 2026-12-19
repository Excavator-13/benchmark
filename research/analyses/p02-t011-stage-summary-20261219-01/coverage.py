"""Read-only T010 coverage diagnostic. Python standard library, NPY v1."""
import ast
import struct
import zipfile
from pathlib import Path
from statistics import mean, median

run = "p02-t010-shared-graph-20261219T015441Z"
root = Path(__file__).resolve().parents[2] / "runs" / run / "return/research/runs" / run / "report"


def read(archive, key, mask=False):
    data = archive.read(key + ".npy")
    assert data[:8] == b"\x93NUMPY\x01\x00"
    offset = 10 + int.from_bytes(data[8:10], "little")
    header = ast.literal_eval(data[10:offset].decode("ascii"))
    assert not header["fortran_order"]
    if mask:
        assert header["shape"] == (2335,) and header["descr"] == "|b1"
        return {i for i, x in enumerate(data[offset:]) if x}
    assert header["shape"] == (4, 2335, 3) and header["descr"] == "<f8"
    return struct.unpack("<28020d", data[offset:])


with zipfile.ZipFile(root / "evidence.npz") as evidence:
    y = read(evidence, "labels")
    pub = read(evidence, "published_covered", True)
    cos = read(evidence, "cosine_covered", True)
    assert pub <= cos and (len(pub), len(cos)) == (314, 2308)


def errors(pattern):
    arrays = [read(pred, pattern.format(s=s, g=g)) for s in range(3)
              for g in (range(3) if "{g}" in pattern else [0])]
    return [sum(abs(a[i] - v) for a in arrays) / len(arrays) for i, v in enumerate(y)]


with zipfile.ZipFile(root / "predictions.npz") as pred:
    methods = [errors(k) for k in ("self-a0-s{s}", "published-a0.5-s{s}",
               "shuffled-a0.5-s{s}-g{g}", "cosine-a0.5-s{s}", "shuffled_cosine-g{g}-a0.5-s{s}")]

for group in (pub, cos - pub):
    def mae(a, node, windows=range(4)):
        return mean(a[(w * 2335 + node) * 3 + h] for w in windows for h in range(3))

    print(len(group), "MAE", [round(mean(mae(a, i) for i in group), 3) for a in methods])
    for ref in (methods[4], methods[0]):
        delta = sorted(mae(ref, i) - mae(methods[3], i) for i in group)
        print("wins", sum(x > 0 for x in delta), "median", median(delta),
              "mean excluding 10 largest gains", mean(delta[:-10]))
        print("window gaps", [round(mean(mae(ref, i, [w]) - mae(methods[3], i, [w])
                                         for i in group), 2) for w in range(4)])
