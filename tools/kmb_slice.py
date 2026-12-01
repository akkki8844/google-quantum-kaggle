"""Print a slice of a large .kmb as .kmx-style text without decoding the whole file (our own codec).

Usage: python tools/kmb_slice.py FILE.kmb|ZIP:member START END
Operand counters are found by counting opcode classes in chunks before START.
"""
import struct, sys, zipfile
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from dqi_reroll import parse
from kmb2kmx import NAME, THREE, TWO, ONE, BIT, angle_text


def load(spec):
    if ":" in spec and spec.split(":", 1)[0].endswith(".zip"):
        z, m = spec.split(":", 1)
        return zipfile.ZipFile(z).read(m)
    return open(spec, "rb").read()


def counts(code):
    b = code & 0x7F
    c = {}
    c[2] = int(np.isin(b, list(THREE)).sum())
    c[5] = int(np.isin(b, list(TWO)).sum())
    c[7] = int(np.isin(b, list(ONE)).sum())
    c[8] = int(np.isin(b, list(BIT)).sum())
    c[9] = int((code >= 0x80).sum())
    c[10] = int((b == 0x13).sum())
    return c


def main():
    data = load(sys.argv[1]); s0, s1 = int(sys.argv[2]), int(sys.argv[3])
    h, regs, sec = parse(data)
    code = np.frombuffer(sec[1], np.uint8)
    c = {i: 0 for i in (2, 5, 7, 8, 9, 10)}
    CH = 1 << 24
    for a in range(0, s0, CH):
        part = code[a:min(s0, a + CH)]
        for k, v in counts(part).items(): c[k] += v
    u = {i: np.frombuffer(sec[i], np.uint32) for i in range(2, 10) if i in sec}
    ang = sec.get(10, b"")
    for p in range(s0, min(s1, len(code))):
        op = int(code[p]); base, cond = op & 0x7F, op >= 0x80
        if op == 0x81:
            print(p, f"PUSH_CONDITION if b{u[9][c[9]]}"); c[9] += 1; continue
        args = []
        if base in THREE:
            args = [f"q{u[2][c[2]]}", f"q{u[3][c[2]]}", f"q{u[4][c[2]]}"]; c[2] += 1
        elif base in TWO:
            args = [f"q{u[5][c[5]]}", f"q{u[6][c[5]]}"]; c[5] += 1
        elif base in ONE:
            args = [f"q{u[7][c[7]]}"]; c[7] += 1
        if base in BIT:
            args.append(f"b{u[8][c[8]]}"); c[8] += 1
        if base == 0x13:
            args.append(angle_text(ang[16 * c[10]:16 * c[10] + 16])); c[10] += 1
        if cond:
            args += ["if", f"b{u[9][c[9]]}"]; c[9] += 1
        print(p, " ".join([NAME[base]] + args))


if __name__ == "__main__":
    main()
