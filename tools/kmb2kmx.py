"""Convert a .kmb circuit to .kmx text (our own codec; no competition or third-party code runs).

Opcode byte: low 7 bits = gate, bit 7 = "if bN" condition (operand in section 9).
Operand sections: 2/3/4 three-qubit, 5/6 two-qubit, 7 one-qubit, 8 bit operand, 9 condition bit.
Z_POW angles (section 10) are signed 128-bit fixed point: angle = value / 2^127, printed mod 2 exactly.

Usage: python tools/kmb2kmx.py IN.kmb OUT.kmx   (checked byte-exact against the official dump of bb676b95)
"""
import struct, sys
from decimal import Decimal, getcontext
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from dqi_reroll import parse

NAME = {0x00: "NEG", 0x01: "POP_CONDITION", 0x10: "Z", 0x11: "X", 0x12: "RESET", 0x13: "Z_POW", 0x20: "CZ", 0x21: "CX",
        0x22: "SWAP", 0x30: "CCZ", 0x31: "CCX", 0x32: "CSWAP", 0x40: "BIT_STORE0", 0x41: "BIT_STORE1", 0x42: "BIT_INVERT",
        0x50: "HMR", 0x01 | 0x80: "PUSH_CONDITION"}
THREE, TWO, ONE, BIT = {0x30, 0x31, 0x32}, {0x20, 0x21, 0x22}, {0x10, 0x11, 0x12, 0x13, 0x50}, {0x40, 0x41, 0x42, 0x50}
getcontext().prec = 200


def angle_text(b16):
    lo, hi = struct.unpack("<Qq", b16)
    v = (hi << 64) | lo
    a = (Decimal(v) / (Decimal(2) ** 127)) % 2
    if a < 0: a += 2
    s = format(a.normalize(), "f")
    return s


def registers(regs):
    out = []
    for r in regs:
        nlen, width = struct.unpack_from("<II", r, 16)
        name = r[24:24 + nlen].decode()
        vals = np.frombuffer(r[24 + nlen:24 + nlen + 4 * width], np.uint32)
        out.append((name, [(bool(v & 0x80000000), int(v & 0x7FFFFFFF)) for v in vals]))
    return out


def convert(data):
    h, regs, sec = parse(data)
    code = np.frombuffer(sec[1], np.uint8)
    u = {i: np.frombuffer(sec[i], np.uint32) for i in range(2, 10) if i in sec}
    ang = sec.get(10, b"")
    c = {i: 0 for i in range(2, 11)}
    lines = []
    for ri, (name, wires) in enumerate(registers(regs)):
        for isq, v in wires:
            lines.append(f"APPEND_TO_REGISTER {'q' if isq else 'b'}{v} r{ri}")
        lines.append(f'REGISTER r{ri} "{name}"')
    for op in code.tolist():
        base, cond = op & 0x7F, op >= 0x80
        if op == 0x81:
            lines.append(f"PUSH_CONDITION if b{u[9][c[9]]}"); c[9] += 1; continue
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
        lines.append(" ".join([NAME[base]] + args))
    return lines


if __name__ == "__main__":
    lines = convert(open(sys.argv[1], "rb").read())
    open(sys.argv[2], "w", newline="\n").write("\n".join(lines) + "\n")
    print(len(lines), "lines")
