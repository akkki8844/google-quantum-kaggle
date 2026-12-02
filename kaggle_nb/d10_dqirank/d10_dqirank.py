"""d10 (from d9): GF(2) rank of the 900 live wires at sampled full-width ops of the DQI 3fb3bafb, to test for a free
CNOT lend (a wire that is an XOR of others plus a constant on every shot). d9 text follows.
d9: width anatomy of the DQI 3fb3bafb (The Loose Goose, on Tony Li's 4b572141; Syed Asad Ali line), our own code.
Bit-packed simulation on real drawn shots. Per op it tracks which wires are live (nonzero on some shot) and records:
  * per 100k-op bucket: max / min live wires and Toffoli-like gates executed (mean per shot);
  * a histogram of the live count;
  * per wire: ops live, ops live while the total live count >= T (T in THR), live intervals, first/last live op,
    and whether the wire belongs to a syndrome register.
Purpose: find which phases and which work wires set the 900-qubit peak, to price a narrower decoder.
"""
import glob, hashlib, json, os, struct, sys, time, zipfile
from pathlib import Path
import numpy as np
import numba as nb

T0 = time.time()
def log(*a): print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
WANT = "3fb3bafb"
SCREEN_SHOTS = int(os.environ.get("SCREEN_SHOTS", 4096))
CONFIRM_SHOTS = int(os.environ.get("CONFIRM_SHOTS", 32768))
MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")

def parse(data):
    assert data[:16] == MAGIC
    h = list(struct.unpack_from("<4I9Q", data, 16))
    pos, regs, sec = 104, [], {}
    while pos < len(data):
        i, n = struct.unpack_from("<QQ", data, pos)
        if i == 0: regs.append(data[pos:pos + 16 + n])
        else: sec[i] = data[pos + 16:pos + 16 + n]
        pos += 16 + n
    return h, regs, sec

def masks(code):
    b = code & 127
    return (np.isin(b, [0x30, 0x31, 0x32]), np.isin(b, [0x20, 0x21, 0x22]), np.isin(b, [0x10, 0x11, 0x12, 0x13, 0x50]),
            np.isin(b, [0x40, 0x41, 0x42, 0x50]), code >= 128)

def decode(sec):
    code = np.frombuffer(sec[1], np.uint8).copy()
    m3, m2, m1, mb, mc = masks(code)
    N = len(code); q = np.full((N, 3), -1, np.int32)
    u = lambda i: np.frombuffer(sec[i], np.uint32).astype(np.int32)
    q[m3, 0], q[m3, 1], q[m3, 2] = u(2), u(3), u(4)
    q[m2, 0], q[m2, 1] = u(5), u(6)
    q[m1, 0] = u(7)
    bit = np.full(N, -1, np.int32); bit[mb] = u(8)
    cnd = np.full(N, -1, np.int32); cnd[mc] = u(9)
    return code, q, bit, cnd

def registers(regs):
    out = {}
    for r in regs:
        nlen, width = struct.unpack_from("<II", r, 16)
        name = r[24:24 + nlen].decode()
        vals = np.frombuffer(r[24 + nlen:24 + nlen + 4 * width], np.uint32)
        out[name] = [(bool(v & 0x80000000), int(v & 0x7FFFFFFF)) for v in vals]
    return out

THR = np.array([880, 885, 890, 895, 898, 900], np.int64)
BUCK = 100000


@nb.njit(cache=False)
def popc(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@nb.njit(cache=False)
def run(code, q, bit, cnd, Q, S, B, seed, thr, snaps, snap_at):
    N = code.shape[0]; W = S.shape[1]; NT = thr.shape[0]
    FULL = np.uint64(0xFFFFFFFFFFFFFFFF)
    stack = np.zeros((64, W), np.uint64); stack[0, :] = FULL; sp = 0
    m = np.empty(W, np.uint64)
    rs = np.uint64(seed) | np.uint64(1)
    nb_ = N // 100000 + 1
    bmax = np.zeros(nb_, np.int64); bmin = np.full(nb_, 1 << 30, np.int64); btof = np.zeros(nb_, np.float64)
    hist = np.zeros(Q + 1, np.int64)
    live = np.zeros(Q, np.bool_)
    for x in range(Q):
        for w in range(W):
            if S[x, w] != 0:
                live[x] = True
                break
    L = 0
    for x in range(Q):
        if live[x]:
            L += 1
    G = np.zeros(NT, np.int64)
    ns = 0; nextmark = 1
    start = np.zeros((Q, NT), np.int64)
    acc = np.zeros((Q, NT), np.int64)
    lstart = np.zeros(Q, np.int64); lops = np.zeros(Q, np.int64); nint = np.zeros(Q, np.int64)
    first = np.full(Q, -1, np.int64); lastl = np.full(Q, -1, np.int64)
    for x in range(Q):
        if live[x]:
            first[x] = 0; nint[x] = 1
    for p in range(N):
        c = code[p]; base = c & 127
        bk = p // 100000
        if c == 0x81:
            b0 = cnd[p]
            for w in range(W): stack[sp + 1, w] = stack[sp, w] & B[b0, w]
            sp += 1
        elif c == 0x01:
            sp -= 1
        else:
            if c >= 128:
                b0 = cnd[p]
                for w in range(W): m[w] = stack[sp, w] & B[b0, w]
            else:
                for w in range(W): m[w] = stack[sp, w]
            a0 = q[p, 0]; a1 = q[p, 1]; a2 = q[p, 2]
            if base == 0x30 or base == 0x31 or base == 0x32:
                cnt = np.uint64(0)
                for w in range(W): cnt += popc(m[w])
                btof[bk] += float(cnt)
            if base == 0x31:
                for w in range(W): S[a2, w] ^= S[a0, w] & S[a1, w] & m[w]
            elif base == 0x32:
                for w in range(W):
                    d = (S[a1, w] ^ S[a2, w]) & S[a0, w] & m[w]; S[a1, w] ^= d; S[a2, w] ^= d
            elif base == 0x21:
                for w in range(W): S[a1, w] ^= S[a0, w] & m[w]
            elif base == 0x22:
                for w in range(W):
                    d = (S[a0, w] ^ S[a1, w]) & m[w]; S[a0, w] ^= d; S[a1, w] ^= d
            elif base == 0x11:
                for w in range(W): S[a0, w] ^= m[w]
            elif base == 0x12:
                for w in range(W): S[a0, w] &= ~m[w]
            elif base == 0x50:
                b1 = bit[p]
                for w in range(W):
                    rs ^= rs << np.uint64(13); rs ^= rs >> np.uint64(7); rs ^= rs << np.uint64(17)
                    B[b1, w] = (B[b1, w] & ~m[w]) | (rs & m[w])
                    S[a0, w] &= ~m[w]
            elif base == 0x40:
                b1 = bit[p]
                for w in range(W): B[b1, w] &= ~m[w]
            elif base == 0x41:
                b1 = bit[p]
                for w in range(W): B[b1, w] |= m[w]
            elif base == 0x42:
                b1 = bit[p]
                for w in range(W): B[b1, w] ^= m[w]
            for k in range(3):
                x = q[p, k]
                if x < 0:
                    continue
                nz = False
                for w in range(W):
                    if S[x, w] != 0:
                        nz = True
                        break
                if nz and not live[x]:
                    live[x] = True; L += 1; lstart[x] = p; nint[x] += 1
                    if first[x] < 0:
                        first[x] = p
                    for t in range(NT): start[x, t] = G[t]
                elif (not nz) and live[x]:
                    live[x] = False; L -= 1; lops[x] += p - lstart[x]; lastl[x] = p
                    for t in range(NT): acc[x, t] += G[t] - start[x, t]
        hist[L] += 1
        for t in range(NT):
            if L >= thr[t]:
                G[t] += 1
        if L == Q and ns < snaps.shape[0] and G[NT - 1] >= nextmark:
            snaps[ns, :, :] = S
            snap_at[ns] = p
            ns += 1
            nextmark = G[NT - 1] + 15000
        if L > bmax[bk]:
            bmax[bk] = L
        if L < bmin[bk]:
            bmin[bk] = L
    for x in range(Q):
        if live[x]:
            lops[x] += N - lstart[x]; lastl[x] = N
            for t in range(NT): acc[x, t] += G[t] - start[x, t]
    return bmax, bmin, btof, hist, acc, lops, nint, first, lastl, G


def gf2_rank(M):
    """Rank over GF(2) of the wire rows plus an all-ones row (constant). Rows are bit vectors over shots.
    Returns (rank, first dependent wire or -1)."""
    rows = [int.from_bytes(np.ascontiguousarray(M[x]).tobytes(), "little") for x in range(M.shape[0])]
    ones = (1 << (64 * M.shape[1])) - 1
    basis = {}
    def add(v):
        while v:
            h = v.bit_length() - 1
            if h in basis: v ^= basis[h]
            else:
                basis[h] = v; return True
        return False
    add(ones)
    dep = -1
    for x, v in enumerate(rows):
        if not add(v) and dep < 0: dep = x
    return len(basis), dep


def main():
    comp = next(p.parent for p in INPUT.rglob("verifiers") if (p / "dqi").is_dir())
    sys.path[:0] = [str(comp / "kickmix"), str(comp / "verifiers" / "dqi")]
    import kickmix as km
    import verify_submission_dqi as V
    data = None
    for z in glob.glob(str(INPUT / "**" / "*.zip"), recursive=True):
        try:
            with zipfile.ZipFile(z) as f:
                for n in f.namelist():
                    if n.rsplit("/", 1)[-1] == "dqi.kmb":
                        b_ = f.read(n)
                        if hashlib.sha256(b_).hexdigest()[:8] == WANT:
                            data = b_
                            break
        except Exception:
            pass
        if data is not None:
            break
    assert data is not None, "file not found"
    h, regs, sec = parse(data); code, q, bit, cnd = decode(sec); Q, NB = h[1], h[2]
    R = registers(regs)
    Sq = [[v for isq, v in R[f"S{i}"]] for i in range(70)]; Eb = [[v for isq, v in R[f"E{j}"]] for j in range(4095)]
    regq = {v for s_ in Sq for v in s_}
    log("file", WANT, "Q", Q, "ops", len(code))
    tables = V.FieldTables(km.GF2Field(12))
    wp = V.optimal_dqi_weights(4095, 35, 12, 2016) ** 2
    rows = np.arange(1, 71, dtype=np.int64)[:, None]
    SH = int(os.environ.get("SHOTS", 4096)); W = SH // 64
    rng = np.random.default_rng(9000)
    ks = rng.choice(36, size=SH, p=wp)
    mbuc = rng.integers(0, 4095, size=(SH, 4095), endpoint=True, dtype=np.int64)
    syn = np.zeros((SH, 70), np.int64)
    for sh in range(SH):
        k = int(ks[sh])
        if k == 0:
            continue
        pos = rng.choice(4095, size=k, replace=False); vals = rng.integers(1, 4095, size=k, endpoint=True, dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
        syn[sh] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)

    def pack(bits):
        return np.packbits(bits.reshape(W, 64)[:, ::-1], axis=1).view(">u8").astype(np.uint64).ravel()
    S = np.zeros((Q, W), np.uint64); B = np.zeros((NB, W), np.uint64)
    for i in range(70):
        for j, x in enumerate(Sq[i]): S[x] = pack(((syn[:, i] >> j) & 1) == 1)
    for i in range(4095):
        for j, x in enumerate(Eb[i]): B[x] = pack(((mbuc[:, i] >> j) & 1) == 1)
    snaps = np.zeros((320, Q, W), np.uint64); snap_at = np.full(320, -1, np.int64)
    bmax, bmin, btof, hist, acc, lops, nint, first, lastl, G = run(code, q, bit, cnd, Q, S, B, 11, THR, snaps, snap_at)
    res = []
    for i in range(320):
        if snap_at[i] < 0: break
        r, dep = gf2_rank(snaps[i])
        res.append(dict(op=int(snap_at[i]), rank=r, dep=dep))
        if i % 20 == 0: log("snap", i, int(snap_at[i]), "rank", r, "of", Q + 1)
    (OUT / "d10_rank.json").write_text(json.dumps(res))
    log("snaps", len(res), "min rank", min(x["rank"] for x in res), "max", max(x["rank"] for x in res))
    out = dict(file=WANT, Q=int(Q), ops=int(len(code)), shots=SH, thr=THR.tolist(), G=G.tolist(),
               bucket=BUCK, bmax=bmax.tolist(), bmin=bmin.tolist(), btof=(btof / SH).tolist(),
               hist={int(i): int(v) for i, v in enumerate(hist) if v},
               wires=[dict(w=x, syn=x in regq, live_ops=int(lops[x]), intervals=int(nint[x]), first=int(first[x]),
                           last=int(lastl[x]), at=acc[x].tolist()) for x in range(Q)],
               syn_wires=[Sq[i] for i in range(70)])
    (OUT / "d9_width_copy.json").write_text(json.dumps(out))
    log("mean tof", float(btof.sum() / SH), "max live", int(bmax.max()), "G", G.tolist())
    log("done")


main()
