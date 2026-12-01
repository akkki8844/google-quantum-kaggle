"""v21: v20 with the DQI chosen by expected private cost (paired failure rates from our d8 simulator run).
v20 text: best-per-task merge over the current public frontier (2026-12-01) plus our v18.
Collects every invsqrt.kmb, dqi.kmb and dfthcsos bundle in the attached notebook outputs (zips and loose files),
dedupes by sha256, runs the official verifiers on each unique candidate at the default salt, picks the cheapest
PASS per task, re-checks the picks at extra salts, and writes submission.zip only if every pick passes everywhere.
Lineage credits: Syed Asad Ali (Apache-2.0 generators), maoxin123, goodpjw2008, kozykappa, areebbb, asteriospanoras,
alexchilton, ozertuu, lestep, konradbhopenottaken, mizeroluckygall, prvsiyan, b05204047elias, darkgobelin,
sachchidanandadaki, leotang09, rithvikredrouthu, tonylica and the authors credited in their notices."""
import glob, hashlib, json, os, subprocess, sys, time, zipfile
from pathlib import Path
INPUT, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/v21")
comp = next(p.parent for p in INPUT.rglob("verifiers") if (p / "dfthcsos").is_dir())
def h(b): return hashlib.sha256(b).hexdigest()[:8]
inv, dqi, chem, notices, origin = {}, {}, {}, {}, {}
def add(kind, b, src):
    k = h(b)
    (inv if kind == "inv" else dqi).setdefault(k, b)
    origin.setdefault(k, src)
def add_chem(files, src):
    if "submission.npz" not in files: return
    k = h(files["submission.npz"])
    if k not in chem: chem[k] = files; origin.setdefault(k, src)
for z in glob.glob(str(INPUT / "**" / "*.zip"), recursive=True):
    if Path(z).is_relative_to(comp): continue
    try: f = zipfile.ZipFile(z); names = f.namelist()
    except Exception: continue
    for n in names:
        base = n.rsplit("/", 1)[-1]
        if base == "invsqrt.kmb": add("inv", f.read(n), z)
        if base == "dqi.kmb": add("dqi", f.read(n), z)
        if base.upper().startswith("NOTICE"):
            notices.setdefault(z.split("/")[3] + ":" + n, f.read(n))
    for n in names:
        if n.endswith("dfthcsos/submission.npz"):
            pre = n[: -len("submission.npz")]
            add_chem({m[len(pre):]: f.read(m) for m in names if m.startswith(pre) and not m.endswith("/")}, z)
for p in INPUT.rglob("*.kmb"):
    if p.is_relative_to(comp): continue
    if p.name == "invsqrt.kmb": add("inv", p.read_bytes(), str(p))
    if p.name == "dqi.kmb": add("dqi", p.read_bytes(), str(p))
for p in INPUT.rglob("submission.npz"):
    if p.is_relative_to(comp) or p.parent.name != "dfthcsos": continue
    add_chem({str(q.relative_to(p.parent)): q.read_bytes() for q in p.parent.rglob("*") if q.is_file()}, str(p))
print("unique inv", len(inv), "dqi", len(dqi), "chem", len(chem), flush=True)
TMP.mkdir(parents=True, exist_ok=True)
def run(args):
    v = subprocess.run([sys.executable] + args, cwd=comp / "verifiers", env=dict(os.environ, PYTHONPATH=str(comp / "kickmix")),
                       capture_output=True, text=True)
    try: r = json.loads(v.stdout[v.stdout.index("{"):]); r.pop("shot_operation_counts", None)
    except ValueError: r = {"status": "UNPARSED", "tail": v.stdout[-600:], "err": v.stderr[-600:]}
    return r
res = {"origin": origin, "chem": {}, "inv": {}, "dqi": {}, "salts": {}}
def save(): (OUT / "v21_results.json").write_text(json.dumps(res, indent=1, default=str))
for k, b in inv.items():
    p = TMP / f"inv_{k}.kmb"; p.write_bytes(b); t = time.time()
    r = run(["invsqrt/verify_submission_invsqrt.py", str(p)])
    res["inv"][k] = {"status": r.get("status"), "score": r.get("score"), "Q": r.get("num_qubits"),
                     "worst": r.get("worst_error_over_tolerance"), "err": r.get("error") or r.get("tail"), "s": round(time.time() - t)}
    print("inv", k, res["inv"][k], flush=True); save()
for k, files in chem.items():
    d = TMP / f"chem_{k}"
    for m, b in files.items():
        q = d / m; q.parent.mkdir(parents=True, exist_ok=True); q.write_bytes(b)
    r = run(["dfthcsos/verify.py", str(d)])
    res["chem"][k] = {"status": r.get("status"), "score": r.get("score"), "Q": r.get("num_qubits"), "T": r.get("toffoli_count"),
                      "lam": r.get("lambda_eff"), "err": r.get("error") or r.get("tail")}
    print("chem", k, res["chem"][k], flush=True); save()
import math
def log_binom_cdf(k, n, p):
    lp, lq = math.log(p), math.log1p(-p)
    t = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq for j in range(k + 1)]
    m = max(t); return m + math.log(sum(math.exp(x - m) for x in t))
def eps_plus(k, n=102400):
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if log_binom_cdf(k, n, mid) > math.log(2.0 ** -128): lo = mid
        else: hi = mid
    return hi
def R(k): return math.log(2) / -math.log(0.5 + 2 * math.sqrt(eps_plus(k)))
RK = [R(k) for k in range(15)]
rates = json.loads(next(INPUT.rglob("d8_rates.json")).read_text())
exp = {}
for k, v in rates.items():
    if k not in dqi: continue
    lam = v["fails"] / v["total"] * 102400
    er = sum(math.exp(-lam) * lam ** j / math.factorial(j) * RK[j] for j in range(15))
    exp[k] = dict(per_draw=lam, mean_tof=v["mean_tof"], Q=v["Q"], expected_cost=er * v["Q"] ** 2 * v["mean_tof"], shots=v["total"])
res["dqi_expected"] = exp
order = sorted(exp, key=lambda k: exp[k]["expected_cost"])
print("DQI by expected cost", [(k, round(exp[k]["expected_cost"] / 1e9, 3), round(exp[k]["per_draw"], 3)) for k in order], flush=True)
for k in order[:2]:
    b = dqi[k]; p = TMP / f"dqi_{k}.kmb"; p.write_bytes(b); t = time.time()
    r = run(["dqi/verify_submission_dqi.py", str(p), "--max-workers", "4"])
    res["dqi"][k] = {"status": r.get("status"), "score": r.get("score"), "Q": r.get("num_qubits"), "value_errors": r.get("value_errors"),
                     "phase_errors": r.get("phase_errors"), "err": r.get("error") or r.get("tail"), "s": round(time.time() - t)}
    print("dqi", k, res["dqi"][k], flush=True); save()
def best(d):
    ok = {k: v for k, v in d.items() if v["status"] == "PASS" and v["score"]}
    return min(ok, key=lambda k: ok[k]["score"]) if ok else None
bi, bc = best(res["inv"]), best(res["chem"])
bd = next((k for k in order if res["dqi"].get(k, {}).get("status") == "PASS"), None)
res["pick"] = {"inv": bi, "dqi": bd, "chem": bc}; print("picks", res["pick"], flush=True); save()
assert bi and bd and bc
ok = True
for s in ("private-a", "q7"):
    r = run(["invsqrt/verify_submission_invsqrt.py", str(TMP / f"inv_{bi}.kmb"), "--salt", s])
    res["salts"]["inv_" + s] = {"status": r.get("status"), "score": r.get("score"), "worst": r.get("worst_error_over_tolerance")}
    ok &= r.get("status") == "PASS"; print("inv salt", s, res["salts"]["inv_" + s], flush=True); save()
r = run(["dqi/verify_submission_dqi.py", str(TMP / f"dqi_{bd}.kmb"), "--max-workers", "4", "--salt", "private-a"])
res["salts"]["dqi_private-a"] = {"status": r.get("status"), "score": r.get("score"), "value_errors": r.get("value_errors"),
                                 "phase_errors": r.get("phase_errors")}
ok &= r.get("status") == "PASS"; print("dqi salt private-a", res["salts"]["dqi_private-a"], flush=True)
ref = {"invsqrt": 2076774.233715282, "dqi": 24439463583672.93, "dfthcsos": 3355599588.3155375}
res["gm_default"] = (ref["invsqrt"] / res["inv"][bi]["score"] * ref["dqi"] / res["dqi"][bd]["score"]
                     * ref["dfthcsos"] / res["chem"][bc]["score"]) ** (1 / 3)
res["all_salts_ok"] = ok
print("GM default", res["gm_default"], "all salts ok", ok, flush=True); save()
if ok:
    files = {"invsqrt.kmb": inv[bi], "dqi.kmb": dqi[bd], **{"dfthcsos/" + m: b for m, b in chem[bc].items()}}
    with zipfile.ZipFile(OUT / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n in sorted(files): z.writestr(n, files[n])
    lines = [f"Best-per-task merge: invsqrt {bi} ({origin[bi]}), DQI {bd} ({origin[bd]}), chemistry {bc} ({origin[bc]}). "
             "All on Syed Asad Ali's Apache-2.0 generators; credits to the public notebook authors listed in the kernel header. "
             "Upstream notices follow.\n"]
    for m, b in sorted(notices.items()): lines.append(f"\n=== {m} ===\n" + b.decode("utf-8", "replace"))
    (OUT / "NOTICE.txt").write_text("".join(lines))
save()
