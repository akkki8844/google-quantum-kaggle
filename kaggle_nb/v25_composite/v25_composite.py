"""v25: best-per-task merge over the public frontier of 2026-12-13 (33.63287 sets) plus our v23 output.
Candidates already verified in v20 (and not cheaper) are skipped, except the DQI picks 3bfc0146 / 3fb3bafb.
Collects every invsqrt.kmb, dqi.kmb and dfthcsos bundle in the attached notebook outputs (zips and loose files),
dedupes by sha256, runs the official verifiers on each unique candidate at the default salt, picks the cheapest
PASS per task, re-checks the picks at extra salts, and writes submission.zip only if every pick passes everywhere.
Lineage credits: Syed Asad Ali (Apache-2.0 generators), maoxin123, goodpjw2008, kozykappa, areebbb, asteriospanoras,
alexchilton, ozertuu, lestep, konradbhopenottaken, mizeroluckygall, prvsiyan, b05204047elias, darkgobelin,
sachchidanandadaki, leotang09, rithvikredrouthu, tonylica and the authors credited in their notices."""
import glob, hashlib, json, os, subprocess, sys, time, zipfile
from pathlib import Path
INPUT, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/v25")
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
SKIP_INV = {"c52e0b94", "764422f0", "fb9f8e5a", "bb676b95", "6709af70", "af767af2", "dbb2ada3", "25ac10da", "321aff83", "446917c9", "4bce5fc0", "c04bf1d0", "e8620457", "19ac00a3", "4c903fac", "dc99b31b", "0dee9291", "648b715b"}
SKIP_CHEM = {"ebad3710", "1d30fb22", "25ac10da", "508364c7", "6a16f180", "cb4ff0b9", "7ec86d2a", "6d455bb8", "793fd44b", "4f814bfe", "6418ec8e", "721a4c28", "80d5b751", "a066c07f", "c380ae55", "f80c3b08", "27ee56ef", "33cf4f88", "6397f39e", "6d763770", "91b65cdf", "c2391a35", "17ab64d3", "225822ff", "34fc73d6", "45604eb2", "5ac42eb5", "72da60cf", "738527f3", "a377d731", "b324f7ea", "d93e4a85", "e4fe563a"}
SKIP_DQI = {"dbb2ada3", "4b572141", "6f292c66", "1e6787a0", "7cbe8ecf", "3fb3bafb", "46b9e67f", "d856de9b", "3bfc0146"}
for k in list(inv):
    if k in SKIP_INV: inv.pop(k)
for k in list(chem):
    if k in SKIP_CHEM: chem.pop(k)
for k in list(dqi):
    if k in SKIP_DQI: dqi.pop(k)
print("unique inv", len(inv), "dqi", len(dqi), "chem", len(chem), flush=True)
TMP.mkdir(parents=True, exist_ok=True)
def run(args):
    v = subprocess.run([sys.executable] + args, cwd=comp / "verifiers", env=dict(os.environ, PYTHONPATH=str(comp / "kickmix")),
                       capture_output=True, text=True)
    try: r = json.loads(v.stdout[v.stdout.index("{"):]); r.pop("shot_operation_counts", None)
    except ValueError: r = {"status": "UNPARSED", "tail": v.stdout[-600:], "err": v.stderr[-600:]}
    return r
res = {"origin": origin, "chem": {}, "inv": {}, "dqi": {}, "salts": {}}
def save(): (OUT / "v25_results.json").write_text(json.dumps(res, indent=1, default=str))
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
for k, b in dqi.items():
    p = TMP / f"dqi_{k}.kmb"; p.write_bytes(b); t = time.time()
    r = run(["dqi/verify_submission_dqi.py", str(p), "--max-workers", "4"])
    res["dqi"][k] = {"status": r.get("status"), "score": r.get("score"), "Q": r.get("num_qubits"), "value_errors": r.get("value_errors"),
                     "phase_errors": r.get("phase_errors"), "err": r.get("error") or r.get("tail"), "s": round(time.time() - t)}
    print("dqi", k, res["dqi"][k], flush=True); save()
def best(d):
    ok = {k: v for k, v in d.items() if v["status"] == "PASS" and v["score"]}
    return min(ok, key=lambda k: ok[k]["score"]) if ok else None
bi, bd, bc = best(res["inv"]), best(res["dqi"]), best(res["chem"])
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
