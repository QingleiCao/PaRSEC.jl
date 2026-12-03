"""Cost of page-locking host memory, from the Nsight traces: PaRSEC.jl before the fixes
registers each 32 MB tile on its own (1, 2 and 8 GPUs); DPLASMA registers the whole matrix
at taskpool creation. Writes <nsys dir>/registration.json. Standard library only (system python3).

    python3 reg_costs.py <nsys dir>"""
import sqlite3, sys, os, json
NS = sys.argv[1]
out = []
def calls(path, like):
    db = sqlite3.connect(path)
    return db.execute("""SELECT COUNT(*), SUM(r.end - r.start) / 1e9, AVG(r.end - r.start) / 1e6 FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                         JOIN StringIds s ON s.id = r.nameId WHERE s.value LIKE ?""", (like,)).fetchone()
for stem, gpus, n in (("pjl_gpu1_hostscalars", 1, 40960), ("pjl_gpu2", 2, 61440), ("pjl_gpu8", 8, 61440)):
    p = os.path.join(NS, stem + ".sqlite")
    if not os.path.exists(p): continue
    nreg, treg, mreg = calls(p, "cuMemHostRegister%")
    nun, tun, mun = calls(p, "cuMemHostUnregister%")
    nt = n // 2048; gb = nt * (nt + 1) // 2 * 2048 * 2048 * 8 / 1e9
    out.append(dict(system="PaRSEC.jl, one call per tile", gpus=gpus, n=n, calls=nreg, GB=gb, register_s=treg,
                    unregister_s=tun, ms_per_tile=mreg, unreg_ms_per_tile=mun, GB_per_s=gb / treg))
for stem, gpus, n in (("dpl_gpu1", 1, 40960), ("dpl_gpu8", 8, 61440)):
    p = os.path.join(NS, stem + ".sqlite")
    if not os.path.exists(p): continue
    nreg, treg, mreg = calls(p, "cudaHostRegister%")
    nun, tun, mun = calls(p, "cudaHostUnregister%")
    gb = n * n * 8 / 1e9
    out.append(dict(system="DPLASMA, whole matrix", gpus=gpus, n=n, calls=nreg, GB=gb, register_s=treg,
                    unregister_s=tun, ms_per_tile=float("nan"), unreg_ms_per_tile=float("nan"), GB_per_s=gb / treg))
json.dump(out, open(os.path.join(NS, "registration.json"), "w"), indent=1)
for o in out: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()})
