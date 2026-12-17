import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H))
jobs = [("scifact", s) for s in [1, 2, 3, 4]] + [("nfcorpus", s) for s in [0, 1, 2, 3, 4]]
left = [j for j in jobs if not os.path.exists(f"{H}/results/{j[0]}_s{j[1]}.json")]
print("remaining", left)
if left:
    ds, s = left[0]
    r = subprocess.run([sys.executable, f"{H}/run_seeds.py", ds, str(s)], cwd=ROOT, env={**os.environ, "BUDGET": "130"}, capture_output=True, text=True, timeout=172)
    open(f"{H}/m_{ds}_{s}.log", "a").write(r.stdout + r.stderr)
    print(ds, s, "exit", r.returncode, [l for l in r.stdout.split("\n") if "PAUSED" in l or "best" in l])
