"""Self-contained multi-wave triwalk2 driver (runs identically on Kaggle CPUs and locally).

Waves per shard:
  1. Priority pass (60s/run): freshly changed puzzles + register-bound (>=150 step) puzzles
     where triwalk2's register-pressure list scheduler unlocks previously rejected states.
  2. Lineage pass (40s/run): verified low-overlap excess 0..5 lineages; improved lineages walk forward.
  3. Continuous annealing cycles (75s..120s/run) until --hours expires: mixes best programs,
     newly discovered equal-length variants (V), and improved lineages across diverse triwalk2 configs.

Every candidate is replayed under exact Elf Calculator rules before acceptance; strictly shorter
programs are flushed immediately to <out-dir>/improvements.jsonl and <out-dir>/best_out.csv.
"""
import argparse, collections, csv, glob, json, os, random, subprocess, sys, threading, time

csv.field_size_limit(1 << 30)

CONFIGS_ANNEAL = [
    "--pu0 0.024 --pu1 0.0002 --cycles 2 --rb 0.55 --deep 0.35",
    "--pu0 0.016 --pu1 0.0002 --cycles 1 --rb 0.70 --deep 0.40",
    "--pu0 0.030 --pu1 0.0003 --cycles 3 --rb 0.45 --deep 0.30 --big 0.20",
    "--cap 2 --T 0.21 --rb 0.85 --deep 0.40",
    "--cap 3 --T 0.23 --rb 0.80 --deep 0.35 --big 0.25",
    "--pu0 0.018 --pu1 0.00025 --cycles 2 --rb 0.60 --deep 0.35 --big 0.15",
]


def load_puzzles_csv(path):
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            out.append({
                "id": r["id"],
                "start": json.loads(r["starting_values"]),
                "targets": json.loads(r["targets"]),
                "limit": int(r["value_limit"]),
                "registers": int(r["registers"]),
            })
    return out


def load_sub_csv(path):
    with open(path) as f:
        return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}


def write_sub_csv(sub, path):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(sub):
            w.writerow([pid, json.dumps(sub[pid], separators=(",", ":"))])
    os.replace(tmp, path)


def verify_prog(p, prog):
    R, L = p["registers"], p["limit"]
    if not isinstance(prog, list) or len(prog) > 4096:
        return False
    regs = [None] * R
    for idx, v in enumerate(p["start"]):
        regs[idx] = v
    need = set(p["targets"]) - set(p["start"])
    for step in prog:
        if len(step) != 4:
            return False
        op, i, j, d = step
        if not (0 <= i < R and 0 <= j < R and 0 <= d < R):
            return False
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return False
        if op == "+":
            v = a + b
        elif op == "-":
            if a <= b:
                return False
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            if b == 0 or a % b != 0:
                return False
            v = a // b
        else:
            return False
        if v < 1 or v > L:
            return False
        regs[d] = v
        need.discard(v)
    return not need


def encode_puzzle(p, prog):
    head = ["P", p["id"], str(len(p["start"])), *map(str, p["start"]),
            str(len(p["targets"])), *map(str, p["targets"]),
            str(p["limit"]), str(p["registers"]), str(len(prog))]
    lines = [" ".join(head)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    return "\n".join(lines) + "\n"


def parse_triwalk_stdout(text):
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        tok = lines[k].split()
        if tok and tok[0] in ("R", "V") and len(tok) >= 4:
            kind, pid, n = tok[0], tok[1], int(tok[3])
            prog = []
            if k + 1 + n <= len(lines):
                for t in range(n):
                    op, i, j, d = lines[k + 1 + t].split()
                    prog.append([op, int(i), int(j), int(d)])
                return kind, pid, prog
        k += 1
    return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--puzzles-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bin", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--hours", type=float, default=10.3)
    ap.add_argument("--seed-base", type=int, default=1000)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs = args.jobs or os.cpu_count() or 4
    exe = args.bin
    if not exe:
        exe = os.path.join(args.out_dir, "triwalk2")
        cpp = os.path.join(args.data_dir, "triwalk2.cpp")
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++20", "-o", exe, cpp], check=True)

    puzzles = load_puzzles_csv(args.puzzles_csv)
    puz = {p["id"]: p for p in puzzles}
    best = load_sub_csv(os.path.join(args.data_dir, "best.csv"))
    changed = set()
    chg_path = os.path.join(args.data_dir, "changed_ids.txt")
    if os.path.exists(chg_path):
        changed = {l.strip() for l in open(chg_path) if l.strip()}

    # Interleave puzzles by descending program length so every shard gets an equal share of big & small puzzles
    ranked_ids = [p["id"] for p in sorted(puzzles, key=lambda p: (-len(best[p["id"]]), p["id"])) if len(best[p["id"]]) >= 20]
    mine = ranked_ids[args.shard::args.nshards]
    mine_set = set(mine)

    lineages = []
    lin_path = os.path.join(args.data_dir, "lineages.jsonl")
    if os.path.exists(lin_path):
        for ln in open(lin_path):
            r = json.loads(ln)
            if r["id"] in mine_set:
                lineages.append(r)

    variants = collections.defaultdict(list)
    for r in lineages:
        if r["excess"] == 0:
            variants[r["id"]].append(r["p"])

    t0 = time.time()
    deadline = t0 + args.hours * 3600.0
    rng = random.Random(args.seed_base + args.shard * 9973)
    lock = threading.Lock()
    stats = collections.Counter()
    imp_path = os.path.join(args.out_dir, "improvements.jsonl")
    best_out = os.path.join(args.out_dir, "best_out.csv")
    write_sub_csv(best, best_out)

    print(f"[start] shard={args.shard}/{args.nshards} jobs={jobs} puzzles={len(mine)} "
          f"heavy(>=150)={sum(len(best[k])>=150 for k in mine)} lineages={len(lineages)} "
          f"start_total={sum(len(v) for v in best.values())}", flush=True)

    def run_one(pid, prog, secs, cfg, lin_idx=-1):
        rem = deadline - time.time()
        if rem <= 5:
            return
        use_secs = min(secs, max(5.0, rem - 3.0))
        seed = rng.randrange(1, 10**12)
        cmd = [exe, "--time", f"{use_secs:.1f}", "--seed", str(seed)] + cfg.split()
        try:
            r = subprocess.run(cmd, input=encode_puzzle(puz[pid], prog),
                               capture_output=True, text=True, timeout=use_secs * 3 + 90)
        except subprocess.TimeoutExpired:
            with lock:
                stats["timeout"] += 1
            return
        if r.returncode != 0:
            with lock:
                stats["err"] += 1
            return
        kind, rpid, cand = parse_triwalk_stdout(r.stdout)
        with lock:
            stats["runs"] += 1
            n_runs = stats["runs"]
        if cand is None or rpid != pid or not verify_prog(puz[pid], cand):
            return
        with lock:
            cur_len = len(best[pid])
            if lin_idx >= 0 and len(cand) <= len(lineages[lin_idx]["p"]):
                if len(cand) < len(lineages[lin_idx]["p"]):
                    stats["lin_gain"] += len(lineages[lin_idx]["p"]) - len(cand)
                lineages[lin_idx]["p"] = cand
                lineages[lin_idx]["len"] = len(cand)
            if len(cand) < cur_len:
                gain = cur_len - len(cand)
                best[pid] = cand
                stats["gain"] += gain
                stats["improved"] += 1
                with open(imp_path, "a") as f:
                    f.write(json.dumps({"id": pid, "old": cur_len, "new": len(cand), "cfg": cfg, "prog": cand}, separators=(",", ":")) + "\n")
                    f.flush()
                write_sub_csv(best, best_out)
                print(f"  [IMPROVED] {pid}: {cur_len} -> {len(cand)} (-{gain}) | total_gain={stats['gain']} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
            elif len(cand) == cur_len and cand != best[pid]:
                vlist = variants[pid]
                if len(vlist) < 8 and cand not in vlist:
                    vlist.append(cand)
            if n_runs % 25 == 0:
                print(f"[progress] runs={n_runs} improved={stats['improved']} gain={stats['gain']} lin_gain={stats['lin_gain']} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    from concurrent.futures import ThreadPoolExecutor

    # Wave 1: Freshly changed puzzles first (180s x 3 seeds), then register-bound (>=150) puzzles (160s)
    wave1 = []
    for pid in mine:
        if pid in changed:
            for rep in range(3):
                cfg = CONFIGS_ANNEAL[(len(wave1) + rep) % len(CONFIGS_ANNEAL)]
                wave1.append((pid, best[pid], 180.0, cfg, -1))
    heavy_tasks = []
    for pid in mine:
        if len(best[pid]) >= 150 and pid not in changed:
            cfg = CONFIGS_ANNEAL[len(heavy_tasks) % len(CONFIGS_ANNEAL)]
            heavy_tasks.append((pid, best[pid], 160.0, cfg, -1))
    rng.shuffle(heavy_tasks)
    wave1.extend(heavy_tasks)
    print(f"[wave 1] priority changed+heavy tasks: {len(wave1)}", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda t: run_one(*t), wave1))

    # Wave 2: Diverse lineages (90s each on excess <= 3)
    if time.time() < deadline - 30 and lineages:
        wave2 = []
        for idx, r in enumerate(lineages):
            pid = r["id"]
            if len(r["p"]) <= len(best[pid]) + 3:
                cfg = CONFIGS_ANNEAL[idx % len(CONFIGS_ANNEAL)]
                wave2.append((pid, r["p"], 90.0, cfg, idx))
        rng.shuffle(wave2)
        print(f"[wave 2] lineage tasks: {len(wave2)}", flush=True)
        with ThreadPoolExecutor(jobs) as ex:
            list(ex.map(lambda t: run_one(*t), wave2))

    # Wave 3: Deep 240s/180s annealing rounds until deadline
    rnd = 0
    while time.time() < deadline - 30:
        rnd += 1
        tasks = []
        secs = 240.0 if rnd % 2 == 1 else 180.0
        # Alternate full shard sweep + lineage re-pass
        for pid in mine:
            vlist = variants[pid]
            prog = rng.choice(vlist) if (vlist and rng.random() < 0.45) else best[pid]
            cfg = rng.choice(CONFIGS_ANNEAL)
            tasks.append((pid, prog, secs, cfg, -1))
        for idx, r in enumerate(lineages):
            pid = r["id"]
            if len(r["p"]) <= len(best[pid]) + 3 and rng.random() < 0.5:
                tasks.append((pid, r["p"], 50.0, rng.choice(CONFIGS_ANNEAL), idx))
        rng.shuffle(tasks)
        print(f"[wave 3 round {rnd}] tasks={len(tasks)} secs={secs} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
        with ThreadPoolExecutor(jobs) as ex:
            list(ex.map(lambda t: run_one(*t), tasks))

    print(f"[done] runs={stats['runs']} improved={stats['improved']} gain={stats['gain']} "
          f"lin_gain={stats['lin_gain']} final_total={sum(len(v) for v in best.values())} "
          f"elapsed={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
