"""A/B benchmark for the 4x Tesla P40 rig. Starts one server per arm, runs a fixed greedy suite, stops it.

  python bench.py --config BASE.json --out DIR --arm name=baseline --arm "name=pipe;args=--pipeline-windows 2;env=A=1,B=2"

Arm fields: name, exe (engine folder), args (flag value pairs, set or replaced; "-flag" removes it), env.
The base config is only read. Speeds are the engine's own timings from its log line.
"""
import argparse, hashlib, json, os, re, shlex, statistics, subprocess, sys, threading, time, urllib.request

LINE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
                  r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?")
DECODE = {
    "code": "Write a complete Python module implementing an LRU cache with TTL expiry, type hints, docstrings and unit tests.",
    "prose": "Write a detailed short story about a lighthouse keeper who finds a letter from the future.",
    "reason": "Explain step by step how a B-tree handles insertions and deletions, with a worked example of order 4.",
    "italian": "Spiega in modo dettagliato come funziona un motore a combustione interna e le sue quattro fasi.",
}


def set_arg(args, flag, value):
    out, i, done = [], 0, False
    while i < len(args):
        if args[i] == flag:
            has_val = i + 1 < len(args) and not args[i + 1].startswith("--")
            if value is not False:
                out += [flag] + ([value] if value is not None else [])
            done, i = True, i + (2 if has_val else 1)
        else:
            out.append(args[i]); i += 1
    if not done and value is not False:
        out += [flag] + ([value] if value is not None else [])
    return out


def parse_arm(text):
    arm = dict(name="arm", exe=None, args=[], env={})
    for part in text.split(";"):
        k, _, v = part.strip().partition("=")
        if k == "env":
            arm["env"] = dict(p.split("=", 1) for p in v.split(",") if p)
        elif k == "args":
            toks, i = shlex.split(v), 0
            while i < len(toks):
                if toks[i].startswith("-") and not toks[i].startswith("--"):
                    arm["args"].append(("-" + toks[i], False)); i += 1
                elif i + 1 < len(toks) and not toks[i + 1].startswith("-"):
                    arm["args"].append((toks[i], toks[i + 1])); i += 2
                else:
                    arm["args"].append((toks[i], None)); i += 1
        else:
            arm[k] = v
    return arm


def temps():
    q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    return [[int(x) for x in row.split(",")] for row in q.strip().splitlines()]


def run(arm, a):
    cfg = json.load(open(a.config, encoding="utf-8"))
    for flag, value in arm["args"]:
        cfg["args"] = set_arg(cfg["args"], flag, value)
    if arm["exe"]:
        cfg["exe"] = os.path.join(arm["exe"], "strata.exe"); cfg["lib_dirs"] = [arm["exe"]]
    cfg.setdefault("env", {}).update(arm["env"])
    if arm.get("split"):
        cfg["layer_split"] = arm["split"]
    if arm.get("gpu"):
        cfg["gpu"] = [int(x) for x in arm["gpu"].split("+")]
    log = os.path.join(a.out, arm["name"] + ".log")
    if os.path.exists(log):
        os.remove(log)
    cfg["log"], cfg["port"] = log, a.port
    path = os.path.join(a.out, arm["name"] + ".json")
    json.dump(cfg, open(path, "w", encoding="utf-8"), indent=1)
    term = arm.get("terminal") or a.terminal
    srv = open(os.path.join(a.out, arm["name"] + ".server.txt"), "w")
    t0 = time.time()
    p = subprocess.Popen([a.python, "-B", os.path.join(term, "serve", "server.py"), "--engine", "strata", "--config", path,
                          "--host", "127.0.0.1", "--port", str(a.port)], stdout=srv, stderr=subprocess.STDOUT, cwd=term,
                         env=dict(os.environ, STRATA_ENGINE_STALL_S="0"))
    url = "http://127.0.0.1:%d/v1/chat/completions" % a.port

    def lines():
        try:
            return [m.groups() for m in LINE.finditer(open(log, encoding="utf-8", errors="replace").read())]
        except FileNotFoundError:
            return []

    def ask(prompt, n):
        before = len(lines())
        body = json.dumps({"model": "bench", "messages": [{"role": "user", "content": prompt}], "temperature": a.temperature, "seed": 11, "max_tokens": n,
                           "chat_template_kwargs": {"enable_thinking": a.thinking}}).encode()
        r = urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=300)
        m = json.load(r)["choices"][0]["message"]; text = (m.get("reasoning_content") or "") + (m.get("content") or "")
        for _ in range(100):
            got = lines()
            if len(got) > before:
                return got[-1], text
            time.sleep(0.05)
        raise RuntimeError("no timing line in " + log)

    res = {"name": arm["name"], "decode": {}, "accept": {}, "prefill": {}, "hash": {}}
    try:
        while True:                                     # the port opens when the engine is up
            if p.poll() is not None:
                raise RuntimeError("server exited %s, see %s" % (p.returncode, srv.name))
            if time.time() - t0 > a.start_timeout:
                raise RuntimeError("start timeout")
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % a.port, timeout=2); break
            except OSError:
                time.sleep(1)
        ask("Say hello.", 16); ask("Count from 1 to 40.", 120)       # warm-up, discarded
        res["load_s"] = round(time.time() - t0, 1)
        util, stop = [], threading.Event()

        def sample():
            while not stop.wait(0.5):
                util.append([row[3] for row in temps()])
        th = threading.Thread(target=sample, daemon=True); th.start()
        for name, prompt in DECODE.items():
            runs = [ask("[%s %d] %s" % (name, r, prompt), a.tokens) for r in range(a.runs)]
            res["decode"][name] = [float(g[7]) for g, _ in runs]
            res["accept"][name] = [round(int(g[8] or 0) / max(1, int(g[9] or 0)), 3) for g, _ in runs]
            res["hash"][name] = [hashlib.sha1(t.encode()).hexdigest()[:10] for _, t in runs]
            open(os.path.join(a.out, "%s.%s.txt" % (arm["name"], name)), "w", encoding="utf-8").write(runs[0][1])
        stop.set(); th.join()
        res["util"] = [round(statistics.mean(c)) for c in zip(*util)] if util else []
        for size in a.prompts:
            words = " ".join("item%d reading %d normal;" % (i, (i * 7919 + size) % 997) for i in range(size // 11))
            key = "K%d" % (size * 31 % 9973)
            g, text = ask("[p%d] The secret code is %s. %s\nWhat is the secret code? Reply with the code only." % (size, key, words), 16)
            res["prefill"][str(g[2])] = [float(g[4]), key in text]
        res["gpu"] = temps()
        every = [x for v in res["decode"].values() for x in v]
        res["decode_mean"] = round(statistics.mean(every), 1)
    except Exception as e:
        res["error"] = repr(e)
    finally:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)   # only the server this script started
        p.wait(); srv.close(); time.sleep(3)
    return res


def main():
    ap = argparse.ArgumentParser()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", required=True); ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--terminal", default=os.path.join(root, "app", "terminal"))
    ap.add_argument("--python", default=os.path.join(root, "app", "terminal", ".venv", "Scripts", "python.exe"))
    ap.add_argument("--runs", type=int, default=2); ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--prompts", type=lambda s: [int(x) for x in s.split(",") if x], default=[4000, 16000, 32000])
    ap.add_argument("--temperature", type=float, default=0.0)    # 0 = greedy, the exact-answer comparison
    ap.add_argument("--thinking", action="store_true")          # off: the server adds the card's presence penalty when sampling, which decodes serially
    ap.add_argument("--start-timeout", type=int, default=400)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for text in a.arm:
        r = run(parse_arm(text), a)
        with open(os.path.join(a.out, "results.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
