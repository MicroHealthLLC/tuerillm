#!/usr/bin/env python3
"""Live OpenAI-endpoint benchmark matching the vLLM baseline table.

Stdlib only (runs on a bare control-plane node). Measures, per endpoint:
  * single-stream decode tok/s (streamed, ignore_eos, excludes TTFT)
  * prefill tok/s at ~8k and ~32k prompt tokens (max_tokens=1, prompt_tokens / TTFT)
  * multi-user aggregate decode tok/s at 5 and 32 concurrent streams

usage: live_bench.py BASE_URL MODEL [--decode N] [--skip-prefill] [--users 5,32]
"""
import argparse
import json
import random
import secrets
import threading
import time
import urllib.parse
import urllib.request


def post(url, body, stream=False, timeout=1800):
    scheme = urllib.parse.urlparse(url).scheme
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {scheme!r}")
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    # noopengrep: mh.gitlab.python_urlopen_rule-urllib-urlopen, mh.opengrep.python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected — URL scheme restricted to http/https above; CLI benchmark tool
    return urllib.request.urlopen(req, timeout=timeout)


def stream_completion(base, model, prompt, max_tokens):
    """Return (ttft_s, total_s, n_tokens, prompt_tokens)."""
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "ignore_eos": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    usage = None
    with post(base + "/v1/completions", body, stream=True) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch and ch[0].get("text"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
    total = time.perf_counter() - t0
    n = (usage or {}).get("completion_tokens") or chunks
    pt = (usage or {}).get("prompt_tokens")
    return ttft or total, total, n, pt


def filler(n_words, seed):
    rnd = random.Random(seed)
    words = ["alpha", "river", "stone", "cloud", "signal", "matrix", "garden", "vector",
             "harbor", "copper", "lantern", "meadow", "orbit", "prism", "quartz", "summit"]
    return " ".join(rnd.choice(words) for _ in range(n_words))


def decode_rate(res):
    ttft, total, n, _ = res
    if n <= 1 or total <= ttft:
        return 0.0
    return (n - 1) / (total - ttft)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("model")
    ap.add_argument("--decode", type=int, default=256)
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--prefill", default="8192,32768")
    ap.add_argument("--users", default="5,32")
    ap.add_argument("--single-runs", type=int, default=2)
    ap.add_argument("--prefill-seed", type=int, default=None,
                    help="prefill prompt seed (default: random per run, so prefix caching never hits)")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    out = {"model": a.model}

    # warmup
    stream_completion(base, a.model, "Hello", 8)

    prompt = "Write a long, detailed essay about the history of computing, starting from the abacus."
    rates = []
    for _ in range(a.single_runs):
        rates.append(decode_rate(stream_completion(base, a.model, prompt, a.decode)))
    out["single_decode_tok_s"] = round(max(rates), 1)
    print(f"single-stream decode: {out['single_decode_tok_s']} tok/s  (runs {[round(r,1) for r in rates]})", flush=True)

    if not a.skip_prefill:
        for target in [int(x) for x in a.prefill.split(",") if x]:
            # ~1.3 tokens/word for these words; calibrate with returned prompt_tokens
            p = filler(int(target / 1.3), (a.prefill_seed if a.prefill_seed is not None
                                           else secrets.randbelow(1 << 30)) + target)
            ttft, total, n, pt = stream_completion(base, a.model, p, 1)
            pt = pt or target
            rate = pt / ttft
            out[f"prefill_{target}"] = round(rate)
            print(f"prefill ~{target} ({pt} tok): ttft {ttft:.2f}s -> {rate:.0f} tok/s", flush=True)

    for u in [int(x) for x in a.users.split(",") if x]:
        results = [None] * u
        def run(i):
            results[i] = stream_completion(base, a.model, f"Story {i}: " + prompt, a.decode)
        t0 = time.perf_counter()
        ths = [threading.Thread(target=run, args=(i,)) for i in range(u)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        wall = time.perf_counter() - t0
        toks = sum(r[2] for r in results)
        per = [decode_rate(r) for r in results]
        out[f"agg_{u}"] = round(toks / wall, 1)
        print(f"{u} users: aggregate {toks/wall:.1f} tok/s (wall {wall:.1f}s), per-user decode mean {sum(per)/len(per):.1f}", flush=True)

    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
