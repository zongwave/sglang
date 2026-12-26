#!/usr/bin/env python3
"""Probe next-token logprob from an OpenAI-compatible serving endpoint.
Usage: probe_logprob.py --base http://10.9.11.34:8086 --key sk-... --prompt "..." [--n 5]
Prints top-k tokens + logprob per decoded position (for accuracy A/B).
"""
import argparse, json, urllib.request

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://10.9.11.34:8086")
    ap.add_argument("--key", default="")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max_tokens", type=int, default=16)
    ap.add_argument("--topk", type=int, default=5)
    a = ap.parse_args()
    body = json.dumps({
        "model": "deepseek-v41-flash", "prompt": a.prompt,
        "max_tokens": a.max_tokens, "temperature": 0.0,
        "logprobs": a.topk, "echo": True,
    }).encode()
    req = urllib.request.Request(a.base + "/v1/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + a.key})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    texts = d["choices"][0].get("logprobs") or {}
    tokens = texts.get("tokens", [])
    toks = texts.get("top_logprobs", [])
    print(f"n_prompt_tok≈{len(tokens)} output_tok≈{len([t for t in tokens if t and '▁' not in t and '\\n' not in t])}")
    # print last 3 positions top-k
    for i in range(max(0, len(toks) - 3), len(toks)):
        if toks[i]:
            tk = sorted(toks[i].items(), key=lambda kv: -kv[1])[:a.topk]
            print(f"pos{i} {json.dumps(tk, ensure_ascii=False)}")

if __name__ == "__main__":
    main()
