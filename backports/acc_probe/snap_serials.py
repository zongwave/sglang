#!/usr/bin/env python3
"""Golden 对拍·快照端：同一组固定 prompt 在现役 server（某配置 tag）采集生成+logprob。

用途: D1 pp_size=2 的数值 gate —— 在窗口 E0(TP2 baseline) 与 E3(pp2 candidate) 各跑一次本脚本，
再跑 cmp_serials.py 对比。同一 hardware/model/weight 下 temperature=0 输出应逐 token 一致。
用法:
  python snap_serials.py --base http://10.9.11.34:8086 --key sk-... --tag tp2_baseline --out /tmp/golden
产: <out>/snap_<tag>.json
"""
import argparse, json, time, urllib.request, os

PROMPTS = {
    "short": "Hello world! Write the letter A.",
    "medium": "Explain in two sentences what a reciprocal leftist heap is.",
    "code": "Write a Python function that returns the nth fibonacci number using memoization.",
    "math": "What is 12345 times 6789? Show the calculation.\n",
}
MAX_TOKENS = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://10.9.11.34:8086")
    ap.add_argument("--key", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    snap = {"tag": a.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S UTC"), "base": a.base,
            "prompts": {}}
    for name, prompt in PROMPTS.items():
        body = json.dumps({
            "model": "deepseek-v41-flash", "prompt": prompt,
            "max_tokens": MAX_TOKENS, "temperature": 0.0,
            "n": 1, "logprobs": 5, "echo": True,
        }).encode()
        req = urllib.request.Request(a.base + "/v1/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + a.key})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.load(r)
            cho = d["choices"][0]
            out_text = cho.get("text", "")
            lp = cho.get("logprobs") or {}
            tokseq = lp.get("tokens", [])
            toplog = lp.get("top_logprobs", [])
        except Exception as e:
            out_text, tokseq, toplog = f"<ERR {e}>", [], []
        snap["prompts"][name] = {
            "out_text": out_text,
            "tokens": tokseq,
            "top_logprobs": toplog,
            "TTFT_s": round(time.time() - t0, 2),
        }
        print(f"[{a.tag}] {name}: out_tok={len(tokseq)} ttft={snap['prompts'][name]['TTFT_s']}s "
              f"head={out_text[:40]!r}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"snap_{a.tag}.json")
    json.dump(snap, open(fp, "w"), ensure_ascii=False, indent=1)
    print("saved", fp)


if __name__ == "__main__":
    main()
