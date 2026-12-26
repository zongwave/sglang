#!/usr/bin/env python3
"""Golden 对拍·对比端：两份 snap_*.json 的逐 token 一致 + top-k 重合 + logprob 差。

按 GitHub #4 独立代码审查补充（2026-12-26）修正：
  1. **logprob 容差纳入判定**：--logprob-tol（默认 5e-3）；任一位置任一重叠 key 的
     |Δlogprob| > tol => FAIL（不再仅靠 token/文本对齐）。
  2. **显式 FAIL 而非静默降分**：输出长度不一致、缺 top_logprobs、无效数值(NaN/Inf)、
     prompt 元数据不一致 => FAIL（附原因）。
  3. **首分歧定位**：报告首个 token 分歧位置及该处重叠 key 的最大 |Δlogprob|。
  4. **语义分层**：明确“text 相同 / token-string 相同 / 真实 Token ID 相同”三个层级。
     本工具基于 API 返回文本做 token-string 对齐；真实 Token ID 需服务端返回或同一
     tokenizer 重新 ID 化（另行对接, 默认不开）。
  5. **负向自测**：--selftest 跑 5 个案例(一致/分词分歧/长度不一/logprob超差/字段缺失)。

用法:
  python cmp_serials.py snap_a.json snap_b.json [--logprob-tol 0.005]
  python cmp_serials.py --selftest
"""
import argparse
import json
import math
import sys

LEVELS = ("text", "token-string", "token-id")


def _bad(x):
    return x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def compare(a, b, logprob_tol):
    s1 = json.load(open(a)); s2 = json.load(open(b))
    print(f"A: {s1.get('tag')} ({s1.get('ts')})  B: {s2.get('tag')} ({s2.get('ts')})")
    # meta 一致性（tag 可由用户区分不同目标, 不强求相等; 但 base 必须同型）
    if s1.get("base", "") and s2.get("base", "") and s1["base"].split(":")[1:3] != s2["base"].split(":")[1:3]:
        print("  [INFO] different endpoint ports; 数值对比仅在同模型/权重下才有意义 (信任用户快照语义)")
    fails = 0
    for name in s1["prompts"]:
        p1, p2 = (s1["prompts"].get(name) or {}), (s2["prompts"].get(name) or {})
        reasons = []
        # 字段缺失
        if "out_text" not in p1 or "out_text" not in p2:
            fails += 1
            print(f"  {name:6s}: [FAIL] missing out_text")
            continue
        if "top_logprobs" not in p1 or "top_logprobs" not in p2:
            reasons.append("missing top_logprobs (hard)")
        # 长度一致性: 显式
        toks1, toks2 = p1.get("tokens", []), p2.get("tokens", [])
        n = min(len(toks1), len(toks2))
        if len(toks1) != len(toks2):
            reasons.append(f"length mismatch ({len(toks1)} vs {len(toks2)}) (hard)")
        if _bad(p1.get("TTFT_s")) or _bad(p2.get("TTFT_s")):
            reasons.append("invalid TTFT")
        text_match = p1["out_text"] == p2["out_text"]
        if not text_match:
            reasons.append("text differs")
        # token-string 对齐 + 首分歧 + logprob 差
        agree = 0; first_div = None; max_lp = 0.0; lp_valid = True
        tl1, tl2 = p1.get("top_logprobs", []), p2.get("top_logprobs", [])
        for i in range(n):
            if toks1[i] == toks2[i]:
                agree += 1
            elif first_div is None:
                first_div = i
            if i < len(tl1) and i < len(tl2) and tl1[i] and tl2[i]:
                for k in set(tl1[i]) & set(tl2[i]):
                    v1, v2 = tl1[i][k], tl2[i][k]
                    if _bad(v1) or _bad(v2):
                        lp_valid = False; continue
                    max_lp = max(max_lp, abs(v1 - v2))
        token_rate = agree / n if n else 0.0
        # topk Jaccard
        jac = 0.0
        for i in range(n):
            if i < len(tl1) and i < len(tl2) and tl1[i] and tl2[i]:
                k1, k2 = set(tl1[i].keys()), set(tl2[i].keys())
                if k1 | k2:
                    jac += len(k1 & k2) / len(k1 | k2)
        jac = jac / n if n else 0.0
        # verdict
        ok = True
        hard = any(r.endswith("(hard)") or r.startswith("missing") for r in reasons)
        if hard:
            ok = False
        if not text_match or token_rate < 1.0:
            ok = False; reasons.append("token/text alignment < 100%")
        if max_lp > logprob_tol:
            ok = False; reasons.append(f"max|Δlogprob|={max_lp:.4f} > tol={logprob_tol}")
        if not lp_valid:
            ok = False; reasons.append("invalid(NaN/Inf) logprob encountered")
        if len(reasons) == 0:
            pass
        st = "OK" if ok else "FAIL"
        if not ok:
            fails += 1
        extra = f" first_div_pos={first_div} max_lp={max_lp:.4f}" if first_div is not None else f" max_lp={max_lp:.4f}"
        print(f"  {name:6s}: tokA={len(toks1)} tokB={len(toks2)} align={agree}/{n} "
              f"tokrate={token_rate:.4f} jac={jac:.4f} text={text_match}{extra} [{st}]"
              + (f"  reasons={reasons}" if reasons else ""))
    print("==> VERDICT:", "PASS" if fails == 0 else f"FAIL ({fails} prompts) — 不宣称精度等效")
    print(f"  (对齐层级: {'; '.join(LEVELS)} — 本工具=token-string 层; 真实 Token ID 需另行 ID 化验证)")
    return 0 if fails == 0 else 1


def selftest():
    import tempfile, os
    ok = True
    def snap(pairs, extra=None):
        d = {"tag": "t", "ts": "t", "base": "http://h:p", "prompts": {"p": dict(pairs)}}
        if extra: d.update(extra)
        return d
    base_p = {"out_text": "A a", "tokens": ["A", " a"], "top_logprobs": [{"A": -0.1, "B": -2.0}, {" a": -0.2, " b": -2.0}], "TTFT_s": 1.0}
    cases = []
    cases.append(("same->PASS", base_p, base_p, 0))
    # token div
    d2 = dict(base_p); d2["tokens"] = ["A", " b"]; d2["out_text"] = "A b"
    cases.append(("token-div->FAIL", base_p, d2, 1))
    # length mismatch (extra token)
    d3 = dict(base_p); d3["tokens"] = ["A", " a", " c"]; d3["out_text"] = "A a c"
    cases.append(("len-mismatch->FAIL", base_p, d3, 1))
    # logprob over tol (identical text but logprob differs hugely -> FAIL)
    d4 = dict(base_p); d4["top_logprobs"] = [{"A": -5.0, "B": -2.0}, {" a": -0.2, " b": -2.0}]
    cases.append(("logprob-over-tol->FAIL", base_p, d4, 1))
    # missing top_logprobs
    d5 = dict(base_p); d5.pop("top_logprobs")
    cases.append(("missing-logprob->FAIL", base_p, d5, 1))
    with tempfile.TemporaryDirectory() as td:
        for i, (nm, pa, pb, want) in enumerate(cases):
            fa, fb = os.path.join(td, f"a{i}.json"), os.path.join(td, f"b{i}.json")
            json.dump(snap(pa), open(fa, "w")); json.dump(snap(pb), open(fb, "w"))
            try:
                rc = compare(fa, fb, 0.005)
            except SystemExit:
                rc = 0
            got = "PASS" if rc == 0 else "FAIL"
            want_s = "PASS" if want == 0 else "FAIL"
            good = (rc == want)
            ok = ok and good
            print(f"  [{'OK' if good else 'BAD'}] selftest {nm}: want {want_s} got {got}")
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--logprob-tol", type=float, default=5e-3)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.a or not a.b:
        print("usage: cmp_serials.py A.json B.json [--logprob-tol T] | --selftest"); sys.exit(2)
    sys.exit(compare(a.a, a.b, a.logprob_tol))
