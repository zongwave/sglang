#!/usr/bin/env python3
"""Golden 对拍·对比端：两份 snap_*.json 的逐 token 一致性 + top-k 重合 + logprob 差。

判定（D1 数值 gate）:
  token_agreement >= 100% 且 max_logprob_delta 小(top1 logprob 差) => PASS
  token_agreement < 100%  => FAIL（pp2 数值不一致, 回滚到 TP2 再谈性能）
用法: python cmp_serials.py snap_tp2_baseline.json snap_pp2_candidate.json
"""
import argparse, json, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    a = ap.parse_args()
    s1 = json.load(open(a.a)); s2 = json.load(open(a.b))
    print(f"A: {s1['tag']} ({s1['ts']})  B: {s2['tag']} ({s2['ts']})")
    ok = True
    for name in s1["prompts"]:
        p1, p2 = s1["prompts"].get(name, {}), s2["prompts"].get(name, {})
        t1, t2 = p1.get("tokens", []), p2.get("tokens", [])
        n = min(len(t1), len(t2))
        agree = 0
        jac_sum, lpd_max = 0.0, 0.0
        for i in range(n):
            if t1[i] == t2[i]:
                agree += 1
            # top-k Jaccard + max |logprob| diff (comparable positions)
            tl1 = p1.get("top_logprobs", [])
            tl2 = p2.get("top_logprobs", [])
            if i < len(tl1) and i < len(tl2) and tl1[i] and tl2[i]:
                k1, k2 = set(tl1[i].keys()), set(tl2[i].keys())
                union = k1 | k2
                if union:
                    jac_sum += len(k1 & k2) / len(union)
                for k in k1 & k2:
                    lpd_max = max(lpd_max, abs(tl1[i][k] - tl2[i][k]))
        agree_rate = agree / n if n else 0.0
        jac = jac_sum / n if n else 0.0
        o1 = p1.get("out_text", ""); o2 = p2.get("out_text", "")
        text_match = o1 == o2
        status = "OK" if (agree_rate >= 1.0 and text_match) else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"  {name:6s}: tokA={len(t1)} tokB={len(t2)} 对齐={n} "
              f"token一致率={agree_rate:.4f} topkJaccard={jac:.4f} maxLpdiff={lpd_max:.4f} "
              f"text_match={text_match} [{status}]")
    print("==> VERDICT:", "PASS" if ok else "FAIL (回滚 TP2, 检查 pre-mix 交接)", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
