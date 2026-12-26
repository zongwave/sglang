#!/usr/bin/env python3
"""D1: get_pp_indices 切分验证（直接调用生产实现, 纯 CPU 无分布式 init）.

按 GitHub #1 独立审查补充（2026-12-26）修正：
  - 不再内联复制 get_pp_indices 逻辑（避免测试副本与生产逻辑漂移）；
  - 通过 importlib 直接加载 sglang/srt/distributed/utils.py 的生产函数单文件
    （绕开 distributed/__init__ 的 NCCL/parallel_state 重导入, 保持可离线跑）；
  - 补充生产实现的校验路径负向测试（partition 数与和必须匹配）。

验证: 40 层 pp_size=2 默认 20/20; 自定义 16/24/20,20; 非整除 7/3; 负向错误路径。
"""
import importlib.util
import os
import sys
import tempfile


def load_real_get_pp_indices():
    """Load the production get_pp_indices from its module file (no pkg init)."""
    here = os.path.dirname(os.path.abspath(__file__))
    # backports/d1_pp_split -> repo/python/sglang/srt/distributed/utils.py
    repo = os.path.abspath(os.path.join(here, "..", "..", "..", ".."))
    candidates = [
        os.path.join(repo, "python", "sglang", "srt", "distributed", "utils.py"),
        os.path.join(here, "..", "..", "python", "sglang", "srt", "distributed", "utils.py"),
    ]
    path = next((p for p in candidates if os.path.exists(p)), None)
    assert path is not None, f"production utils.py not found under {candidates}"
    spec = importlib.util.spec_from_file_location("_sglang_prod_dist_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "get_pp_indices"), "production get_pp_indices missing"
    return mod.get_pp_indices


def main() -> int:
    gppi = load_real_get_pp_indices()
    RUN = {0: (0, 3), 1: (3, 5), 2: (5, 7)}            # 7 layers pp=3, uneven
    EXPECT = {0: (0, 2), 1: (2, 4), 2: (4, 7)}        # last partition gets extra
    cases = []
    # 1) 默认均分 40/2
    cases.append(("40/2 default", gppi(40, 0, 2), (0, 20)))
    cases.append(("40/2 rank1", gppi(40, 1, 2), (20, 40)))
    # 2) 自定义 16/24, 24/16, 20,20
    os.environ["SGLANG_PP_LAYER_PARTITION"] = "16,24"
    cases.append(("16/24 r0", gppi(40, 0, 2), (0, 16)))
    cases.append(("16/24 r1", gppi(40, 1, 2), (16, 40)))
    os.environ["SGLANG_PP_LAYER_PARTITION"] = "24,16"
    cases.append(("24/16 r0", gppi(40, 0, 2), (0, 24)))
    cases.append(("24/16 r1", gppi(40, 1, 2), (24, 40)))
    os.environ["SGLANG_PP_LAYER_PARTITION"] = "20,20"
    cases.append(("20/20", gppi(40, 0, 2), (0, 20)))
    # 3) 非整除 7/3 余数分配
    os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
    for r in (0, 1, 2):
        cases.append((f"7/3 r{r}", gppi(7, r, 3), EXPECT[r]))
    fails = 0
    for name, got, exp in cases:
        ok = got == exp
        print(f"  [{'OK' if ok else 'FAIL'}] {name}: got={got} exp={exp}")
        if not ok:
            fails += 1
    # 4) 负向: 生产实现校验路径
    os.environ["SGLANG_PP_LAYER_PARTITION"] = "16,16"
    try:
        gppi(40, 0, 2)
        print("  [FAIL] 16,16 (sum!=40) did not raise"); fails += 1
    except ValueError:
        print("  [OK] 16,16 sum-mismatch raises")
    os.environ["SGLANG_PP_LAYER_PARTITION"] = "20,20,20"
    try:
        gppi(40, 0, 3)
        print("  [FAIL] len!=pp_size did not raise"); fails += 1
    except ValueError:
        print("  [OK] partition-count mismatch raises")
    os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
    print("==>", "ALL PASS" if fails == 0 else f"{fails} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
