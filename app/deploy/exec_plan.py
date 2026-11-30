#!/usr/bin/env python3
"""VDN-H3 执行规划器（参考项目 FreeVideo / Adaptive Execution Planner 的移植）。

这个模块只做一件事：**在加载权重之前**答复「这台机器这条请求该怎么摆」。
它不加载 torch、不读权重、不连网 —— 所以能在 10 ms 内跑完，可以放在任何
请求路径上（UI 预检、worker 启动、CLI 自检）。

判据全部来自参考项目的公开文档（docs/execution-planning.md），逐条对应：

    常驻块数 = min(⌊(显存预算 − 激活工作集 − 固定开销) / 单块⌋, 44)
    主机侧  = 非驻留块 → pinned 内存，上限 22 GB；留不住的每步从磁盘重读
    预取槽  = 显存预算 ≥ 14 GiB 用 2 个，否则 1 个
    VAE     = 预算 ≥ 20 GiB 整块常驻；否则 ⌊(预算 − 3.25 GiB) / 268.6 MB⌋
    GEMM    = GeForce Ada/Blackwell 与全部 Ampere → int8；其余 FP8
    chunk   = feed-forward 2048、projection 1024、window batch 4（Ampere 3）
    注意力  = Sage2 → PyTorch flash → cuDNN → FA2 → FA4，取第一个探针通过的

⚠️ 数值单一来源：`src/shared/system.ts` 里的 `RESIDENT_BLOCKS_MAX`、
`VAE_BLOCKS`、`transferSlots()` 与这里必须一致。改一处就要改两处，
改完跑 `python deploy/exec_plan.py --selftest` 与
`node agent_scratch/_plan_parity.cjs`（两边同一批用例比对输出）。

用法：
    python deploy/exec_plan.py --vram 8 --ram 16
    python deploy/exec_plan.py --vram 24 --ram 64 --width 1344 --height 768 --seconds 10
    python deploy/exec_plan.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Optional

# ------------------------------------------------------------------ 常量

# 骨干单块体积（GB）。**实测来源**：`deploy/vdn-h3.files.json` 里
# `h3-base/transformer/` 的 14 个分片字节和 = 66.28 GB，/ 50 = 1.326 GB。
#
# 两处旧口径都别再回去：
#  · 参考项目文档的 432.5 MB（×50 = 21.6 GB）—— 与它自己的权重清单不自洽；
#  · 「66.71 GB bf16 减半 = 33.35 GB」—— 那是**假设有 int8 量化主干**。
#    OpenVDN 发布的 `h3-base` 就是 bf16 全精度，worker 也是 bf16 加载的，
#    没有减半这回事。按一半算会把常驻块数报多一倍 → 第一次前向就 OOM。
BLOCK_GB = 1.326
TOTAL_BLOCKS = 50
RESIDENT_MAX = 44
RESIDENT_MIN = 8

# 权重之外必须常驻的部分：VAE（250 MB）+ 残差流/中间缓冲（~350 MB）
FIXED_VRAM_GB = 0.6

PINNED_CAP_GB = 22.0

# 预取槽位
SLOT_TWO_THRESHOLD_GB = 14.0

# VAE 解码器
VAE_BLOCKS = 36
VAE_BLOCK_GB = 0.2686
VAE_WORKSPACE_GB = 3.25
VAE_FULL_RESIDENT_GB = 20.0

# 计算分块
CHUNK_FF = 2048
CHUNK_PROJ = 1024
WINDOW_BATCH = 4
WINDOW_BATCH_AMPERE = 3

ATTENTION_ORDER = ("sage2", "torch_flash", "cudnn", "fa2", "fa4")
INT8_ARCHES = ("ampere", "ada", "blackwell")

ARCH_ALIASES = {
    "sm_80": "ampere", "sm_86": "ampere", "sm_87": "ampere", "sm_89": "ada",
    "sm_90": "hopper", "sm_100": "blackwell", "sm_120": "blackwell",
    "ada": "ada", "ampere": "ampere", "blackwell": "blackwell",
    "hopper": "hopper", "turing": "turing", "pascal": "pascal",
}


def _round1(v: float) -> float:
    """四舍五入到 1 位。

    不能用内置 `round()`：Python 是银行家舍入（round(0.5)=0、round(1.5)=2），
    而 JS 的 Math.round 一律向上取半 —— 两边在 .5 处会错开一档，
    规划器和界面就会各说各话。这里显式 floor(x+0.5)。
    """
    return math.floor(v * 10 + 0.5) / 10


def arch_of(name: str) -> str:
    key = (name or "").strip().lower().replace("sm-", "sm_")
    return ARCH_ALIASES.get(key, key if key in ARCH_ALIASES.values() else "unknown")


# ------------------------------------------------------------------ 预算


def budgets(vram_free_gb: float, ram_free_gb: float, windows: bool = True) -> Dict[str, float]:
    """按**空闲**算预算，不是总量。

    显存留 2.5%（钳 0.5–1.0 GiB；Windows 0.25），内存留 5%（钳 1–4 GiB；Windows 2–4）。
    Windows 的分页文件**不算进内存预算** —— 算进去等于允许把权重丢进分页，
    表现是整机卡死而不是报错。
    """
    vreserve = min(1.0, max(0.25 if windows else 0.5, vram_free_gb * 0.025))
    hreserve = min(4.0, max(2.0 if windows else 1.0, ram_free_gb * 0.05))
    return {
        "vramFreeGB": _round1(vram_free_gb),
        "vramBudgetGB": max(0.0, _round1(vram_free_gb - vreserve)),
        "hostFreeGB": _round1(ram_free_gb),
        "hostBudgetGB": max(0.0, _round1(ram_free_gb - hreserve)),
        "vramReserveGB": _round1(vreserve),
        "hostReserveGB": _round1(hreserve),
    }


# ------------------------------------------------------------------ 激活工作集


def h3_frames(seconds: float) -> int:
    """H3 的帧数必须落在 17n+5（5 帧 → 1 个 latent 段 + 2 帧初值）。"""
    f = max(0, int(_round1(seconds * 24)))
    if (f - 5) % 17 != 0:
        f += (5 - f) % 17
    return f


def h3_tokens(width: int, height: int, frames: int) -> int:
    """参考项目 token_count() 原样：((f-5)/17*5 + 2) × W/32 × H/32"""
    f = frames
    if (f - 5) % 17 != 0:
        f += (5 - f) % 17
    return ((f - 5) // 17 * 5 + 2) * (width // 32) * (height // 32)


def activation_gb(width: int, height: int, frames: int) -> float:
    """一步采样的激活工作集。

    实测标定：1344×768 / 243 帧 ≈ 1.2 GB（我们自己在 12 GB 卡上量的）。
    其余按 token 数线性折算 —— 注意注意力本身是平方项，
    所以这里**低估**大画布，规划器宁可少报常驻块也不要报多。
    """
    tokens = h3_tokens(width, height, frames)
    return max(0.3, _round1(1.2 * tokens / 72576))


# ------------------------------------------------------------------ 规划


def plan(
    vram_free_gb: float,
    ram_free_gb: float,
    width: int = 1344,
    height: int = 768,
    seconds: float = 10.0,
    arch: str = "ada",
    windows: bool = True,
    block_gb: float = BLOCK_GB,
) -> Dict[str, Any]:
    b = budgets(vram_free_gb, ram_free_gb, windows)
    frames = h3_frames(seconds)
    act = activation_gb(width, height, frames)

    vram_for_weights = max(0.0, b["vramBudgetGB"] - act - FIXED_VRAM_GB)
    by_vram = int(vram_for_weights / max(1e-6, block_gb))
    resident = max(0, min(TOTAL_BLOCKS, RESIDENT_MAX, by_vram))

    main_gb = TOTAL_BLOCKS * block_gb
    spill_gb = max(0.0, main_gb - resident * block_gb)
    pinned_gb = min(spill_gb, max(0.0, min(PINNED_CAP_GB, b["hostBudgetGB"])))
    disk_stream = (spill_gb - pinned_gb) > 0.5

    need_gb = block_gb + act + FIXED_VRAM_GB
    fits = resident > 0 and b["vramBudgetGB"] >= need_gb
    shortfall_gb = 0.0 if fits else _round1(need_gb - b["vramBudgetGB"])

    slots = 2 if b["vramBudgetGB"] >= SLOT_TWO_THRESHOLD_GB else 1

    if b["vramBudgetGB"] >= VAE_FULL_RESIDENT_GB:
        vae_resident, vae_streaming = VAE_BLOCKS, False
    else:
        vae_resident = max(0, min(VAE_BLOCKS, int((b["vramBudgetGB"] - VAE_WORKSPACE_GB) / VAE_BLOCK_GB)))
        vae_streaming = vae_resident < VAE_BLOCKS

    a = arch_of(arch)
    gemm = "int8" if a in INT8_ARCHES else "fp8"

    notes: List[str] = []
    if not fits:
        notes.append(f"显存放不下最小工作集，还缺 {shortfall_gb} GB")
    if fits and resident < RESIDENT_MIN:
        notes.append(f"常驻只有 {resident} 块（<{RESIDENT_MIN}），每步要搬大半模型，会明显掉速")
    if disk_stream:
        notes.append("主机内存也留不住全部权重，剩下的每步从磁盘重读")
    if vae_resident == 0:
        notes.append("VAE 一块也放不下，解码只能走 CPU")
    if a in ("turing", "pascal", "unknown"):
        notes.append(f"{a} 没有 int8 GEMM 内核，VDN-H3 跑不了（要求 sm_80+）")

    return {
        "request": {"width": width, "height": height, "seconds": round(seconds, 3),
                    "frames": frames, "tokens": h3_tokens(width, height, frames)},
        "budget": b,
        "activationGB": act,
        "blockGB": block_gb,
        "blocks": {"total": TOTAL_BLOCKS, "resident": resident,
                   "spilled": TOTAL_BLOCKS - resident, "max": RESIDENT_MAX, "min": RESIDENT_MIN},
        "pinnedGB": _round1(pinned_gb),
        "diskStream": disk_stream,
        "transferSlots": slots,
        "vae": {"resident": vae_resident, "total": VAE_BLOCKS, "streaming": vae_streaming},
        "gemm": gemm,
        "arch": a,
        "chunks": {"feedForward": CHUNK_FF, "projection": CHUNK_PROJ,
                   "windowBatch": WINDOW_BATCH_AMPERE if a == "ampere" else WINDOW_BATCH},
        "attention": list(ATTENTION_ORDER),
        "fits": fits,
        "shortfallGB": shortfall_gb,
        "notes": notes,
        "mainGB": _round1(main_gb),
    }


# ------------------------------------------------------------------ 自检


SELFTEST_CASES = [
    # (vram, ram, arch, 期望 resident 下限, 期望 resident 上限, fits)
    #
    # 期望值按 BLOCK_GB = 1.326 推（bf16 主干 66.28 GB / 50 块，取自
    # `vdn-h3.files.json` 的分片字节和）。**不是** 432.5 MB（参考项目文档，
    # 与它自己的清单不自洽），也**不是** 0.667 GB（假设了不存在的 int8 主干）。
    # 块估小了会多报一倍常驻 → 规划器说放得下、实际 OOM。
    (8, 16, "ada", 3, 5, True),
    (12, 32, "ada", 6, 8, True),
    (16, 32, "ada", 9, 11, True),
    (24, 64, "ada", 15, 17, True),
    (32, 64, "blackwell", 21, 23, True),
    (4, 8, "turing", 0, 3, True),  # 装得下最小工作集，但架构不支援（notes 里有说明）
    (2, 4, "ada", 0, 0, False),   # 真的放不下一块
]


def selftest() -> int:
    fails = 0
    for vram, ram, arch, lo, hi, want_fits in SELFTEST_CASES:
        p = plan(vram, ram, arch=arch)
        r = p["blocks"]["resident"]
        ok = (lo <= r <= hi) and (p["fits"] == want_fits)
        if not ok:
            fails += 1
        print(("PASS " if ok else "FAIL ") + f"{vram}G/{ram}G {arch}: resident={r} (want {lo}..{hi}) fits={p['fits']}")

    # 不变式：常驻块永不超过 44，永远不会是 50（50 就没有预取空间了）
    for vram in (8, 16, 24, 32, 48, 80):
        r = plan(vram, 128)["blocks"]["resident"]
        if r > RESIDENT_MAX:
            fails += 1
            print(f"FAIL 上界：{vram}G 算出 resident={r} > {RESIDENT_MAX}")
    print("PASS 上界 44")

    # 槽位阈值
    if plan(12, 32)["transferSlots"] != 1:
        fails += 1
        print("FAIL 12G 预算应为单槽")
    if plan(16, 32)["transferSlots"] != 2:
        fails += 1
        print("FAIL 16G 预算应为双槽")
    print("PASS 预取槽位阈值 14 GiB")

    # VAE 20 GiB 分界：≥20 GiB 整块常驻；12 GiB 档放不下 36 块，必须流式
    if plan(24, 64)["vae"]["resident"] != VAE_BLOCKS:
        fails += 1
        print("FAIL 24G 的 VAE 应整块常驻")
    if plan(12, 32)["vae"]["streaming"] is not True:
        fails += 1
        print(f"FAIL 12G 的 VAE 应流式（算得 {plan(12, 32)['vae']['resident']} 块）")
    print("PASS VAE 20 GiB 分界")

    # 帧数对齐 17n+5
    for sec in (5, 6, 10, 12):
        f = h3_frames(sec)
        if (f - 5) % 17 != 0:
            fails += 1
            print(f"FAIL {sec}s 帧数 {f} 不是 17n+5")
    print("PASS 帧数对齐")

    # token 数与参考项目一致：1344×768 / 243 帧 = 72576
    if h3_tokens(1344, 768, 243) != 72576:
        fails += 1
        print(f"FAIL token 数 {h3_tokens(1344, 768, 243)} != 72576")
    print("PASS token 数 72576")

    # 架构拦截：turing/pascal 必须落在 notes 里明说，不能静默当「能跑」
    for a in ("turing", "pascal"):
        p = plan(24, 64, arch=a)
        if not any("跑不了" in n for n in p["notes"]):
            fails += 1
            print(f"FAIL {a} 未在 notes 里说明跑不了")
    print("PASS 架构拦截")

    print(("\n%d FAIL" % fails) if fails else "\n全部通过")
    return 1 if fails else 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VDN-H3 执行规划器（不加载权重）")
    ap.add_argument("--vram", type=float, help="空闲显存（GiB）")
    ap.add_argument("--ram", type=float, help="可用内存（GiB）")
    ap.add_argument("--total-vram", type=float, help="显存总量，给了就按它减 1 GiB 估算空闲")
    ap.add_argument("--total-ram", type=float, help="内存总量")
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--arch", default="ada", help="ampere/ada/blackwell/hopper/turing/pascal")
    ap.add_argument("--linux", action="store_true", help="按 Linux 的预留口径算（默认 Windows）")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    vram = args.vram if args.vram is not None else (args.total_vram - 1.0 if args.total_vram else 8.0)
    ram = args.ram if args.ram is not None else (args.total_ram if args.total_ram else 16.0)

    p = plan(vram, ram, args.width, args.height, args.seconds, args.arch, not args.linux)
    if args.json:
        print(json.dumps(p, ensure_ascii=False, indent=1))
        return 0

    pr = p["request"]
    print(f"请求 {pr['width']}×{pr['height']} / {pr['seconds']}s（{pr['frames']} 帧，{pr['tokens']} token）")
    print(f"预算 显存 {p['budget']['vramBudgetGB']} / 内存 {p['budget']['hostBudgetGB']} GiB")
    print(f"常驻 {p['blocks']['resident']}/{p['blocks']['total']} 块（溢出 {p['blocks']['spilled']} 块，pinned {p['pinnedGB']} GB）")
    print(f"预取 {p['transferSlots']} 槽 · VAE 常驻 {p['vae']['resident']}/{VAE_BLOCKS} · GEMM {p['gemm']}")
    print(f"分块 ff={p['chunks']['feedForward']} proj={p['chunks']['projection']} batch={p['chunks']['windowBatch']}")
    print(f"注意力 {' → '.join(p['attention'])}")
    print("结论 " + ("可以跑" if p["fits"] else f"跑不了：缺 {p['shortfallGB']} GB 显存"))
    for n in p["notes"]:
        print("  · " + n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
