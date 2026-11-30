#!/usr/bin/env python3
"""
Wan2.2-TI2V-5B worker（低显存档 · 12 GB 消费卡）

和 `video_worker.py` 是**同一份契约**：命令行参数、状态 JSON、产物落盘位置全一样，
由 model-server 按后端选择器二选一。这样换后端不动 API 层与前端。

为什么不复用 video_worker.py：那条路径绑死了 H3（DiffSynth 的 NF4 单文件格式、
`17n+5` 帧规则、原生音频合流）。Wan 是纯视频、帧规则是 `4n+1`、权重是 GGUF，
硬塞进一个函数会变成一堆 if，两边都难维护。

低显存的三条关键配置（12 GB 卡能跑的原因）：
  1. **权重 GGUF Q4**（约 3.4 GB）—— 从 20 GB bf16 压到 3.4 GB；
  2. **`enable_model_cpu_offload()`** —— umT5-XXL（11.4 GB）编码完就挪回内存，
     不和采样抢显存；
  3. **VAE tiling** —— 解码 49–121 帧时激活值不一次性铺满。

用法（model-server 会这么调）：
    python wan_worker.py --job xx --status xx.json --out DIR --port 3911 \
        --model <dir> --prompt "..." --size 832x480 --duration 5 \
        [--image first.png] [--last-frame last.png] [--seed 42] [--steps 8]
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
import traceback
from pathlib import Path

# ── 必须在 import torch 之前设的环境变量 ────────────────────────────────
#
# `expandable_segments:True` 让分配器按需扩展段，而不是一开始就切死固定大小的块。
# 低显存档是「逐参数搬上搬下」的负载：每层都要申请/释放同样大小的显存，
# 不开这个选项时碎片会越攒越多，跑到第 N 步突然报「差 80 MiB」，
# 而此时 `nvidia-smi` 上明明还有 1 GB 空闲 —— 那 1 GB 是被切碎的。
# 这是 PyTorch 官方推荐的「长跑先开」选项，代价接近零。
#
# 用 setdefault：部署脚本或用户显式设了值时以他们为准（排障时可能要关掉）。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def write_status(path, **kw):
    """原子写：半截 JSON 会让轮询端读到脏数据。"""
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**kw, "updated": time.time()}, ensure_ascii=False), "utf-8")
    tmp.replace(p)


def norm_size(size: str, default=(832, 480)):
    try:
        w, h = [int(float(x)) for x in str(size).lower().replace("*", "x").split("x")]
    except Exception:
        return default
    # Wan 的 patch 是 2×16×16 + VAE 16 倍空间压缩：长宽都要是 32 的倍数。
    # 舍入显式写 floor(v/32 + 0.5)：Python 的 round 是银行家舍入，
    # 和上游 `_video_size()` / `src/shared/size.ts` 的算法在 .5 处会错开一档。
    align = lambda v: max(256, int(v / 32.0 + 0.5) * 32)  # noqa: E731
    return align(w), align(h)


def build_plan(
    vram_gb: float,
    ram_gb: float,
    width: int,
    height: int,
    frames: int,
    model_gb: float,
    blocks: int,
    cc_major: int = 8,
    platform: str | None = None,
) -> dict:
    """给出「这台假设的机器会怎么跑」——**不加载任何权重**。

    这是 FreeVideo `./freevideo plan --vram-gib 8 --ram-gib 16` 的同类物，
    价值有两个：
      1. 用户在看到下载按钮之前就知道「跑不跑得动、缺多少」；
      2. 我们自己能在没有显卡的机器上**穷举** 8–32 GB 的矩阵做回归
         （`agent_scratch/_plan_matrix.py`），不用等真机。
    """
    win = (platform or sys.platform) == "win32"
    vreserve = min(1.0, max(0.25 if win else 0.5, vram_gb * 0.025))
    hreserve = min(4.0, max(2.0 if win else 1.0, ram_gb * 0.05))
    vram_budget = max(0.0, vram_gb - vreserve)
    host_budget = max(0.0, ram_gb - hreserve)

    # 激活工作集：与 src/shared/system.ts 的估算同一条公式
    px = width * height
    activation = round(0.55 + px / 1e6 * 0.6, 2)

    block_gb = (model_gb / blocks) if blocks else model_gb
    # 固定开销（VAE + 残差缓冲）先扣：只扣激活会得出「权重放得下」，
    # 解码时 VAE 上卡才发现多 0.6 GB。与 TS 的 FIXED_VRAM_OVERHEAD_GB 同源。
    overhead = 0.6
    by_vram = int((vram_budget - activation - overhead) / block_gb) if block_gb > 0 else 0
    resident = max(0, min(blocks, by_vram))
    spill = max(0.0, model_gb - resident * block_gb)
    pinned = min(spill, max(0.0, min(22.0, host_budget)))
    disk = (spill - pinned) > 0.5
    need_gb = block_gb + activation + overhead
    fits = resident > 0 and vram_budget >= need_gb
    shortfall = 0.0 if fits else round(need_gb - vram_budget, 2)

    attn = ["sage", "flash", "cudnn", "sdpa"] if cc_major >= 8 else ["flash", "cudnn", "sdpa"]
    # GEMM 档与 src/shared/system.ts:gemmFor() 同源：
    # Ampere / Ada / Blackwell 用 int8（消费卡的 CUTLASS W8A8 路径最成熟），
    # Hopper 与更老的卡用 FP8。这里只有 cc 主版本可用，所以按 8/9 分界。
    if cc_major == 9:
        gemm, gemm_note = "fp8", "per-channel FP8"
    elif cc_major >= 8:
        gemm, gemm_note = "int8", "ConvRot + 每行 int8 scale"
    else:
        gemm, gemm_note = "fp8", "per-tensor FP8"

    return {
        "request": {"width": width, "height": height, "frames": frames, "tokens": frames * (width // 16) * (height // 16)},
        "budget": {
            "vram_total_gb": round(vram_gb, 1),
            "vram_reserve_gb": round(vreserve, 2),
            "vram_budget_gb": round(vram_budget, 2),
            "host_total_gb": round(ram_gb, 1),
            "host_reserve_gb": round(hreserve, 2),
            "host_budget_gb": round(host_budget, 2),
            "activation_gb": activation,
        },
        "residency": {
            "blocks": blocks,
            "block_gb": round(block_gb, 3),
            "resident_blocks": resident,
            "spill_gb": round(spill, 2),
            "pinned_gb": round(pinned, 2),
            "disk_stream": disk,
            "fits": fits,
            "shortfall_gb": shortfall,
        },
        "attention": {"order": attn, "arch_gate": "sm_80+" if cc_major >= 8 else "legacy"},
        "gemm": {"format": gemm, "note": gemm_note},
        "note": (
            f"常驻 {resident}/{blocks} 块（单块 {block_gb:.2f} GB）"
            + (f"，其余 {pinned:.1f} GB 走 pinned 内存预取" if pinned > 0.5 else "")
            + ("，放不下的每步从磁盘重读" if disk else "")
            if fits
            else f"显存放不下最小工作集，还缺 {shortfall} GB"
        ),
    }


def norm_size_one(v: float, scale: float = 1.0) -> int:
    """单边按比例缩放后对齐到 32（Wan 的 patch 要求），最小 256。

    OOM 降档时用：**必须重新对齐**，不能直接 `w * 0.8` —— 832×0.8 = 665.6，
    不对齐的话 diffusers 会在内部悄悄裁成 656（32 的倍数），
    而我们记的「实际尺寸」还是 666，日志和产物对不上。
    """
    return max(256, int(v * scale / 32.0 + 0.5) * 32)


def frames_for(duration: float, fps: int = 24, cap: int = 121) -> int:
    """`4n+1` 帧（VAE 时间压缩 4），且不超过模型上限 121 帧。"""
    want = max(5, int(round(duration * fps)))
    n = max(1, int(round((want - 1) / 4.0)))
    return min(cap, 4 * n + 1)


def pick_gguf(model_dir: Path, explicit: str | None) -> Path:
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    env = os.environ.get("YJ_VIDEO_GGUF", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    cands = sorted(model_dir.glob("*.gguf"))
    if not cands:
        raise RuntimeError(
            f"{model_dir} 里没有 .gguf 权重。低显存档需要 GGUF（Q4_K_M 约 3.4 GB）"
        )
    # 优先 Turbo（4 步蒸馏）：同样是 Q4_K_M，只因权重被蒸馏过，
    # 就能把 30+ 步的采样压到 4 步 —— 12 GB 卡上这是最大的那个倍数。
    for prefer in ("Turbo", "turbo"):
        for c in cands:
            if prefer in c.name and "Q4_K_M" in c.name:
                return c
    # 其次 Q4_K_M：12 GB 卡的性价比档
    for prefer in ("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0"):
        for c in cands:
            if prefer in c.name:
                return c
    return cands[0]


def is_turbo(gguf_path: Path) -> bool:
    """蒸馏权重（Turbo / Lightning / Distill）：4 步、CFG 1.0、不吃负向提示词。

    判文件名而不是判配置：这些仓库都是「同一个架构、不同权重」，
    目录里的 config.json 完全一样，能区分的只有权重名。
    """
    n = gguf_path.name.lower()
    return any(k in n for k in ("turbo", "lightning", "distill", "4step", "4-step"))


def load_transformer(gguf_path: Path, torch, model_dir: Path):
    from diffusers import GGUFQuantizationConfig  # noqa: PLC0415
    from diffusers.models.transformers.transformer_wan import (  # noqa: PLC0415
        WanTransformer3DModel,
    )

    # **必须显式给 config**：不给的话 diffusers 会去 Hub 上按默认仓库名
    # （Wan-AI/Wan2.1-I2V-14B-480P-Diffusers）拉 config.json —— 离线机器上
    # 报的是「does not appear to have a file named config.json」，
    # 看起来像权重坏了，其实只是它在找一份本地已有的配置。
    cfg_dir = model_dir / "transformer"
    kwargs = {}
    if (cfg_dir / "config.json").is_file():
        kwargs["config"] = str(cfg_dir)

    quant = GGUFQuantizationConfig(compute_dtype=torch.bfloat16)
    model = WanTransformer3DModel.from_single_file(
        str(gguf_path),
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        **kwargs,
    )
    # 同一个 diffusers 缺陷：一维 BF16 张量会被按字节数建参数（见 deploy/gguf_fix.py）
    try:
        from gguf_fix import repair_bf16_1d  # noqa: PLC0415

        repair_bf16_1d(model, gguf_path)
    except Exception:
        pass
    return model


def build_pipe(model_dir: Path, transformer, with_image: bool):
    """按有无首帧选管线：TI2V 的 5B 是同一个 transformer 干两件事。"""
    import diffusers  # noqa: PLC0415

    names = (
        ("WanImageToVideoPipeline", "WanPipeline")
        if with_image
        else ("WanPipeline", "WanImageToVideoPipeline")
    )
    cls = None
    for name in names:
        cls = getattr(diffusers, name, None)
        if cls is not None:
            break
    if cls is None:
        raise RuntimeError(
            "当前 diffusers 没有 Wan 管线，请 pip install -U diffusers（需 ≥ 0.35）"
        )
    return cls.from_pretrained(str(model_dir), transformer=transformer, torch_dtype=None)


def call_kwargs(pipe, base: dict) -> dict:
    """只传管线真的认的形参（不同 diffusers 版本差异很大）。"""
    import inspect  # noqa: PLC0415

    params = set(inspect.signature(pipe.__call__).parameters)
    out = {}
    for k, v in base.items():
        if k in params:
            out[k] = v
        elif k == "image" and "image" not in params and "start_image" in params:
            out["start_image"] = v
        elif k == "last_image" and "end_image" in params:
            out["end_image"] = v
    return out


def force_fast_attention(torch) -> str:
    """把 SDPA 后端钉在 flash / mem-efficient 上，返回实际启用的名字。

    为什么必须显式设：PyTorch 的自动挑选在部分 head_dim / dtype 组合下会退回
    `math` 后端，而 math 会把**整张 attention 矩阵实体化**（O(n²)）。
    97 帧 480×832 是 156k token，math 后端光这一项就要十几 GB ——
    报出来的却是「Tried to allocate 80.00 MiB」，看着像只差一点点，
    实际是把显存全铺在了一张根本不需要落地的矩阵上。

    4070 是 sm89，flash 与 mem-efficient 都支持；两个都开，让 PyTorch 自己挑
    更快的那个。不禁用 math：万一某个头维度两个后端都吃不下，
    退回 math 虽然慢，但至少能出片，比直接抛错好。
    """
    picked = []
    for name, fn in (
        ("flash", torch.backends.cuda.enable_flash_sdp),
        ("mem_efficient", torch.backends.cuda.enable_mem_efficient_sdp),
    ):
        try:
            fn(True)
            picked.append(name)
        except Exception:  # noqa: BLE001, S110
            pass
    return "+".join(picked) or "默认"


def enable_tf32(torch) -> bool:
    """Ampere 及以上开 TF32，返回是否真的开了。

    TF32 是「fp32 的矩阵乘用 19 位尾数算」，Ampere 起有硬件支持，
    在扩散模型上是**几乎免费的 1.5–2 倍**：画质差异肉眼不可见（尾数少 4 位），
    而 attention 与 conv 的吞吐直接翻倍。Turing 及以下没有这个单元，
    开了也只是被忽略（PyTorch 会静默降级），所以按架构判断再开，别写死 True。

    为什么值得单独一个函数：这两个开关是**全局**的，一旦开了会污染同进程的
    所有算子；把它写在一处，日志里能证明「这次跑的是 TF32」，
    而不是靠「感觉快了」。
    """
    try:
        cap = torch.cuda.get_device_capability(0)
        if cap[0] < 8:
            return False
        torch.backends.cuda.matmul.allow_tf32 = True
        # cudnn.allow_tf32 在老版本里叫 allow_tf32，新版本改名成 conv.fp32_precision
        try:
            torch.backends.cudnn.allow_tf32 = True
        except Exception:  # noqa: BLE001, S110
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


# diffusers 的注意力后端名和口语名不一样：口语说 flash / sdpa，
# 库里认的是 `_native_flash` / `_native_efficient`。写错名字不会报「名字错」，
# 而是抛 ImportError，看起来像「没装包」。
_ATTN_BACKEND = {
    "sage": "sage",
    "flash": "_native_flash",
    "cudnn": "_native_cudnn",
    "sdpa": "_native_efficient",
    "xformers": "xformers",
}


def vram_budget_gb(torch, platform: str | None = None) -> float:
    """显存预算：**空闲**减去预留，返回 GB。

    数值与 `src/shared/system.ts:budgetsFor()` 同源（FreeVideo 的实测口径）：
    预留空闲的 2.5%，钳在 0.5–1 GiB（Windows 0.25 GiB 起）。

    为什么用空闲而不是总量：总量是「卡有多大」，空闲才是「现在能用多少」。
    开着一堆程序时 12 GB 卡只剩 6 GB，按总量排计划必然 OOM，
    而报错只写「差 80 MiB」，看起来像差一点点 —— 实际是预算从一开始就算错了。
    """
    import sys as _sys  # noqa: PLC0415

    win = (_sys.platform == "win32") if platform is None else (platform == "win32")
    try:
        free, _total = torch.cuda.mem_get_info()
        free_gb = free / 1024 ** 3
    except Exception:  # noqa: BLE001
        try:
            free_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        except Exception:  # noqa: BLE001
            return 0.0
    reserve = min(1.0, max(0.25 if win else 0.5, free_gb * 0.025))
    return max(0.0, free_gb - reserve)


def apply_attention_backend(pipe, order, log=print) -> str:
    """按优先级换注意力后端，返回真正生效的那个。

    为什么要在**建完管线之后**单独做：`force_fast_attention()` 只改
    `torch.backends.cuda.enable_*_sdp`，那是「SDPA 内部挑哪个 kernel」；
    而 SageAttention 是**换掉整个 attention processor**，只能在模块建好之后换。

    顺序是「装到哪个用哪个」，不是「哪个快用哪个」：SageAttention 要单独
    pip 装（cu 版本还必须对得上），大多数用户机器上根本没有，所以要有 fallback，
    并且**把失败原因打出来** —— 否则「为什么没变快」永远查不到。
    """
    model = getattr(pipe, "transformer", None)
    if model is None or not hasattr(model, "set_attention_backend"):
        log("[attn] 这个 diffusers 版本不支持切换注意力后端，用 SDPA 默认")
        return "default"
    for want in order:
        name = _ATTN_BACKEND.get(want, want)
        try:
            model.set_attention_backend(name)
            log(f"[attn] {name} 已启用")
            return name
        except Exception as e:  # noqa: BLE001
            log(f"[attn] {name} 不可用（{type(e).__name__}: {e}）")
    log("[attn] 全部候选不可用，保持默认")
    return "default"


def free_vram_gb(torch) -> float:
    """此刻显卡上空闲多少（GB）。分配器缓存的那部分算「可用」，可以回收。"""
    try:
        free, _total = torch.cuda.mem_get_info()
        return free / 1024 ** 3
    except Exception:  # noqa: BLE001
        return 0.0



def pick_offload_mode(torch) -> str:
    """没显式配 `YJ_WAN_OFFLOAD` 时，按显存自动选档。

    为什么要自动：`model`（组件级）会把整个 5B 搬上卡，fp16 就是 10 GB ——
    12 GB 卡上加上 activations 必然撞线，而报错只写「差 80 MiB」，
    用户和我们都看不出是策略选错了。12 GB 卡必须走逐参数 offload，
    显存换时间；20 GB 以上才值得全量上卡。

    阈值与 `src/shared/system.ts:runtimeProfileFor()` **同源**（24 / 14 / 8），
    改一处必须改两处，否则「面板说全上卡、worker 走逐参数」这类错位
    只会在速度上体现，永远不报错。
    """
    if not torch.cuda.is_available():
        return "model"
    # 按**预算**判，不按总量：开着浏览器时 12 GB 卡的空闲预算可能只有 7 GB，
    # 这时「14 GB 以上走组件级」就不成立，得走逐参数。
    budget_gb = vram_budget_gb(torch)
    if budget_gb >= 24:
        return "none"
    if budget_gb >= 14:
        return "model"
    # 12 GB 及以下：自己管 block（pinned + 每步搬运 + 预取）。
    # 比逐参数（group/leaf_level）强一个量级：leaf_level 每个参数一次小拷贝，
    # 一个 5B 主干切成上千次 PCIe 事务，时间几乎全花在搬运上；
    # 按 block 打整包 + 复用槽位 + 预取重叠，才是「低显存不掉速」。
    # 接管失败会自动回退 group（见 apply_offload）。
    return "blocks"


def _group_offload_kwargs(fn, torch) -> dict:
    """挑出这个 diffusers 版本真的认的 kwargs。

    为什么要反射而不是直接写死：`use_stream` / `record_stream` 是 0.33 之后才有的，
    老版本传进去是 `TypeError`，而 `TypeError` 会被下面的 `except` 吞掉，
    最终表现是「offload 没生效、显存还是占满」—— 这种「静默退回」比直接报错难查十倍。

    这三个参数合起来就是低显存档不掉速的全部秘密：
      · `use_stream`     —— 权重拷贝放到独立的 CUDA stream，和计算重叠
      · `record_stream`  —— 让分配器知道这块内存被别的 stream 用着，别提前复用
      · `non_blocking`   —— 走 pinned memory 的异步拷贝，不阻塞 CPU
    不开这一组时，每层都要「等 PCIe 拷完再算」，12 GB 卡上实测慢 1.6–2 倍；
    开了之后拷下一层与算这一层并行，掉速能压到 10% 量级。
    """
    import inspect  # noqa: PLC0415

    try:
        params = inspect.signature(fn).parameters
    except Exception:  # noqa: BLE001
        return {}
    want = {
        "offload_type": "leaf_level",
        "use_stream": True,
        "record_stream": True,
        "non_blocking": True,
    }
    return {k: v for k, v in want.items() if k in params}


def apply_offload(pipe, torch, mode_override: str | None = None) -> str:
    """显存换时间的四档策略，返回实际采用的档位。

    · `none` —— 全放卡上，24 GB 以上才用。
    · `model` —— `enable_model_cpu_offload()`：整组件在 CPU/GPU 之间搬。
      umT5 编码器（11 GB）只在编码那一步上卡，采样期间显存全部留给 DiT。
      12 GB 卡实测峰值约 8 GB。
    · `group` —— 再细一层，逐参数过：显存峰值降到 3–4 GB，8 GB 甚至 6 GB 卡也能跑。
      配合上面的异步拷贝，代价从「慢 1.5–2 倍」降到「慢 10–20%」。
    · `sequential` —— 逐层过，最慢但一定跑得起来（4 GB 卡的最后手段）。
    """
    mode = (mode_override or os.environ.get("YJ_WAN_OFFLOAD") or "").strip().lower()
    if not mode:
        mode = pick_offload_mode(torch)
    print(f"[offload] 模式 {mode}", flush=True)
    if mode == "blocks":
        # 自己管 transformer 的 block：权重钉在页锁定内存，按块换入复用的 GPU 槽位，
        # 算当前块时预取下一块。比 group（逐参数）少一到两个数量级的 PCIe 事务。
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from block_stream import BlockStreamer  # noqa: PLC0415

            st = BlockStreamer(pipe.transformer, device="cuda", verbose=True)
            n = st.takeover()
            if n:
                print(f"[offload] blocks 接管 {n} 块 / 常驻 {st.resident}", flush=True)
                return "blocks"
            print("[offload] 未识别 block 结构，回退 group", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[offload] blocks 不可用：{e!r}，回退 group", flush=True)
        mode = "group"
    if mode == "none":
        pipe.to("cuda")
        return "none"
    if mode == "sequential":
        # 逐子模块 offload：不依赖「管线结构能不能被切成 group」，
        # 靠 accelerate 的 hook 一层一层搬，峰值只剩一层权重。
        #
        # 为什么需要这一档：`group` 表面上配了 block_level/每 group 1 块，
        # 但 Wan 的 transformer 结构不被识别时，整块 5B（fp16 约 10 GB）会被
        # 当成**一个** group 搬上卡 —— 峰值和全量上卡没区别，
        # 报错却是「差 80 MiB」，查起来像差一点，其实是策略没生效。
        # 代价是慢（每层过一次 PCIe），但 12 GB 卡上能把事办成。
        try:
            pipe.enable_sequential_cpu_offload()
            return "sequential"
        except Exception as e:  # noqa: BLE001
            # 不能静默 pass：这条一旦失败就会落到组件级 offload，
            # 也就是「整个 5B 上卡」，而两条路在报错上都是「差几十 MiB」，
            # 不打印真实异常根本分不出是策略没生效还是显存真不够。
            print(f"[offload] sequential 不可用：{e!r}", flush=True)
    if mode == "group":
        try:
            from diffusers.hooks import apply_group_offloading  # noqa: PLC0415

            # 用 leaf_level 而**不是** block_level。
            #
            # block_level 靠 `_no_split_modules` 找模块边界；Wan 的 DiT 没有这个
            # 声明，于是整块 5B（fp16 约 10 GB）被当成**一个** group 搬上卡 ——
            # 峰值和「全量上卡」一样，报错只是「差 80 MiB」，看着像差一点。
            # 实测三个不同分辨率 / 帧数配置，占用恒为 10.51 GiB，就是这个原因。
            # leaf_level 逐个参数搬，不依赖结构声明，一定能压下来。
            kw = _group_offload_kwargs(apply_group_offloading, torch)
            print(f"[offload] group kwargs {sorted(kw)}", flush=True)
            for mod, name in ((pipe.transformer, "transformer"), (pipe.text_encoder, "text_encoder")):
                try:
                    apply_group_offloading(
                        mod,
                        onload_device=torch.device("cuda"),
                        offload_device=torch.device("cpu"),
                        **kw,
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"[offload] {name} leaf_level 失败：{e!r}", flush=True)
            # VAE 反而要**整体上卡**。
            #
            # 它只有 ~250 MB（127M 参数 fp16），逐参数搬一次的代价却摊在每一层卷积上：
            # 实测 97 帧解码被它拖到 250 秒，占整条链路的一半以上。
            # 真正吃显存的是 transformer（5B），那个已经按 leaf_level 压住了，
            # 采样时实测只占 5.0 GB，留出的余量足够 VAE 整块解码。
            try:
                pipe.vae.to("cuda")
            except Exception as e:  # noqa: BLE001
                print(f"[offload] vae 上卡失败：{e!r}", flush=True)
            return "group"
        except Exception as e:  # noqa: BLE001
            print(f"[offload] group 不可用：{e!r}", flush=True)
    try:
        pipe.enable_model_cpu_offload()
        return "model"
    except Exception:
        pipe.to("cuda")
        return "none"


def apply_vae_memory(pipe, torch) -> str:
    """按显存决定 VAE 解码怎么切，返回实际策略。

    切块不是「越切越好」：
      · **整帧解码**画质最好、最快（VAE 只 ~250 MB，整块上卡几乎不占显存）。
      · **slicing** 只按 batch 切帧，几乎不掉画质，长视频（97 帧以上）必须开。
      · **tiling** 是空间切块，会**掉画质**（块边界接缝）+ 变慢，
        只有显存真的放不下激活值时才该开 —— 以前是三个无条件开、
        在 12 GB 卡上把 1080p 的细节糊掉，属于「用画质换一个本来就够用的显存」。
    """
    try:
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    except Exception:  # noqa: BLE001
        total_gb = 0
    # FreeVideo 的实测阈值：**20 GiB 以下** VAE 才需要部分驻留 + 流式解码。
    # 高于它整帧解码更快、画质也更好（切块会在边界留接缝）。
    modes = ["enable_slicing"] if total_gb >= 20 else ["enable_tiling", "enable_slicing"]
    applied = []
    for fn in modes:
        try:
            getattr(pipe.vae, fn)()
            applied.append(fn.replace("enable_", ""))
        except Exception as e:  # noqa: BLE001
            print(f"[vae] {fn} 不可用：{e!r}", flush=True)
    label = "+".join(applied) or "plain"
    print(f"[vae] 解码策略 {label}（显存 {total_gb:.1f} GB）", flush=True)
    return label


def save_video(frames, dest: Path, fps: int) -> None:
    """写 mp4。优先 imageio（自带 ffmpeg），没有再退回 opencv。

    不用 `diffusers.utils.export_to_video` 直接写：它两个后端都没装时抛的是
    ImportError，而这条链路里「生成成功了但写不出文件」是最冤的失败。
    """
    try:
        import imageio  # noqa: PLC0415

        w = imageio.get_writer(str(dest), fps=fps, codec="libx264", quality=8,
                               macro_block_size=None)
        try:
            for f in frames:
                w.append_data(f)
        finally:
            w.close()
        return
    except Exception:
        pass
    from diffusers.utils import export_to_video  # noqa: PLC0415

    export_to_video(frames, str(dest), fps=fps)


def main() -> None:
    ap = argparse.ArgumentParser()
    # job / status / out / model 在 `--plan` 模式下不需要（只算计划、不加载权重），
    # 所以不设 required，改在下面显式校验。
    ap.add_argument("--job", default=None)
    ap.add_argument("--status", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--port", type=int, default=3911)
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--duration", type=float, default=5)
    ap.add_argument("--size", default="832x480")
    ap.add_argument("--backend", default="wan")
    ap.add_argument("--variant", default="auto")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--last-frame", default=None)
    ap.add_argument("--gguf", default=None)
    ap.add_argument(
        "--offload", default=None,
        help="强制 offload 档（none/model/blocks/group/sequential）；不给则按显存自动选",
    )
    # ── 计划模式（不加载权重）──────────────────────────────────────────
    ap.add_argument("--plan", action="store_true", help="只打印自适应执行计划，不加载模型")
    ap.add_argument("--vram-gib", type=float, default=0.0, help="计划模式：假设的显存总量")
    ap.add_argument("--ram-gib", type=float, default=0.0, help="计划模式：假设的内存总量")
    ap.add_argument("--compute-cap", type=int, default=8, help="计划模式：假设的架构主版本（8=Ampere）")
    ap.add_argument("--model-gb", type=float, default=3.4, help="计划模式：transformer 主干体积（不含文本编码器/VAE）")
    ap.add_argument("--blocks", type=int, default=30, help="计划模式：transformer 块数")
    args = ap.parse_args()

    if args.plan:
        # 只在计划模式里用：真实显存/内存优先，没给就用参数
        vram = args.vram_gib
        ram = args.ram_gib
        if vram <= 0 or ram <= 0:
            try:
                import torch  # noqa: PLC0415

                if vram <= 0:
                    _free, total = torch.cuda.mem_get_info()
                    vram = total / 1024 ** 3
            except Exception:  # noqa: BLE001
                pass
            if ram <= 0:
                try:
                    ram = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / 1024 ** 3
                except Exception:  # noqa: BLE001
                    ram = 0
            vram = vram or 12.0
            ram = ram or 32.0
        w, h = norm_size(args.size)
        plan = build_plan(
            vram, ram, w, h, frames_for(args.duration),
            args.model_gb, args.blocks, args.compute_cap,
        )
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    missing = [n for n in ("job", "status", "out", "model") if not getattr(args, n)]
    if missing:
        ap.error("缺少参数：" + " ".join("--" + m for m in missing))

    status = args.status
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"video_{args.job}.mp4"
    write_status(status, status="processing", progress=0.02, message="准备加载 Wan2.2-TI2V-5B")

    try:
        import torch  # noqa: PLC0415

        # 视频 worker 是独立进程，必须自己画线：子进程不继承父进程的显存预算。
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from vram_guard import setup as _vram_setup  # noqa: PLC0415

            write_status(
                status, status="processing", progress=0.03,
                message="限制显存预算（超线报错，不回落系统内存）",
            )
            info = _vram_setup(lambda m: write_status(
                status, status="processing", progress=0.03, message=m
            ), "wan")
            write_status(
                status, status="processing", progress=0.04,
                message=f"显存预算 {info.get('vram_budget_gb')} GB / 线程 {info.get('torch_threads')}",
            )
        except Exception as e:  # noqa: BLE001
            write_status(
                status, status="processing", progress=0.04,
                message=f"显存预算未启用（{e!r}），仍会尝试生成",
            )

        # attention 后端必须在建管线之前定好：processor 是在 pipeline 构造时
        # 绑上去的，之后再改环境变量对已经建好的模块无效。
        _attn = force_fast_attention(torch)
        _tf32 = enable_tf32(torch)
        write_status(
            status, status="processing", progress=0.04,
            message=f"attention 后端 {_attn} · TF32 {'开' if _tf32 else '关'}",
        )

        model_dir = Path(args.model)
        if not (model_dir / "model_index.json").is_file():
            raise RuntimeError(f"{model_dir} 不是 diffusers 模型目录（缺 model_index.json）")

        gguf = pick_gguf(model_dir, args.gguf)
        turbo = is_turbo(gguf)
        w, h = norm_size(args.size)
        fps = 24
        frames = frames_for(args.duration, fps)
        # 蒸馏权重只认 4 步 / CFG 1.0：跑 28 步不但慢 7 倍，还会因为超出训练分布
        # 把画面跑糊（这是少步数模型最常见的误用）。
        #
        # 非蒸馏的 Q4_K_M 反过来 —— **8 步根本不够**。实测 97 帧 / 8 步：
        # 第 49 帧人物就拖成油彩，末帧结构全毁（店铺变成抽象色块）。
        # 同一输入换 24 步，末帧人物、路面反光、店面结构全部正常。
        # 官方口径是 50 步；24 步是 12 GB 卡上「画质能交付」和「等得起」的折中。
        steps = args.steps or int(
            os.environ.get("YJ_VIDEO_STEPS", "4" if turbo else "24")
        )
        cfg_scale = float(
            os.environ.get("YJ_VIDEO_CFG", "1.0" if turbo else "5.0")
        )

        write_status(
            status, status="processing", progress=0.05,
            message=(
                f"加载 {gguf.name}（{gguf.stat().st_size/1e9:.2f} GB"
                f"{'，4 步蒸馏' if turbo else ''}）"
            ),
        )
        transformer = load_transformer(gguf, torch, model_dir)

        first = Path(args.image[0]) if args.image else None
        write_status(status, status="processing", progress=0.12,
                     message=f"加载管线（{'图生视频' if first else '文生视频'}）—— 首次约 3 分钟")
        pipe = build_pipe(model_dir, transformer, bool(first))
        _off = apply_offload(pipe, torch, args.offload)

        # 注意力后端只能在模块建好之后换（processor 是模块属性，不是全局开关）。
        # 顺序可被 YJ_WAN_ATTN 覆盖（排障时用来强制某一档）；
        # 默认按架构给：Ampere 以上从 SageAttention 2 试起，Turing 只能 flash。
        _order = [s.strip() for s in (os.environ.get("YJ_WAN_ATTN") or "").split(",") if s.strip()]
        if not _order:
            try:
                _cap = torch.cuda.get_device_capability(0)
            except Exception:  # noqa: BLE001
                _cap = (0, 0)
            _order = ["sage", "flash", "cudnn", "sdpa"] if _cap[0] >= 8 else ["flash", "cudnn", "sdpa"]
        _attn_backend = apply_attention_backend(pipe, _order)
        _vae_mode = apply_vae_memory(pipe, torch)
        write_status(
            status, status="processing", progress=0.13,
            message=f"执行计划：offload={_off} · attn={_attn_backend} · VAE={_vae_mode}",
        )

        # 诊断：offload 到底有没有把权重搬走。
        #
        # 只看「配置了 group offload」不够 —— 参数如果还留在 cuda 上，hook 每次
        # onload 都是空操作，显存照样占满，而报错只说「差 80 MiB」，看起来像差一点。
        # 实测就是这样：改分辨率后占用一个字节都不变，说明占的就是权重本身。
        def _dev(mod):
            try:
                return str(next(mod.parameters()).device)
            except Exception:  # noqa: BLE001
                return "-"

        def _gb(fn):
            try:
                return f"{fn() / 1e9:.2f}GB"
            except Exception:  # noqa: BLE001
                return "?"

        print(
            "[offload] device  "
            f"transformer={_dev(pipe.transformer)} "
            f"text_encoder={_dev(pipe.text_encoder)} "
            f"vae={_dev(pipe.vae)}  "
            f"allocated={_gb(torch.cuda.memory_allocated)} "
            f"reserved={_gb(torch.cuda.memory_reserved)} "
            f"budget={_gb(torch.cuda.get_device_properties(0).total_memory)}",
            flush=True,
        )
        # VAE 策略在 apply_vae_memory 里按显存定了，这里不再无条件开 tiling ——
        # 以前三个开关全开，在 12 GB 卡上把 1080p 的细节糊掉，
        # 是「拿画质换一个本来就够用的显存」。
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass

        from PIL import Image  # noqa: PLC0415

        prompt = args.prompt.strip() or "自然流畅的镜头运动，真实摄影质感"

        def on_step(p, i, t, kw):
            # 0.15 → 0.88 的采样段
            try:
                total = len(getattr(p, "_num_timesteps", None) or range(steps))
            except Exception:
                total = steps
            write_status(status, status="processing",
                         progress=0.15 + 0.73 * (i + 1) / max(1, total),
                         message=f"采样 {i + 1}/{max(1, total)}")
            return kw

        base = {
            "prompt": prompt,
            "height": h,
            "width": w,
            "num_frames": frames,
            "num_inference_steps": steps,
            "guidance_scale": cfg_scale,
            "callback_on_step_end": on_step,
        }
        # 蒸馏权重没有 CFG：给负向提示词只会多跑一遍编码，结果一模一样
        if cfg_scale > 1.0:
            base["negative_prompt"] = "低质量，模糊，畸变，静止画面"

        if args.seed not in (None, ""):
            try:
                base["generator"] = torch.Generator("cpu").manual_seed(int(args.seed))
            except Exception:
                pass
        if first:
            base["image"] = Image.open(first).convert("RGB")
        if args.last_frame:
            base["last_image"] = Image.open(args.last_frame).convert("RGB")

        kw = call_kwargs(pipe, base)

        # ── OOM 自动降档重试 ────────────────────────────────────────────
        #
        # 抄 FreeVideo 的策略：**先腾地方，再缩分区**。
        # 顺序是有道理的：
        #   1. empty_cache 回收分配器缓存 —— 常常这一步就够了（碎片问题）；
        #   2. 分辨率降一档 —— 激活是 O(像素×帧)，降 25% 面积等于降 25% 峰值；
        #   3. 帧数降一档 —— 最后才动时长，因为用户最在意的是「几秒」。
        # 每次都把「为什么降」写进状态，用户看到的是「显存不足，已降到 1024×576」，
        # 而不是一个干巴巴的 OutOfMemoryError。
        attempts = [(w, h, frames)]
        if w * h >= 640 * 384:
            attempts.append((norm_size_one(w, 0.8), norm_size_one(h, 0.8), frames))
        attempts.append((norm_size_one(w, 0.7), norm_size_one(h, 0.7), min(frames, frames_for(args.duration * 0.7, fps))))

        result = None
        used = None
        for idx, (aw, ah, af) in enumerate(attempts):
            try:
                trial = dict(kw)
                # 只覆盖管线真的认的形参（call_kwargs 已经把不认的剔掉了）
                if "width" in trial:
                    trial["width"] = aw
                if "height" in trial:
                    trial["height"] = ah
                if "num_frames" in trial:
                    trial["num_frames"] = af
                write_status(
                    status, status="processing", progress=0.14,
                    message=f"生成 {aw}×{ah} / {af} 帧 / {af/fps:.1f}s"
                    + ("" if idx == 0 else "（显存不足，已自动降档重试）"),
                )
                t0 = time.time()
                result = pipe(**trial)
                used = (aw, ah, af)
                break
            except torch.cuda.OutOfMemoryError as e:  # 只在真 OOM 时降档
                print(f"[oom] 第 {idx + 1} 次尝试失败：{e}", flush=True)
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception:  # noqa: BLE001, S110
                    pass
                if idx == len(attempts) - 1:
                    write_status(
                        status, status="failed", progress=0.0,
                        message=(
                            f"显存不足（已降到 {aw}×{ah} / {af} 帧仍失败）。"
                            f"当前显存预算 {vram_budget_gb(torch):.1f} GB，"
                            "请关掉占用显存的程序，或把分辨率/时长再调低"
                        ),
                    )
                    return

        video = result.frames[0] if hasattr(result, "frames") else result[0]

        write_status(status, status="processing", progress=0.92, message="解码 / 写盘")
        save_video(video, dest, fps)
        if not dest.exists():
            raise RuntimeError("生成结束但没有产物文件")

        size_mb = round(dest.stat().st_size / 1048576, 2)
        uw, uh, uf = used or (w, h, frames)
        write_status(
            status, status="succeeded", progress=1.0,
            url=f"http://127.0.0.1:{args.port}/files/{dest.name}",
            message=(
                f"完成（{size_mb} MB / {uw}x{uh} / {uf/fps:.1f}s"
                f" / {time.time()-t0:.0f}s / {gguf.name} / {_off}+{_attn_backend}）"
            ),
        )
    except Exception as e:  # noqa: BLE001
        print(traceback.format_exc()[-1800:], file=sys.stderr, flush=True)
        write_status(status, status="failed", progress=0.0,
                     message=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
