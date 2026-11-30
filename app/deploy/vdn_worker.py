#!/usr/bin/env python3
"""
VDN-H3 worker（OpenVDN 官方推理层 · 8 步蒸馏）

和 `video_worker.py`（DiffSynth NF4）、`wan_worker.py`（Wan2.2 低显存档）、
`flash_worker.py`（HyperFlow）是**同一份契约**：命令行参数、状态 JSON、
产物落盘位置全一样，由 model-server 按后端选择器四选一。

为什么不是「在 flash_worker 里加一个分支」
------------------------------------------
两者连推理栈都不是同一套：

  HyperFlow   `fl2va_int8_convrot/` 自包含一个 convrot INT8 主干，
              用 diffusers 通用 loader 就能起，文本编码与主干同进程。
  VDN-H3      OpenVDN 自己的 `src/models/*`（hybrid attention + DeltaNet 线性扫描
              + Triton temporal-conv 内核），`src/inference/render.py` 里把
              `[text | keyframes | audio | video]` 的打包布局整个内联了；
              文本编码是**独立进程**，跑完即退（这是 8 GB 显存能跑的关键）。
              它的 `deploy/vdn/` 由我们 vendor（Apache 2.0，见 NOTICE-yj.md）。

硬塞进一个文件只会变成 if 森林，而且两边都改不动。

三处与其它 worker 不同的地方，都在这里显式处理
----------------------------------------------
1. **画布是 latent 常量**：`src/inference/render.py` 里 `LATENT_H, LATENT_W = 48, 84`
   写死（768×1344，16 倍空间 VAE），配置里没有 width/height 字段。
   本文件在调用前覆盖这两个模块全局量 —— 所以 `--size` 才真正生效。
   **必须是 16 的倍数**，否则 `LATENT_* // 16` 会丢掉几行像素而不报错。

2. **文本编码器不在渲染进程里**：Qwen3VL 有 32B（NVFP4 15.7 GB，或 bf16 62 GB），
   跟 33 GB 的 bf16 主干放同一个进程必然 OOM。
   这里 fork 一个子进程跑 `encode_nvfp4.py`（没有 NVFP4 时退回上游 `encode_prompt.py`），
   产物是 `.pt` 缓存，同 prompt + 同图复用（按内容 sha1 命名）。子进程退出后显存全还。

   首尾帧 / 参考图也走这条路：NVFP4 文件里带完整视觉塔（`visual.*`，1.19 GB 原样 BF16），
   带图时多实化它，语言层照旧逐层搬运 —— 所以「图生视频」不再需要退回 bf16 路线。

3. **蒸馏 adapter 是独立目录**：`stage-dmd-step-250/` 不是「量化档」，
   它是一组 LoRA 权重，要 `apply_hybrid_attention_transform` 之后 merge 进主干。
   `--checkpoint` 指它；不给就是 dense 基线（50 步，慢且不是训练过的轨迹）。

4. **图参数按后端语义折叠**：服务端只发通用的 `--image`（可重复）+ `--last-frame`，
   由 `keyframe_request()` 折成 i2va / l2va / fl2va / ref2va。猜错模式的代价
   不是报错，而是渲染按另一种布局打包，出片「像那么回事但不对劲」。

用法（model-server 会这么调）：
    python vdn_worker.py --job xx --status xx.json --out DIR --port 3911 \
        --model /root/models/vdn-h3/h3-base \
        --checkpoint /root/models/vdn-h3/stage-dmd-step-250 \
        --text-encoder /root/models/MiniMax-H3 \
        --prompt "..." --size 1344x768 --duration 5 --steps 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

# 必须在 import torch 之前：低显存档是「权重进进出出」的负载，
# 不开 expandable_segments 时分配器碎片会越攒越多，跑到第 N 步突然报「差 80 MiB」。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
VDN_ROOT = HERE / "vdn"

FPS = 24
# 画布上下限（像素）。下限防止「64×64」这种把 VAE 跑成噪声的请求；
# 上限是官方训练画布的两倍面积，再大 VAE 解码会爆。
MIN_SIDE, MAX_SIDE = 256, 1536
# 帧数：官方训练下限与上限（345 帧 = 14.4 s 是 8nfe.yaml 的默认值）
MIN_FRAMES, MAX_FRAMES = 124, 345


def write_status(path, **kw):
    """原子写：半截 JSON 会让轮询端读到脏数据。"""
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**kw, "updated": time.time()}, ensure_ascii=False), "utf-8")
    tmp.replace(p)


class Ticker(threading.Thread):
    """按时间把进度从 a 推到 b —— 采样循环没有回调，只能靠时间估。"""

    def __init__(self, status, a, b, seconds, message):
        super().__init__(daemon=True)
        self.status, self.a, self.b = status, a, b
        self.seconds, self.message = max(1.0, seconds), message
        self._stop = threading.Event()
        self.t0 = time.time()

    def run(self):
        while not self._stop.wait(1.0):
            t = (time.time() - self.t0) / self.seconds
            p = self.a + (self.b - self.a) * min(1.0, t)
            # 到 95% 就停住：估时不准时，进度条不该先满再往回跳
            if p >= self.b:
                p = self.b - 0.01
            try:
                write_status(self.status, status="processing", progress=round(p, 3),
                             message=self.message)
            except OSError:
                pass

    def stop(self):
        self._stop.set()


def align_frames(n: int) -> int:
    """向上取到最近的 `17n + 5`：VDN 的 latent 时间轴按这个步长切。"""
    n = max(MIN_FRAMES, min(MAX_FRAMES, int(n)))
    return n + (5 - n) % 17


def frames_for(duration: float) -> int:
    return align_frames(int(round(max(0.5, float(duration)) * FPS)))


def latent_canvas(size: str) -> tuple[int, int]:
    """`WxH` 像素 → `(LATENT_H, LATENT_W)`。

    16 倍空间 VAE 是硬约束：给 830x470 会算出 29.75，取整成 29 之后
    **真实出片是 464 而不是 470，且全程不报错**。所以这里显式对齐到 16 的倍数，
    并把对齐后的真实像素回报给 status。

    返回顺序是 (H, W)，与 `render.LATENT_H, render.LATENT_W` 一致 —— 别写反。
    """
    try:
        w, h = [float(x) for x in str(size).lower().replace("*", "x").split("x")]
        if w <= 0 or h <= 0:
            raise ValueError
    except Exception:  # noqa: BLE001
        w, h = 1344, 768

    def snap(v: float) -> int:
        v = max(MIN_SIDE, min(MAX_SIDE, int(v)))
        return int(v // 16 + 0.5) * 16

    return snap(h) // 16, snap(w) // 16


def prompt_cache(prompt: str, cache_dir: Path, images: list[tuple[str, Path]] | None = None) -> Path:
    """同 prompt 复用编码结果。

    编码一次要搬 15.69 GB 权重的前向，重复跑太贵 —— 但**缓存键必须带上图的
    内容哈希**。只按 prompt 命名会有个很难发现的后果：先跑一条文生视频，
    再拿同一个 prompt 加首帧跑 i2va，会命中那份**没有 condition_latents** 的缓存，
    于是图被静默丢掉、出片「能跑但根本没参考你那张图」，日志里一切正常。

    `images` 是 `[(anchor, path), …]`，anchor 是 `first` / `last` / `ref`。
    """
    h = hashlib.sha1(prompt.encode("utf-8"))
    for anchor, path in images or []:
        h.update(b"\x00" + anchor.encode("utf-8") + b"\x00")
        try:
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        except OSError as e:
            raise RuntimeError(f"读不了参考图 {path}：{e}") from e
    key = h.hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{key}.pt"


def find_text_encoder(model_root: Path, explicit: str | None) -> Path | None:
    """`processor/` + `text_encoder/` 同时在的目录才算。"""
    if explicit:
        p = Path(explicit)
        return p if p.is_dir() else None
    for cand in (model_root.parent / "MiniMax-H3", model_root.parent / "text_encoder_hub",
                 model_root.parent, model_root):
        if (cand / "processor").is_dir() and (cand / "text_encoder").is_dir():
            return cand
    return None


NVFP4_MIN_BYTES = int(14.0e9)   # 与 model-server.py:VDN_NVFP4_MIN_BYTES 同口径


def find_nvfp4(encoder_root: Path) -> str:
    """在编码器根目录里找 NVFP4 单文件。

    两种落盘路径都认（新下载器剥掉了仓库里的 `text_encoders/` 这层，旧的多一层）。
    判据是**字节数**而不是文件名 —— 换量化版本时名字会变，
    但「15 GB 级的单文件」不会。
    """
    for cand in (encoder_root / "text_encoder", encoder_root / "text_encoder" / "text_encoders"):
        if not cand.is_dir():
            continue
        best, best_n = "", 0
        for f in cand.glob("*.safetensors"):
            try:
                n = f.stat().st_size
            except OSError:
                continue
            if n > NVFP4_MIN_BYTES and n > best_n:
                best, best_n = str(f), n
        if best:
            return best
    return ""


def keyframe_request(images: list[str], last_frame: str | None) -> dict:
    """把「服务端发来的图」折成一次关键帧请求。返回 `{kind, first, last, refs}`。

    服务端的载荷是通用的（`--image` 可重复 + `--last-frame`），各后端自己解释。
    VDN 的规则只有三条，**写在这里而不是散在分支里**：

      · 给了尾帧 → fl2va，`image[0]` 当首帧，多余的图忽略并告警；
      · 只有一张图 → i2va；
      · 两张及以上且没有尾帧 → ref2va（每张按自己的比例进 `<Picture i>`）。

    这三条都有对应的上游模式；猜错模式的代价不是报错，而是
    `generate_latents` 按另一种打包布局跑，出片「像那么回事但不对劲」。
    """
    imgs = [p for p in images if p]
    if last_frame:
        if len(imgs) > 1:
            print(f"[vdn] 尾帧已给，忽略多余的 {len(imgs) - 1} 张参考图", file=sys.stderr, flush=True)
        return {"kind": "fl2va" if imgs else "l2va",
                "first": imgs[0] if imgs else None,
                "last": last_frame, "refs": []}
    if len(imgs) == 1:
        return {"kind": "i2va", "first": imgs[0], "last": None, "refs": []}
    if len(imgs) >= 2:
        return {"kind": "ref2va", "first": None, "last": None, "refs": imgs}
    return {"kind": "t2va", "first": None, "last": None, "refs": []}


def encode_prompt(prompt: str, dest: Path, encoder_root: Path, device: str, log,
                  keyframes: dict | None = None, vae_root: Path | None = None) -> None:
    """独立子进程编码：编码器退出即释放，渲染进程才拿得到显存。

    **不要**为了「省一次进程启动」把它并进本进程 —— 那正是
    「12 GB 卡加载完编码器就没地方放主干」的来源。

    两条路径，按有没有 NVFP4 单文件分流：

      · NVFP4（15.69 GB）→ `encode_nvfp4.py`：逐层反量化 → 前向 → 丢回 meta，
        峰值只多一层的 bf16（约 1 GB）。**这是 32 GB 内存能跑的那条。**
        带图时多实化 1.19 GB 的视觉塔（文件里原样 BF16）。
      · bf16（62 GB）→ 官方 `encode_prompt.py` / `encode_keyframes.py`：
        一次性 from_pretrained 再 `.to(device)`。峰值 62 GB，
        32 GB 机器上会被 OOM killer 直接杀掉（进程消失、日志空白）。

    两条路径的输出格式完全相同（prompt / prompt_embeds / text_token_tags，
    带图时再加 keyframe_anchors / condition_latents / height / width），
    下游 `load_prompt()` 不需要知道用的是哪条。
    """
    keyframes = keyframes or {"kind": "t2va", "first": None, "last": None, "refs": []}
    has_img = bool(keyframes["first"] or keyframes["last"] or keyframes["refs"])

    nv = find_nvfp4(encoder_root)
    if nv:
        script = Path(__file__).resolve().parent / "encode_nvfp4.py"
        if not script.is_file():
            raise RuntimeError(f"找不到 NVFP4 编码入口 {script}")
        cmd = [
            sys.executable, str(script),
            "--prompt", prompt,
            "--out", str(dest),
            "--model-root", str(encoder_root),
            "--nvfp4", nv,
            "--device", device,
        ]
        if keyframes["first"]:
            cmd += ["--first", str(keyframes["first"])]
        if keyframes["last"]:
            cmd += ["--last", str(keyframes["last"])]
        if keyframes["refs"]:
            cmd += ["--refs", *[str(p) for p in keyframes["refs"]]]
        if has_img and vae_root:
            cmd += ["--vae-root", str(vae_root)]
        log(f"文本编码（NVFP4 逐层反量化 · {keyframes['kind']}）：{Path(nv).name}")
        cwd = str(Path(__file__).resolve().parent)
    else:
        # bf16 路线：纯文生视频走 encode_prompt.py，带图走 encode_keyframes.py。
        # 两者参数名不同（下划线 vs 连字符），所以分开拼 —— 混用会 unrecognized arguments。
        if has_img:
            script = VDN_ROOT / "src" / "inference" / "encode_keyframes.py"
            if not script.is_file():
                raise RuntimeError(f"找不到关键帧编码入口 {script}（deploy/vdn 不完整？）")
            cmd = [sys.executable, str(script),
                   "--prompt", prompt, "--out", str(dest),
                   "--model_root", str(encoder_root), "--device", device]
            if keyframes["first"]:
                cmd += ["--first", str(keyframes["first"])]
            if keyframes["last"]:
                cmd += ["--last", str(keyframes["last"])]
            if keyframes["refs"]:
                cmd += ["--refs", *[str(p) for p in keyframes["refs"]]]
            if vae_root:
                cmd += ["--vae_root", str(vae_root)]
        else:
            script = VDN_ROOT / "src" / "inference" / "encode_prompt.py"
            if not script.is_file():
                raise RuntimeError(f"找不到文本编码入口 {script}（deploy/vdn 不完整？）")
            cmd = [
                sys.executable, str(script),
                "--prompt", prompt,
                "--out", str(dest),
                "--model_root", str(encoder_root),
                "--device", device,
            ]
        log(f"文本编码（bf16，独立进程 · 峰值约 62 GB · {keyframes['kind']}）：{encoder_root}")
        cwd = str(VDN_ROOT)   # 子进程要能 `from src.xxx import`

    env = dict(os.environ)
    proc = subprocess.run(cmd, cwd=cwd, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not dest.is_file():
        tail = (proc.stderr or proc.stdout or "")[-1200:]
        raise RuntimeError(f"文本编码失败（rc={proc.returncode}）：{tail}")
    # 上游的告警是「提示词首行没写模式说明」这类**有用但不阻断**的话，
    # 吞掉就等于让人永远不知道条件强度被削弱了
    for line in (proc.stderr or "").splitlines():
        if line.startswith("warning:"):
            log(line)


def _mem_available_gb() -> float:
    """当前**可用**内存（GB）。不是总量 —— 总量在别的进程吃过之后没有意义。"""
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    return 0.0


def dir_bytes(path: Path, pattern: str = "*.safetensors") -> float:
    """目录里权重文件的字节数和（GB）。

    用文件大小而不是「解析头部累加张量字节」：两者差的是几十 KB 的头，
    而这个数只用来和「显存 / 内存够不够」比一个量级，不值得为它多读一遍索引。
    """
    total = 0
    try:
        for p in Path(path).glob(pattern):
            if p.is_file():
                total += p.stat().st_size
    except OSError:
        pass
    return total / 1e9


def decide_offload(requested: str, vram_free_gb: float, ram_free_gb: float,
                   width: int, height: int, seconds: float, gpu_name: str,
                   log, model_root: Path | None = None,
                   block_gb: float | None = None) -> dict:
    """决定主干怎么上卡。返回 {mode, resident, prefetch, pinGB, plan, reason}。

    **判据一律来自 `exec_plan.plan()`，这里不自己算。**
    常驻块数在三个地方要一致：界面（`system.ts:residencyFor`）、
    规划器（`exec_plan.plan`）、真正跑起来的 worker。前两个已有
    `_ref_align_check.cjs` 逐项比对（12 组 TS↔Python 全过）；
    如果 worker 这边再写一套启发式，就成了第三套 ——
    界面上写「8 块常驻」，跑起来实际 5 块，速度对不上预估，还没人知道为什么。

    `block_gb` 是**单块体积**，默认取 `exec_plan.BLOCK_GB`（1.326 = bf16 主干的实测口径，
    66.28 GB / 50）。**不要**用 0.667 —— 那假设了不存在的 int8 主干，
    按它算常驻块数会多报一倍，第一次前向就 OOM。
    没给 `block_gb` 但有 `model_root` 时，按目录总字节 / 50 估算（偏保守）。

    mode:
      none  —— 整卡常驻（主干 + 激活 + 固定开销放得下）。最快。
      block —— 显存放不下但内存放得下：按块换入换出，权重全在内存。
      disk  —— 内存也放不住，超出 pin 上限的部分从 safetensors 现读。
    """
    import exec_plan

    if block_gb is None and model_root is not None:
        raw = dir_bytes(Path(model_root) / "transformer")
        if raw > 0:
            # 含头部与 refiner，比纯 block 均值略高 —— 宁保守
            block_gb = raw / exec_plan.TOTAL_BLOCKS

    ep = exec_plan.plan(
        vram_free_gb=vram_free_gb, ram_free_gb=ram_free_gb,
        width=width, height=height, seconds=seconds,
        arch=exec_plan.arch_of(gpu_name), windows=(os.name == "nt"),
        block_gb=block_gb or exec_plan.BLOCK_GB,
    )
    total = int(ep["blocks"]["total"])
    resident = int(ep["blocks"]["resident"])
    slots = int(ep["transferSlots"])
    main_gb = float(ep["mainGB"])
    full_need = main_gb + float(ep["activationGB"]) + exec_plan.FIXED_VRAM_GB
    budget = float(ep["budget"]["vramBudgetGB"])

    if requested and requested != "auto":
        mode = requested
    elif full_need <= budget:
        mode = "none"
    elif ep["diskStream"]:
        mode = "disk"
    else:
        mode = "block"

    # 槽位总数 = 常驻 + 预取。plan() 给的 resident 已经把显存预算吃满，
    # 所以预取槽要从里面分，不是额外加 —— 否则 (resident + slots) × 单块体积
    # 会超出规划器算出来的可用量，撞 OOM 的位置在采样第 3 步。
    #
    # 而且**至少留 1 块常驻**：只有 1 块的空间时，把它分给预取就一个常驻槽都没了，
    # 每个块都要临时分配，等于放弃复用。
    prefetch = min(slots, max(0, resident - 1)) if mode != "none" else 0
    # **不要** max(1, …)：规划器算出 0 块就是「一块都放不下」，
    # 硬塞一块会在第一次前向就 OOM，而且报错点是 `Loading pipeline components`，
    # 看不出是「显存本就不够」。0 要原样传上去，由调用方拒绝这一档。
    resident_keep = max(0, resident - prefetch)

    if mode == "none":
        reason = f"主干 {main_gb:.1f} GB + 激活 {ep['activationGB']:.1f} GB ≤ 显存预算 {budget:.1f} GB，整卡常驻"
    elif mode == "block":
        reason = (f"显存放不下整卡（需 {full_need:.1f} GB / 有 {budget:.1f} GB）："
                  f"{resident_keep} 块常驻 + {prefetch} 槽预取，权重全在内存")
    else:
        reason = (f"显存 {budget:.1f} GB 放不下 {main_gb:.1f} GB，内存也留不住全部："
                  f"只 pin {ep['pinnedGB']:.1f} GB，其余每步从磁盘重读")

    for n in ep["notes"]:
        log(f"规划提示：{n}")

    return {
        "mode": mode,
        "resident": 0 if mode == "none" else resident_keep,
        "prefetch": prefetch,
        "pinGB": float(ep["pinnedGB"]) if mode == "disk" else None,
        "plan": ep,
        "reason": reason,
    }


class BlockLoader:
    """从 `h3-base/transformer/` 的分片里按块取权重。

    `prefixes[i]` 是第 i 块在 state_dict 里的名字前缀（`transformer_blocks.3.`
    或 `token_refiner.refiner_blocks.1.`），由接管后的 `streamer.groups` 生成 ——
    两边必须同源，所以这里不接受调用方手写的映射表。
    """

    def __init__(self, transformer_dir: Path, prefixes: list[str], log) -> None:
        from safetensors import safe_open
        self.dir = Path(transformer_dir)
        self.prefixes = prefixes
        self.st = None                      # takeover 后回填，用来问「这块有哪些张量」
        self.reads = 0

        files = sorted(self.dir.glob("*.safetensors"))
        if not files:
            raise RuntimeError(
                f"{self.dir} 里没有 .safetensors 分片 —— 磁盘后备模式要求 diffusers 格式"
                "（`diffusion_pytorch_model-0000X-of-000YY.safetensors`）。"
            )
        # 长开 handle：safetensors 的 safe_open 是 mmap，不占 RSS，
        # 但每次重开会重新解析头部。50 块 × 8 步 = 400 次，值得留下。
        self._handles = {}
        self.index: dict[str, str] = {}
        for f in files:
            h = safe_open(str(f), framework="pt")
            self._handles[str(f)] = h
            for k in h.keys():
                self.index[k] = str(f)
        log(f"分片索引 {len(files)} 个文件 / {len(self.index)} 个张量")

    def __call__(self, i: int) -> dict:
        if self.st is None:
            raise RuntimeError("BlockLoader 还没绑定 streamer：不能在 takeover 之前读块")
        prefix = self.prefixes[i]
        shapes = self.st._meta[i]["shapes"]
        out: dict = {}
        by_file: dict[str, list[str]] = {}
        missing = []
        for rel in shapes:
            f = self.index.get(prefix + rel)
            if f is None:
                missing.append(prefix + rel)
                continue
            by_file.setdefault(f, []).append(rel)
        if missing:
            sample = list(self.index)[:3]
            raise RuntimeError(
                f"第 {i} 块有 {len(missing)} 个张量在分片里找不到，例如 {missing[:2]}。"
                f"分片里实际的名字样例如 {sample} —— 前缀对不上（ComfyUI 风格会带 "
                "`model.diffusion_model.`）。"
            )
        for f, rels in by_file.items():
            h = self._handles[f]
            for rel in rels:
                out[rel] = h.get_tensor(prefix + rel)
        self.reads += 1
        return out

    def close(self) -> None:
        self._handles.clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=3911)
    ap.add_argument("--model", required=True, help="h3-base 目录（transformer/ vae/ audio_vae/）")
    ap.add_argument("--checkpoint", default="", help="stage-dmd-step-250 蒸馏 adapter 目录")
    ap.add_argument("--text-encoder", default="", help="含 processor/ + text_encoder/ 的目录")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--size", default="1344x768")
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=0, help="0 = 用蒸馏档的 8 步")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    # 首帧 / 尾帧 / 参考图：载荷与其它 worker 相同（`--image` 可重复 + `--last-frame`），
    # 语义由 `keyframe_request()` 折成 i2va / fl2va / ref2va / t2va。
    ap.add_argument("--image", action="append", default=[],
                    help="参考图 / 首帧，可重复（顺序即 <Picture i> 的编号）")
    ap.add_argument("--last-frame", default=None, help="尾帧图路径")
    ap.add_argument("--backend", default="")
    ap.add_argument("--variant", default="auto")
    ap.add_argument("--offload", default="auto",
                    help="auto|none|block|disk —— 主干怎么上卡。auto 按显存/内存自动选："
                         "显存放得下整卡常驻，放不下但内存够就分块全 pin，"
                         "连内存都不够就只 pin 一部分、其余从磁盘按块读")
    ap.add_argument("--resident", type=int, default=0,
                    help="同时常驻的最大块数，0 = 按空闲显存自动（留 2.5 GB 给激活）")
    args = ap.parse_args()

    status = Path(args.status)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{args.job}.mp4"

    def log(msg: str) -> None:
        print(f"[vdn] {msg}", file=sys.stderr, flush=True)

    tick = None
    try:
        write_status(status, status="processing", progress=0.01, message="检查权重")

        model_root = Path(args.model)
        if not (model_root / "transformer").is_dir():
            raise RuntimeError(
                f"{model_root} 里没有 transformer/ —— 这不是 h3-base。"
                "VDN-H3 要 `h3-base/`（transformer + vae + audio_vae），"
                "不是 HyperFlow 的 `fl2va_int8_convrot/`。"
            )
        encoder_root = find_text_encoder(model_root, args.text_encoder or None)
        latent_h, latent_w = latent_canvas(args.size)
        frames = frames_for(args.duration)
        steps = args.steps if args.steps > 0 else 8
        prompt = (args.prompt or "").strip()
        if not prompt:
            raise RuntimeError("prompt 为空：VDN-H3 没有无条件生成模式")

        write_status(
            status, status="processing", progress=0.03,
            message=(f"画布 {latent_w * 16}×{latent_h * 16} / {frames} 帧 "
                     f"({frames / FPS:.2f}s) / {steps} 步"
                     + (f" / 蒸馏 {Path(args.checkpoint).name}" if args.checkpoint else " / dense 基线")),
        )

        # 文本编码：没有编码器就明确报错，不去猜、不降级
        kfreq = keyframe_request(args.image, args.last_frame)
        kf_pairs: list[tuple[str, Path]] = []
        if kfreq["first"]:
            kf_pairs.append(("first", Path(kfreq["first"])))
        if kfreq["last"]:
            kf_pairs.append(("last", Path(kfreq["last"])))
        kf_pairs += [("ref", Path(p)) for p in kfreq["refs"]]
        # 缓存键必须带图的内容哈希：否则「同 prompt 先跑 t2va、再加首帧跑 i2va」
        # 会命中那份没有 condition_latents 的缓存，图被静默丢掉
        cond = prompt_cache(prompt, out_dir / "_prompts", kf_pairs)
        if not cond.is_file():
            if encoder_root is None:
                raise RuntimeError(
                    "没有文本编码器。VDN-H3 的编码器是 Qwen3VL"
                    "（NVFP4 15.7 GB，或 bf16 约 60 GB），"
                    "需要一个含 processor/ 与 text_encoder/ 的目录；"
                    "用 --text-encoder 指过去，或把它放在 h3-base 的同级目录 MiniMax-H3/。"
                )
            encode_prompt(prompt, cond, encoder_root, args.device, log,
                          keyframes=kfreq, vae_root=model_root)
            if kfreq["kind"] != "t2va":
                log(f"条件模式 {kfreq['kind']}：首帧 {bool(kfreq['first'])} / "
                    f"尾帧 {bool(kfreq['last'])} / 参考图 {len(kfreq['refs'])}")
        else:
            log(f"复用编码缓存 {cond.name}（{kfreq['kind']}）")

        write_status(status, status="processing", progress=0.10, message="加载主干（这一步最久）")

        import torch  # 延迟到 env 设好之后

        sys.path.insert(0, str(VDN_ROOT))
        from src.config.inference import (BehaviorConfig, Fp8Config, InferenceConfig,
                                          InferenceKernels, PrecisionConfig, RenderConfig)
        from src.inference.render import decode_and_save, generate_latents
        from src.inference.utils.assemble import build_inference_model
        from src.inference.utils.prompt_cache import load_prompt
        import src.inference.render as render_mod

        sys.path.insert(0, str(HERE))
        import block_stream as yj_stream

        # 画布：覆盖模块全局量才是真正生效的地方（配置里没有 width/height 字段）
        render_mod.LATENT_H, render_mod.LATENT_W = latent_h, latent_w

        cfg = InferenceConfig(
            checkpoint=str(args.checkpoint) or None,
            base_source=str(model_root),
            render=RenderConfig(
                prompt_file=str(cond),
                out=str(dest),
                num_frames=frames,
                num_steps=steps,
                warmup_steps=0,
                seed=args.seed or 0,
                device=args.device,
            ),
            # `inference_kernels` 是「要不要用 inductor 融合的那一套特化内核」
            # （rung 0 vs rung 1），**不是**「要不要 Triton」——
            # 线性分支的 temporal-conv 只有 Triton 实现，没有 eager 后备，
            # 所以无论这里开不开，triton 都是必需依赖。
            # 默认走 rung 0：首跑不必为未知形状等一次编译，
            # `--variant tuned` 打开 rung 1（快，但要编译）。
            kernels=InferenceKernels(inference_kernels=args.variant == "tuned"),
            precision=PrecisionConfig(dtype="bfloat16", fp8=Fp8Config(enabled=False)),
            behavior=BehaviorConfig(),
        )

        # ---- 上卡策略：必须在装配**之前**定
        #
        # `build_inference_model` 一执行就把主干读进内存。等装完再看
        # 「内存够不够」已经晚了 —— 16 GB 机器在那之前就被 OOM 杀了，
        # 而且报错点在 torch.load 里，看不出是「策略没提前定」。
        try:
            free_gb = torch.cuda.mem_get_info(args.device)[0] / 2**30
            vram_gb = torch.cuda.get_device_properties(args.device).total_memory / 2**30
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"拿不到 {args.device} 的显存信息：{e}") from e
        ram_gb = _mem_available_gb() or 16.0
        gpu_name = torch.cuda.get_device_name(args.device)
        plan = decide_offload(args.offload, free_gb, ram_gb,
                              latent_w * 16, latent_h * 16, frames / FPS, gpu_name, log,
                              model_root=model_root)
        log(f"显卡 {gpu_name} · 空闲显存 {free_gb:.1f} GB · 可用内存 {ram_gb:.1f} GB")
        log(f"策略 {plan['mode']}：{plan['reason']}")
        write_status(status, status="processing", progress=0.10,
                     message=f"加载主干 · {plan['reason']}")

        build_dev = "cpu" if plan["mode"] != "none" else args.device
        t0 = time.time()
        model = build_inference_model(cfg, build_dev, log=False)
        loaded = time.time() - t0
        log(f"主干就绪 {loaded:.0f}s（装配在 {build_dev}）")

        # ---- 用**实测**单块体积复核常驻块数
        #
        # `exec_plan.BLOCK_GB`（1.326）是按 h3-base bf16 算的；如果哪天换成
        # int8 / fp8 主干，单块会变成一半 —— 按旧值算就会**少报**常驻块数，
        # 白白浪费显存（不 OOM 但慢）。所以装配后一律拿实际字节复核一次。
        # 反向也要防：块变大时按旧值算会多报，第一次前向就 OOM。
        probe = yj_stream.BlockStreamer(model.transformer, device=args.device, verbose=False)
        struct = probe.plan()
        actual_block = max((g["blockGB"] for g in struct["groups"]), default=0.0)
        log(f"实测结构：{struct['blocks']} 块 / 单块 {actual_block:.3f} GB / "
            f"合计 {struct['totalGB']:.1f} GB")
        if actual_block > 0 and abs(actual_block - float(plan["plan"]["blockGB"])) > 0.05:
            log(f"单块体积与规划假设 {plan['plan']['blockGB']:.3f} GB 不符，按实测重算")
            plan = decide_offload(args.offload, free_gb, ram_gb,
                                  latent_w * 16, latent_h * 16, frames / FPS, gpu_name,
                                  log, block_gb=actual_block)
            log(f"重算后 {plan['mode']}：{plan['reason']}")
            if plan["mode"] == "none" and build_dev != args.device:
                # 实测发现其实放得下：装配时为了保险放在 CPU，现在整卡搬上去
                model.transformer.to(args.device)
                torch.cuda.empty_cache()
                log(f"整卡常驻（实测后改为 none）· {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

        # ---- 分块接管
        streamer = None
        loader = None
        if plan["mode"] != "none":
            if args.resident > 0:
                plan["resident"] = args.resident
            if plan["resident"] <= 0:
                raise RuntimeError(
                    f"显存不够：规划器算出 0 块常驻"
                    f"（主干单块 {plan['plan']['blockGB']:.3f} GB + "
                    f"激活 {plan['plan']['activationGB']:.1f} GB "
                    f"放不进 {plan['plan']['budget']['vramBudgetGB']:.1f} GB 预算）。"
                    "这一档请改用 Wan2.2，或者把分辨率/时长降下来再来。"
                )
            groups = yj_stream.discover_blocks(model.transformer)
            prefixes: list[str] = []
            for attr, blocks in groups:
                for bi in range(len(blocks)):
                    prefixes.append(f"{attr}.{bi}.")
            if not prefixes:
                raise RuntimeError(
                    "主干里没找到可识别的 block 栈（transformer_blocks / refiner_blocks），"
                    "无法分块 —— 拒绝退回整卡，那在这张卡上必定 OOM。"
                )
            if plan["mode"] == "disk":
                loader = BlockLoader(model_root / "transformer", prefixes, log)
            streamer = yj_stream.attach(
                model.transformer, args.device,
                resident=plan["resident"],
                prefetch=plan["prefetch"],
                pin_budget_gb=plan["pinGB"], move_head=True,
                block_loader=loader, verbose=True,
            )
            if streamer is None:
                raise RuntimeError("分块接管失败 —— 拒绝退回整卡，那在这张卡上必定 OOM。")
            if loader is not None:
                loader.st = streamer
            log(f"分块统计 {streamer.stats()}")
            write_status(status, status="processing", progress=0.55,
                         message=f"主干就绪（{plan['mode']} · {streamer.resident} 块常驻）"
                                 f"· 开始采样")
        else:
            peak_load = torch.cuda.memory_allocated() / 2**30
            write_status(
                status, status="processing", progress=0.55,
                message=f"主干就绪（{loaded:.0f}s · 占用 {peak_load:.1f} GiB）· 开始采样",
            )

        prompt_embeds, text_token_tags, conditions = load_prompt(str(cond), args.device)

        # 采样没有回调：按「帧数 × 步数」给一个估算窗，只影响进度条
        tick = Ticker(status, 0.56, 0.90, max(60.0, frames / FPS * steps * 6.0),
                      f"采样 {steps} 步 / {frames} 帧 / {latent_w * 16}×{latent_h * 16}")
        tick.start()
        step_seconds: list[float] = []
        latents, audio_latents = generate_latents(
            model.transformer, prompt_embeds, text_token_tags,
            frames, steps, args.seed or 0, args.device,
            step_seconds=step_seconds, conditions=conditions,
        )
        tick.stop()
        tick = None

        denoise = sum(step_seconds) if step_seconds else 0.0
        per_step = denoise / len(step_seconds) if step_seconds else 0.0
        log(f"采样完成 {denoise:.0f}s（{per_step:.1f}s/步）")

        block_info = ""
        if streamer is not None:
            # 解码要把 VAE 搬上卡，而槽位还占着显存 —— 必须先摘掉分块。
            # 8 GB 卡上（4 块 × 1.33 GB + 激活）之后只剩几百 MB，
            # 不摘就是 decode 阶段 OOM，前面一分钟全白跑。
            s = streamer.stats()
            block_info = (f" / {plan['mode']} {s['blocks']} 块·常驻 {s['resident']}"
                          f"·搬运 {s['movedGB']:.1f} GB")
            log(f"摘分块：{s}")
            streamer.detach()
            if loader is not None:
                loader.close()
            streamer, loader = None, None
            torch.cuda.empty_cache()

        write_status(status, status="processing", progress=0.92, message="解码 + 封装 mp4")
        decode_and_save(latents, audio_latents, model.vae, model.audio_vae, str(dest), args.device)
        if not dest.is_file():
            raise RuntimeError("生成结束但没有产物文件")

        peak = torch.cuda.max_memory_allocated() / 2**30
        size_mb = round(dest.stat().st_size / 1048576, 2)
        write_status(
            status, status="succeeded", progress=1.0,
            url=f"http://127.0.0.1:{args.port}/files/{dest.name}",
            message=(f"完成（{size_mb} MB / {latent_w * 16}x{latent_h * 16} / "
                     f"{frames / FPS:.2f}s / {steps} 步 / 加载 {loaded:.0f}s / "
                     f"采样 {denoise:.0f}s（{per_step:.1f}s/步）/ 峰值 {peak:.1f} GiB"
                     f"{block_info}）"),
        )
    except Exception as e:  # noqa: BLE001
        if tick is not None:
            try:
                tick.stop()
            except Exception:  # noqa: BLE001
                pass
        traceback.print_exc()
        write_status(status, status="failed", progress=1.0,
                     message=f"{type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
