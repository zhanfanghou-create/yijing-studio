"""NVFP4（ComfyUI 原生量化）权重反量化。

为什么需要这个模块
==================

VDN-H3 的文本编码器（Qwen3-VL-32B）有两份可选权重：

  · bf16 版（`MiniMaxAI/MiniMax-H3` 的 `text_encoder/`）：14 个分片共约 68 GB。
    加载要 62 GB 常驻内存 —— 32 GB 内存的机器直接跑不了。
  · NVFP4 版（`t8star/Vdn-Minimax-H3-Comfy`）：单文件 15.69 GB，只含前 50 层
    （H3 只需要 `hidden_states[50]`，正好是第 50 层输出）。

我们要的是第二份。但它不是标准的 HF 检查点，而是 ComfyUI 的量化容器，
一份文件里混了五种张量、三套布局：

  `weight`            U8 [OUT, IN/2]       两个 4-bit 码塞进一个字节
  `weight_scale`      F8_E4M3 [OUT, IN/16] 每 16 个 in 一个 block scale，
                                           **按 cuBLAS `to_blocked` 重排过**
  `weight_scale_2`    F32 []               每张量一个全局 scale
  `pre_quant_scale`   BF16 [IN]            AWQ 的激活预缩放（只有部分层有）
  `comfy_quant`       U8 [55]              元信息；二进制，未解析（用不上）

反量化公式（已用上游 bf16 权重逐层验证，端到端 relRMS 0.077–0.10）：

    W[i, j] = LUT[code(i, j)] * block_scale[i, j // 16] * scale_2

**`pre_quant_scale` 不乘进权重。** 它是激活侧的缩放，前向时对输入乘：

    y = W @ (x * pre_quant_scale)          # 有该张量的层
    y = W @ x                              # 没有该张量的层

后者（q/k/v/gate/up，输入都是 hidden 5120 维）的通道缩放被折进了
`input_layernorm` / `post_attention_layernorm` 的 gamma —— 实测
`ln_nv / ln_bf` 与「权重反量化后的通道偏差」比值中位数是 1.008 / 1.010。
因为 `LayerNorm(x, γ·r) = LayerNorm(x, γ)·r`，而权重恰好是 `W/r`，
两者相乘正好还原。**所以不需要 bf16 权重，用 NV 自带的 norm 即可。**

打包方向：`byte = (code[2k] << 4) | code[2k+1]`，即**偶数下标在高 nibble**。
这个方向是靠数据判定出来的，不是猜的 —— 反过来 relRMS 从 0.35 变 1.29。
"""

from __future__ import annotations

import json
import os
import struct
from typing import Any

import torch

# FP4 E2M1 的 16 个可表示值（bit3 = 符号，bit2..1 = 指数 bias=1，bit0 = 尾数）。
# 索引用的是原始 4-bit 编码，所以负数在 8..15。
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)

GROUP = 16          # 一个 block scale 管多少个 in
TILE_ROWS = 128     # to_blocked 的行块
TILE_COLS = 4       # to_blocked 的列块


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def to_blocked(m: torch.Tensor, flatten: bool = False) -> torch.Tensor:
    """ComfyUI `comfy/float.py:to_blocked` 的同实现（只用于自检与再量化）。

    cuBLAS 的 block-scale 布局：
    https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout

    `flatten=True` 时返回 1D（ComfyUI 的默认），否则返回 (padded_rows, padded_cols)。
    两者字节顺序相同，只是形状不同 —— 存档时再 reshape 回 [OUT, IN/16]。
    """
    rows, cols = m.shape
    n_rb, n_cb = _ceil_div(rows, TILE_ROWS), _ceil_div(cols, TILE_COLS)
    pr, pc = n_rb * TILE_ROWS, n_cb * TILE_COLS
    p = m
    if (rows, cols) != (pr, pc):
        p = torch.zeros((pr, pc), dtype=m.dtype, device=m.device)
        p[:rows, :cols] = m
    blocks = p.view(n_rb, TILE_ROWS, n_cb, TILE_COLS).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    if flatten:
        return rearranged.flatten()
    return rearranged.reshape(pr, pc)


def from_blocked(blocked: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """`to_blocked` 的逆变换，还原成普通的 [rows, cols] 行优先布局。

    没有现成实现可抄，是照着 forward 的四个步骤倒推的：

        blocks = padded.view(nR, 128, nC, 4).permute(0, 2, 1, 3)   # (nR, nC, 128, 4)
        rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)

    reshape 到 (nR*nC, 4, 32, 4) 时组内索引是 `a*128 + b*4 + c`；而目标
    (nR, nC, 128, 4) 的组内索引是 `i*4 + j`，其中 `i = a*32 + b, j = c`。
    两者恰好相等（`(a*32+b)*4 + c == a*128 + b*4 + c`），所以 transpose 之后
    直接 reshape 就行，不需要再显式重排。
    """
    n_rb, n_cb = _ceil_div(rows, TILE_ROWS), _ceil_div(cols, TILE_COLS)
    pr, pc = n_rb * TILE_ROWS, n_cb * TILE_COLS
    x = blocked.reshape(pr, pc).reshape(n_rb * n_cb, 32, 16)
    x = x.reshape(n_rb * n_cb, 32, 4, 4).transpose(1, 2)      # (g, a=4, b=32, c=4)
    x = x.reshape(n_rb, n_cb, TILE_ROWS, TILE_COLS)            # (nR, nC, 128, 4)
    x = x.permute(0, 2, 1, 3)                                  # (nR, 128, nC, 4)
    return x.reshape(pr, pc)[:rows, :cols]


def unpack_codes(q: torch.Tensor) -> torch.Tensor:
    """把 U8 [OUT, IN/2] 拆成 [OUT, IN] 的 4-bit 码。

    高 nibble 是偶数下标 —— 这个方向不是从文档抄的，是用上游 bf16 权重判定：
    反过来 `relRMS` 从 0.35 跳到 1.29，`cos` 从 0.945 掉到 0.002。
    """
    hi = ((q >> 4) & 0x0F).long()
    lo = (q & 0x0F).long()
    out = torch.empty(q.shape[0], q.shape[1] * 2, dtype=torch.long, device=q.device)
    out[:, 0::2] = hi
    out[:, 1::2] = lo
    return out


def dequant_nvfp4(
    q: torch.Tensor,
    block_scale: torch.Tensor,
    scale_2: float | torch.Tensor,
    rows: int,
    cols: int,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """NVFP4 反量化。`block_scale` 传**文件里的原始布局**（未还原的）。"""
    codes = unpack_codes(q)
    bs = from_blocked(block_scale.float(), rows, cols // GROUP)
    w = FP4_LUT.to(torch.float32)[codes]                       # (rows, cols)
    w = w * bs.repeat_interleave(GROUP, dim=1)
    s2 = float(scale_2) if isinstance(scale_2, torch.Tensor) else float(scale_2)
    w = w * s2
    return w.to(out_dtype)


def dequant_int8(w_int8: torch.Tensor, scale: torch.Tensor,
                 out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """int8 per-row 量化（`embed_tokens` 用的就是这套）。`scale` 形状 [OUT, 1]。"""
    return (w_int8.float() * scale.float().reshape(-1, 1)).to(out_dtype)


class NVFP4File:
    """按张量懒加载的 NVFP4 容器。

    15.69 GB 不能整个读进内存，也不该 —— 一层的四个 proj 加起来约 300 MB，
    反量化完就能丢掉原始字节。所以这里只用 safetensors 的 mmap 读取，
    每次 `get()` 只物化被请求的张量。
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = str(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"找不到 NVFP4 权重：{self.path}")
        self._f = None
        self._keys: list[str] | None = None

    # ---- 打开 / 关闭 -------------------------------------------------
    def _open(self) -> Any:
        if self._f is None:
            from safetensors import safe_open
            self._f = safe_open(self.path, framework="pt", device="cpu")
        return self._f

    def close(self) -> None:
        if self._f is not None:
            try:
                self._f.__exit__(None, None, None)
            except Exception:
                pass
            self._f = None

    def __enter__(self) -> "NVFP4File":
        self._open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---- 查询 ---------------------------------------------------------
    @property
    def keys(self) -> list[str]:
        if self._keys is None:
            self._keys = list(self._open().keys())
        return self._keys

    def has(self, key: str) -> bool:
        return key in set(self.keys)

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(self._open().get_slice(key).get_shape())

    def dtype(self, key: str) -> str:
        return str(self._open().get_slice(key).get_dtype())

    def get(self, key: str) -> torch.Tensor:
        return self._open().get_tensor(key)

    # ---- 高层：整层反量化 ---------------------------------------------
    def layer_names(self) -> list[str]:
        """所有量化线性层的 key（以 `.weight` 结尾且带 `weight_scale`）。"""
        out = []
        for k in self.keys:
            if not k.endswith(".weight"):
                continue
            if f"{k}_scale" in set(self.keys):
                out.append(k)
        return sorted(out)

    def dequant_linear(self, weight_key: str,
                       out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """反量化一个线性层，返回 [OUT, IN] 的权重。

        `pre_quant_scale` **不**并进来 —— 它是激活侧的缩放，见模块 docstring。
        调用方需要的化用 `pre_quant_of()` 拿。
        """
        shp = self.shape(weight_key)
        rows, cols = int(shp[0]), int(shp[1]) * 2
        q = self.get(weight_key)
        bs = self.get(f"{weight_key}_scale")
        s2 = self.get(f"{weight_key}_scale_2")
        return dequant_nvfp4(q, bs, float(s2.reshape(-1)[0]), rows, cols, out_dtype)

    def pre_quant_of(self, weight_key: str) -> torch.Tensor | None:
        k = f"{weight_key.rsplit('.weight', 1)[0]}.pre_quant_scale"
        return self.get(k) if self.has(k) else None


# ---------------------------------------------------------------------
# 自检：不依赖网络，用「构造 → 打包 → 反量化 → 比对」闭环证明数学正确
# ---------------------------------------------------------------------
def _encode_fp4(x: torch.Tensor) -> torch.Tensor:
    """把 fp32 值量化到最近的 FP4 码（只用于自检）。"""
    flat = x.reshape(-1)
    d = (flat.unsqueeze(-1) - FP4_LUT).abs()
    return d.argmin(-1).reshape(x.shape)


def selftest(verbose: bool = True) -> int:
    fails = 0
    total = 0

    def chk(name: str, cond: bool, detail: str = "") -> None:
        nonlocal fails, total
        total += 1
        if not cond:
            fails += 1
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

    # 1. from_blocked 是 to_blocked 的逆（含非整除的 padding 分支）
    for rows, cols in ((128, 64), (512, 160), (130, 37), (1, 1), (129, 5)):
        t = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
        back = from_blocked(to_blocked(t), rows, cols)
        chk(f"from_blocked∘to_blocked == I  ({rows}×{cols})", torch.equal(back, t))

    # 2. 逆变换不改变值域（不是只对 arange 成立）
    g = torch.Generator().manual_seed(0)
    t = torch.randn(256, 96, generator=g)
    chk("逆变换对随机矩阵也恒等", torch.equal(from_blocked(to_blocked(t), 256, 96), t))
    chk("to_blocked 是纯重排（多重集不变）",
        torch.equal(torch.sort(to_blocked(t).flatten()).values, torch.sort(t.flatten()).values))

    # 3. unpack 方向：高 nibble = 偶数下标
    codes = torch.arange(32).reshape(1, 32) % 16
    packed = ((codes[:, 0::2] << 4) | codes[:, 1::2]).to(torch.uint8)
    chk("unpack 还原高 nibble 在偶数位", torch.equal(unpack_codes(packed), codes))
    packed_rev = ((codes[:, 1::2] << 4) | codes[:, 0::2]).to(torch.uint8)
    chk("反方向的 packing 会被判出不等（断言非空）",
        not torch.equal(unpack_codes(packed_rev), codes))

    # 4. 完整反量化闭环：已知权重 → 量化 → 反量化 → 误差在 FP4 预期内
    OUT, IN = 256, 512
    w = torch.randn(OUT, IN, generator=g) * 0.02
    s2 = (w.abs().max() / (448.0 * 6.0)).item()
    blocks = w.reshape(OUT, IN // GROUP, GROUP)
    bs = (blocks.abs().amax(-1) / 6.0 / s2).clamp(max=448.0).to(torch.float8_e4m3fn)
    scaled = w / (s2 * bs.float().repeat_interleave(GROUP, dim=1))
    codes_true = _encode_fp4(scaled)
    q = ((codes_true[:, 0::2] << 4) | codes_true[:, 1::2]).to(torch.uint8)
    bs_blocked = to_blocked(bs.float(), flatten=False).to(torch.float8_e4m3fn)

    got = dequant_nvfp4(q, bs_blocked, s2, OUT, IN, torch.float32)
    rel = ((got - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), w.flatten(), dim=0).item()
    chk("反量化闭环 relRMS < 0.12", rel < 0.12, f"relRMS={rel:.4f}")
    chk("反量化闭环 cos > 0.99", cos > 0.99, f"cos={cos:.5f}")

    # 5. 反向对照：block_scale 不还原会明显变差（证明 from_blocked 必需）
    got_raw = dequant_nvfp4(q, bs.float(), s2, OUT, IN, torch.float32)
    rel_raw = ((got_raw - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item()
    chk("不还原 swizzle 会更差（对照非空）", rel_raw > rel * 2, f"relRMS={rel_raw:.4f} vs {rel:.4f}")

    # 6. int8 per-row
    wi = (torch.randn(64, 128, generator=g) * 30).to(torch.int8)
    sc = torch.rand(64, 1) * 0.01
    back = dequant_int8(wi, sc, torch.float32)
    chk("int8 per-row 逐行缩放正确",
        torch.allclose(back, wi.float() * sc, atol=1e-6))

    print(f"\n{total - fails}/{total} PASS" + ("" if fails == 0 else f"  ({fails} FAIL)"))
    return fails


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        sys.exit(1 if selftest() else 0)

    if len(sys.argv) > 1:
        # python nvfp4_dequant.py <权重文件> [层名]
        f = NVFP4File(sys.argv[1])
        print(f"tensors = {len(f.keys)}")
        lin = f.layer_names()
        print(f"量化线性层 = {len(lin)}")
        for k in lin[:5]:
            print(f"  {k}  {f.shape(k)}  {f.dtype(k)}")
        if len(sys.argv) > 2:
            w = f.dequant_linear(sys.argv[2])
            print(f"\n{sys.argv[2]} -> {tuple(w.shape)} {w.dtype} "
                  f"rms={w.float().pow(2).mean().sqrt():.6f}")
        f.close()
    else:
        print(__doc__)
