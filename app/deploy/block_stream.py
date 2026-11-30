"""
分块显存调度：自己管 transformer 的 block，pinned 内存 + 每步搬运。

## 为什么不直接用 `apply_group_offloading(offload_type="leaf_level")`

leaf_level 是**逐参数**搬：一个 5B 主干按参数切成上千个小块，每块一次
H2D 拷贝、一次同步。PCIe 的有效带宽被小包打成碎片，实测下来显存是省了，
但每一步的开销几乎全花在搬运上 —— 这是「12 GB 能跑但慢到没法用」的主因。

`block_level` 又依赖 `_no_split_modules` 找边界；Wan 的 DiT 没声明这个，
于是整块 5B 被当成**一个** group 搬上卡，峰值等于全量上卡。

所以这里按 **block** 这一层自己做：一个 block 的全部权重打成一次连续拷贝，
目标缓冲**复用**（不重新分配），推理时**不需要回写**（权重不会被改）。

## 关键取舍

1. **pinned（页锁定）内存**：普通内存走 H2D 要先过一段 bounce buffer，
   带宽掉一半还占 CPU。pinned 内存可以直接 DMA，12 GB/s 级别。
   代价是这部分内存不可换出 —— 所以只 pin 主干（H3 是 16.2 GB），
   不去 pin 那个 74.5 GB 的文本编码器。

2. **GPU 缓冲池复用**：每个 block 的形状相同，所以 N 个槽位反复用。
   每次换入是 `copy_` 而不是 `to()` —— 后者每次新分配、旧块释放，
   几百轮下来 allocator 碎片化，最后报「差 80 MiB」但 `empty_cache`
   也救不回来。

3. **不回写**：`eval()` 下前向不改权重，换出只是把 `param.data` 指回
   pinned 那一份，O(1)。训练时会强制回写（否则梯度对应的权重就丢了）。

4. **异步预取**：算第 i 块的时候，在另一条 stream 上把第 i+1 块拷进来。
   搬运和计算重叠，这是「低显存不掉速」真正的来源。
   显存不够就关掉预取（`prefetch=0`），只保证能跑。

## 用法

```python
st = BlockStreamer(pipe.transformer, device="cuda", resident=20)
n = st.takeover()      # 找到 block、搬到 pinned、挂 hook
...                    # 正常 forward，什么都不用改
st.stats()             # 换入次数 / 换出次数 / 估算搬运字节
st.detach()            # 摘 hook、全部搬回 GPU
```

`takeover()` 返回实际接管的 block 数；0 表示没找到可识别的 block 结构，
调用方应回退到原来的 offload 路径 —— **不要**把「没接管」当成「已接管」。
"""

from __future__ import annotations

import time
from typing import Any, Iterable

import torch


# 不同仓库给 block 列表起的名字。按「越具体越先试」排。
#
# MiniMax-H3 有**两组**：`transformer_blocks`（50 层主干）与
# `token_refiner.refiner_blocks`（2 层，把文本流精炼一遍）。
# 少了后者，那 2 层会整卡常驻 —— 单层体积与主干同量级（hidden 5376 / ffn 14336），
# 12 GB 卡上等于白扔一块多的显存，而且从日志上看不出来是谁占的。
BLOCK_ATTRS = (
    "transformer_blocks",
    "single_transformer_blocks",
    "double_blocks",
    "refiner_blocks",
    "blocks",
    "layers",
    "block",
)


def _log(msg: str) -> None:
    print(f"[block] {msg}", flush=True)


def _parts(dotted: str) -> list[str]:
    return dotted.split(".")


def _parent(root: Any, dotted: str) -> tuple[Any, str]:
    parts = _parts(dotted)
    node = root
    for p in parts[:-1]:
        node = getattr(node, p)
    return node, parts[-1]


def _tensors_of(block: Any) -> list[tuple[str, torch.Tensor, bool]]:
    """block 下的全部参数与 buffer：[(点分名, 张量, 是否参数)]，跳过 meta。"""
    out: list[tuple[str, torch.Tensor, bool]] = []
    for name, p in block.named_parameters(recurse=True):
        if p is None:
            continue
        if p.device.type == "meta":
            continue
        out.append((name, p, True))
    for name, b in block.named_buffers(recurse=True):
        if b is None or not isinstance(b, torch.Tensor):
            continue
        if b.device.type == "meta":
            continue
        out.append((name, b, False))
    return out


def _assign(block: Any, dotted: str, value: torch.Tensor, is_param: bool) -> None:
    """把张量挂回模块。

    参数有两条路，区别在**原值是不是 meta**：
    · 真实的（cpu/cuda）：`set_data` 可以就地换 storage，Parameter 身份不变，
      外面持有的引用、优化器状态都还连着 —— 这是我们要的。
    · `meta`：`set_data` 直接拒绝（`incompatible tensor type`），因为 meta
      根本没有 storage 可换。只能整个替换 Parameter。
      磁盘后备的块在换出后被丢到 meta，重新换入时必然走到这一支。
    """
    obj, leaf = _parent(block, dotted)
    if is_param:
        cur = getattr(obj, leaf, None)
        if (isinstance(cur, torch.nn.Parameter)
                and cur.device.type != "meta"
                and getattr(value, "device", None) is not None
                and value.device.type != "meta"):
            cur.data = value
        else:
            # 有一边是 meta：换出的方向（真 → meta）和换入的方向（meta → 真）
            # 都不能走 set_data，只能整替换。
            setattr(obj, leaf, torch.nn.Parameter(value, requires_grad=False))
    else:
        setattr(obj, leaf, value)


def discover_blocks(module: Any) -> list[tuple[str, list[Any]]]:
    """找出模块里所有「一层一层」的结构。返回 [(属性名, [block, ...])]。

    有的模型有两组（SD3 的 `transformer_blocks` + `single_transformer_blocks`），
    两组都要接管，否则漏掉的那半还是留在原地。

    还有的嵌套了一层：MiniMax-H3 的精炼层在 `token_refiner.refiner_blocks`，
    顶层搜不到。所以先搜顶层，再往下**只走一层**子模块 —— 走到 block 内部去搜
    没有意义（那里没有第二个 block 栈），却会把 `attn.blocks` 这类同名属性误认成栈。
    """
    found: list[tuple[str, list[Any]]] = []
    hit: set[int] = set()

    def scan(owner: Any, prefix: str) -> None:
        for attr in BLOCK_ATTRS:
            seq = getattr(owner, attr, None)
            if seq is None:
                continue
            try:
                items = list(seq)
            except TypeError:
                continue
            if len(items) >= 2 and all(isinstance(m, torch.nn.Module) for m in items):
                if id(seq) in hit or any(id(m) in hit for m in items):
                    continue
                found.append((f"{prefix}{attr}", items))
                hit.add(id(seq))
                for m in items:
                    hit.add(id(m))

    scan(module, "")
    for name, child in module.named_children():
        if id(child) in hit:
            continue
        scan(child, f"{name}.")
    return found


class BlockStreamer:
    """把一组 block 的权重放在 pinned CPU 内存里，按需换入固定大小的 GPU 槽位。"""

    def __init__(
        self,
        module: Any,
        device: str | torch.device = "cuda",
        resident: int = 0,
        prefetch: int = 1,
        stream: bool = True,
        verbose: bool = True,
        pin_budget_gb: float | None = None,
        block_loader: Any = None,
    ) -> None:
        self.module = module
        self.device = torch.device(device)
        self.resident = max(0, int(resident))
        self.prefetch = max(0, int(prefetch))
        self.use_stream = bool(stream) and self.device.type == "cuda"
        self.verbose = verbose
        # `block_loader(i) -> dict[str, Tensor]`：第 i 块权重的后备来源。
        #
        # 为什么需要它：pin 预算之外还有一个更硬的约束 —— **内存**。
        # H3 主干（h3-base，bf16）是 66 GB。16 GB 内存的机器上，
        # 权重连「待在内存里等 pin」都做不到。给了 loader 之后，超出预算的块
        # 会被丢到 `meta`（立即释放），用到时现从 safetensors 读一块。
        # 稳态内存 = 预算 + 1~2 个 staging 块，与模型总体积无关。
        self.block_loader = block_loader
        # pin 的**上限**（GB）。None = 不限（旧行为：全部 pin）。
        #
        # 为什么要这个上限：页锁定内存**不可换出**。H3 主干 bf16 是 66 GB ——
        # 在一次 16 GB 内存的机器上全量 pin 会直接
        # `RuntimeError: Cannot allocate pinned memory`，或者更糟：pin 成功，
        # 然后系统在采样中途因为内存耗尽把别的进程杀掉。
        # 超过预算的块退回普通内存（可换出，慢一档），任务能跑完。
        self.pin_budget = None if pin_budget_gb is None else max(0.0, float(pin_budget_gb)) * 1e9
        self.pinned_bytes = 0
        self.unpinned_bytes = 0
        self.disk_bytes = 0

        self.groups: list[tuple[str, list[Any]]] = []
        self._idx: dict[int, tuple[int, int]] = {}       # id(block) -> (group, order)
        self._blocks: list[Any] = []
        self._meta: list[dict[str, Any]] = []            # 每块：sig / pinned / names

        self._slots: dict[str, list[dict[str, torch.Tensor]]] = {}
        self._owner: dict[str, list[int | None]] = {}
        self._loaded: dict[int, int] = {}                # 全局块号 -> 槽位下标（-1 = 临时分配）
        self._temp: dict[int, dict[str, torch.Tensor]] = {}
        self._handles: list[Any] = []

        self._copy_stream: torch.cuda.Stream | None = None
        self._lru: list[int] = []
        self.stats_loads = 0
        self.stats_moves = 0
        self.stats_bytes = 0
        self.stats_evict = 0
        self.stats_repin = 0
        self.stats_temp = 0
        self.stats_disk = 0
        self.took = 0.0
        self.enabled = False

    # ---------------------------------------------------------------- 探测

    def plan(self) -> dict[str, Any]:
        """不搬任何东西，只报结构：有多少块、单块多大、能常驻几块。"""
        groups = discover_blocks(self.module)
        rows = []
        total = 0
        for name, blocks in groups:
            sizes = []
            for b in blocks:
                n = sum(t.numel() * t.element_size() for _, t, _ in _tensors_of(b))
                sizes.append(n)
            uniq = sorted(set(sizes))
            total += sum(sizes)
            rows.append(
                {
                    "attr": name,
                    "count": len(blocks),
                    "blockGB": round((sizes[0] if sizes else 0) / 1e9, 3),
                    "uniform": len(uniq) == 1,
                    "totalGB": round(sum(sizes) / 1e9, 2),
                }
            )
        return {
            "groups": rows,
            "blocks": sum(r["count"] for r in rows),
            "totalGB": round(total / 1e9, 2),
            "resident": self.resident,
        }

    # ---------------------------------------------------------------- 接管

    def takeover(self) -> int:
        """搬进 pinned、建槽位、挂 hook。返回接管的 block 数（0 = 不认识这个结构）。"""
        groups = discover_blocks(self.module)
        if not groups:
            if self.verbose:
                _log("没找到 block 列表，不接管")
            return 0

        t0 = time.time()
        self.groups = groups
        gi = 0
        for _, blocks in groups:
            for bi, blk in enumerate(blocks):
                self._idx[id(blk)] = (gi, bi)
                self._blocks.append(blk)
            gi += 1

        total_blocks = len(self._blocks)

        if self.use_stream:
            self._copy_stream = torch.cuda.Stream(device=self.device)

        # 逐块搬到 CPU 并 pin。
        #
        # 顺序很重要：先把 `param.data` 指到新的 pinned 张量，GPU 那份引用一断
        # 就被 allocator 回收；最后统一 empty_cache。反过来先 empty_cache
        # 再搬，会看到「显存没降」的假象（张量还被引用着）。
        #
        # 而 `_auto_resident()` **必须在 pin 之后**：它按空闲显存推常驻块数，
        # pin 完 GPU 上那份才真正释放。先前把它放在前面，读到的是「全量还在卡上」
        # 的剩余显存 —— 12 GB 卡上常驻块数被低估三四块，速度白白慢三成，
        # 而且日志里一切正常（它确实按当时的空闲显存算对了）。
        pinned_mb = 0.0
        for gi2, blk in enumerate(self._blocks):
            info = self._pin_block(blk)
            self._meta.append(info)
            pinned_mb += info["bytes"] / 1e6
            if self.verbose and (gi2 + 1) % 10 == 0:
                _log(f"接管 {gi2 + 1}/{total_blocks} · 累计 {pinned_mb / 1000:.2f} GB")

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

        if self.resident <= 0:
            self.resident = self._auto_resident()
        self.resident = min(self.resident, total_blocks)

        # 建槽位：只为「可能同时驻留」的数量分配。
        budget = self.resident + (self.prefetch if self.resident else 0)
        for info in self._meta:
            sig = info["sig"]
            if sig in self._slots:
                continue
            self._slots[sig] = [self._make_slot(info) for _ in range(max(1, budget))]
            self._owner[sig] = [None] * len(self._slots[sig])

        # 挂 hook
        for gi3, blk in enumerate(self._blocks):
            pre = blk.register_forward_pre_hook(self._pre_hook)
            post = blk.register_forward_hook(self._post_hook)
            self._handles.extend([pre, post])

        self.enabled = True
        self.took = time.time() - t0
        if self.verbose:
            _log(
                f"接管 {total_blocks} 块 / 体积 {pinned_mb / 1000:.2f} GB / "
                f"pin {self.pinned_bytes / 1e9:.2f} GB / "
                f"磁盘 {self.disk_bytes / 1e9:.2f} GB / "
                f"常驻上限 {self.resident} / 预取 {self.prefetch} / 槽位 {budget} / "
                f"{self.took:.1f}s"
            )
        return total_blocks

    def _auto_resident(self) -> int:
        """按当前空闲显存推常驻块数。

        预留 2.5 GB 给激活与临时张量：H3 的注意力在 1344×768 / 124 帧下
        光激活就 1.5–2 GB，留太少会在采样中途 OOM，而且报错位置离真正原因很远。

        取**最大**块体积来算，不用第 0 块：H3 的 `transformer_blocks` 与
        `refiner_blocks` 体积不同，按第 0 块算出来偏乐观，
        到 refiner 那两层就会撞墙。
        """
        if self.device.type != "cuda" or not self._blocks:
            return 0
        try:
            free, _total = torch.cuda.mem_get_info(self.device)
        except Exception:
            return 1
        sizes = [m["bytes"] for m in self._meta if m.get("bytes")]
        if not sizes:
            sizes = [sum(t.numel() * t.element_size() for _, t, _ in _tensors_of(b))
                     for b in self._blocks]
        block_bytes = max(sizes) if sizes else 0
        if not block_bytes:
            return 1
        reserve = float(getattr(self, "act_reserve_gb", 2.5)) * 1e9
        n = int(max(0.0, free - reserve) // block_bytes)
        return max(1, min(n, len(self._blocks)))

    # ------------------------------------------------------------------ 头部

    def head_modules(self) -> list[tuple[str, Any]]:
        """不被接管的模块：输入投影、时间嵌入、rope、输出头等。

        `token_refiner` 这种「容器里装着 block 栈」的要下钻，不能整块当头部搬 ——
        否则 refiner_blocks 会跟着上卡，接管白做。
        """
        block_ids = {id(b) for _, bs in self.groups for b in bs}
        out: list[tuple[str, Any]] = []

        def walk(m: Any, prefix: str) -> None:
            for cname, child in m.named_children():
                if id(child) in block_ids:
                    continue
                sub = list(child.modules())
                if any(id(x) in block_ids for x in sub):
                    walk(child, f"{prefix}{cname}.")
                    continue
                out.append((f"{prefix}{cname}", child))

        walk(self.module, "")
        return out

    def head_to(self, device: str | torch.device | None = None) -> int:
        """把头部模块搬到 GPU。**必须在 takeover 之后调**。

        块流式只接管 block 栈，`proj_in` / `time_embedder` / `norm_out` / `proj_out`
        不走 hook。它们留在 CPU 上的话，第一次前向就是
        `Expected all tensors to be on the same device` —— 报错点在第一个块，
        一眼看不出是「头部没搬」。体积在 1 GB 级，整卡常驻。
        """
        dev = torch.device(device) if device is not None else self.device
        mods = self.head_modules()
        moved = 0
        for _name, m in mods:
            m.to(dev)
            moved += sum(p.numel() * p.element_size() for p in m.parameters(recurse=False))
            moved += sum(b.numel() * b.element_size() for b in m.buffers(recurse=False))
        if self.verbose:
            _log(f"头部 {len(mods)} 个模块上卡 · {moved / 1e6:.0f} MB")
        return len(mods)

    def _pin_block(self, blk: Any) -> dict[str, Any]:
        tensors = _tensors_of(blk)
        sig_parts: list[str] = []
        flags: dict[str, bool] = {}
        shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        seen: set[int] = set()

        # 预算判断：整块要么全 pin，要么全不 pin。
        # 半块 pin 会让「哪部分快哪部分慢」变成逐张量的偶然现象 ——
        # 既解释不清也调不动，还让 pinned 统计失去意义。
        block_bytes = 0
        for _, t0, _ in tensors:
            if id(t0) in seen:
                continue
            seen.add(id(t0))
            block_bytes += t0.numel() * t0.element_size()
        seen.clear()
        allow_pin = self.device.type == "cuda" and (
            self.pin_budget is None or self.pinned_bytes + block_bytes <= self.pin_budget
        )

        # ---- 磁盘后备：不 pin，且调用方给了 loader
        #
        # 只留下**形状**，权重整个丢到 meta（存储立即释放）。
        # `meta` 而不是「普通 CPU 内存」是关键：普通内存虽然可换出，
        # 但仍然计入进程 RSS —— 66 GB 的模型在 16 GB 机器上连
        # 「先装进来再慢慢换出」这一步都过不去。
        if not allow_pin and self.block_loader is not None:
            for name, t, is_param in tensors:
                if id(t) in seen:
                    continue
                seen.add(id(t))
                shapes[name] = (tuple(t.shape), t.dtype)
                flags[name] = is_param
                sig_parts.append(f"{name}:{tuple(t.shape)}:{t.dtype}")
            blk.to("meta")
            self.disk_bytes += block_bytes
            return {
                "sig": "|".join(sig_parts),
                "pinned": None,
                "shapes": shapes,
                "flags": flags,
                "bytes": block_bytes,
                "pinnedMem": False,
                "disk": True,
            }

        pinned: dict[str, torch.Tensor] = {}
        total = 0
        for name, t, is_param in tensors:
            if id(t) in seen:  # 绑定权重：同一个张量出现两次，只处理一次
                continue
            seen.add(id(t))
            src = t
            if src.device.type != "cpu":
                src = src.detach().to("cpu", copy=True)
            try:
                # `pin_memory()` 本身就已经复制进锁定区，不需要再 copy_。
                # 之前那行 `if buf is not src: buf.copy_(src)` 每次都白白再搬一遍
                # 1.3 GB —— 50 块就是 66 GB 的 CPU→CPU 拷贝，换来的只是启动慢。
                buf = src.pin_memory() if allow_pin else src
            except RuntimeError:
                # 内存吃紧时 pin 会失败（锁定页不可换出）。退化成普通内存：
                # 慢一些，但任务能跑完 —— 比在这里抛错整个任务失败要好。
                allow_pin = False
                buf = src
            _assign(blk, name, buf, is_param)
            pinned[name] = buf
            flags[name] = is_param
            shapes[name] = (tuple(buf.shape), buf.dtype)
            sig_parts.append(f"{name}:{tuple(buf.shape)}:{buf.dtype}")
            total += buf.numel() * buf.element_size()

        if allow_pin:
            self.pinned_bytes += total
        else:
            self.unpinned_bytes += total

        return {
            "sig": "|".join(sig_parts),
            "pinned": pinned,
            "shapes": shapes,
            "flags": flags,
            "bytes": total,
            "pinnedMem": allow_pin,
        }

    def _make_slot(self, info: dict[str, Any]) -> dict[str, torch.Tensor]:
        """按记录的**形状**建槽，不从 `pinned` 的实例推。

        磁盘后备的块没有常驻实例（权重在 safetensors 里），
        只有形状信息可用 —— `empty_like` 那条路对它不成立。
        """
        slot: dict[str, torch.Tensor] = {}
        for name, (shape, dtype) in info["shapes"].items():
            slot[name] = torch.empty(shape, dtype=dtype, device=self.device)
        return slot

    # ---------------------------------------------------------------- hook

    def _pre_hook(self, module: Any, args: Any):  # noqa: ANN001, ANN201
        if not self.enabled:
            return None
        pos = self._idx.get(id(module))
        if pos is None:
            return None
        i = self._global_index(pos)
        if i is None:
            return None
        self._onload(i)
        if self.prefetch:
            self._prefetch(i + 1)
        return None

    def _post_hook(self, module: Any, args: Any, output: Any):  # noqa: ANN001, ANN201
        if not self.enabled:
            return None
        pos = self._idx.get(id(module))
        if pos is None:
            return None
        i = self._global_index(pos)
        if i is None:
            return None
        # 常驻名额满了才换出；否则留在卡上，下一步直接命中
        if self._resident_count() > self.resident:
            self._evict_lru(keep=i)
        return None

    def _global_index(self, pos: tuple[int, int]) -> int | None:
        """(组, 组内序号) → 全局线性序号。"""
        if not hasattr(self, "_group_offset"):
            offs: list[int] = []
            n = 0
            for _, blocks in self.groups:
                offs.append(n)
                n += len(blocks)
            self._group_offset = offs
        gi, bi = pos
        if gi >= len(self._group_offset):
            return None
        return self._group_offset[gi] + bi

    def _resident_count(self) -> int:
        return len(self._loaded)

    def _onload(self, i: int) -> None:
        if i in self._loaded:
            self._touch(i)
            return
        info = self._meta[i]
        # `blk` 必须在这里取：下面的「临时分配兜底」分支要用它，
        # 而那一支在函数中段。先前它只在末尾定义，槽位耗尽时是一个
        # NameError —— 只在「显存刚好差一点点」时触发，正常机器上永远看不到。
        blk = self._blocks[i]
        sig = info["sig"]
        src_map = info["pinned"]        # None = 磁盘后备，用到时才读
        prefetched = getattr(self, "_prefetched", {})
        skip_copy = False

        if i in prefetched:
            # 预取已经把这批权重拷进槽位了：直接认领，不再拷一遍。
            # 早先这里是「重新申请一个空槽再拷」，结果是预取槽被永久占着，
            # 搬运量翻倍、槽位池越用越少 —— 显存和速度同时劣化，还查不出来。
            slot_idx = prefetched.pop(i)
            skip_copy = True
        else:
            slot_idx = self._free_slot(sig)
            if slot_idx is None:
                # 没有空槽：先腾一个（换出最久没用的，且不是自己）
                self._evict_lru(keep=i)
                slot_idx = self._free_slot(sig)
            if slot_idx is None:
                # 一个槽都腾不出来：**绝不复用别人的槽位**。
                #
                # 早先这里写的是 `slot_idx = 0`（复用 0 号槽）。结果是：那个槽可能正在
                # 被另一个块使用，或者被预取占着，拷进去就把别人的权重覆盖了。
                # 症状极隐蔽 —— 跑完把权重搬回 CPU 逐张比对**全部一致**（因为 pinned
                # 里那份没被动过），但这一次前向的输出是错的，而且只在某些机器/
                # 某些步数下偶发（实测 25 次里错 3 次）。
                # 正确做法是临时分配一份，用完即弃，宁可多占几 MB 也不动别人的数据。
                if src_map is None:
                    src_map = self._load_disk(i)
                tmp = {
                    name: src.to(self.device, non_blocking=False)
                    for name, src in src_map.items()
                }
                for name, t in tmp.items():
                    _assign(blk, name, t, info["flags"][name])
                self._temp[i] = tmp
                self._loaded[i] = -1
                self.stats_temp += 1
                self._touch(i)
                self.stats_loads += 1
                self.stats_bytes += info["bytes"]
                return

        slot = self._slots[sig][slot_idx]

        if not skip_copy:
            if src_map is None:
                src_map = self._load_disk(i)
            if self.use_stream and self._copy_stream is not None:
                self._copy_into(slot, src_map)
                torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
            else:
                for name, dst in slot.items():
                    dst.copy_(src_map[name], non_blocking=True)
                if self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
        elif self.use_stream and self._copy_stream is not None:
            # 预取的拷贝走的是另一条 stream，必须等它到底
            torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)

        for name, dst in slot.items():
            _assign(blk, name, dst, info["flags"][name])

        self._loaded[i] = slot_idx
        self._owner[sig][slot_idx] = i
        self._touch(i)
        self.stats_loads += 1
        self.stats_moves += len(slot)
        self.stats_bytes += info["bytes"]

    def _prefetch(self, i: int) -> None:
        """在当前 block 计算之前/期间，把下一块拷进另一个空槽。

        只在有空槽时做：为了预取而换出一个还要用的块，等于把搬运做了两遍。
        """
        if i >= len(self._blocks) or i in self._loaded:
            return
        info = self._meta[i]
        sig = info["sig"]
        slot_idx = self._free_slot(sig)
        if slot_idx is None or self._copy_stream is None:
            return
        slot = self._slots[sig][slot_idx]
        # 只拷贝，不挂到 block 上：真正用到时 `_onload` 会命中已有内容，
        # 但它此时仍被记为「未常驻」，由 pre_hook 再走一次指针赋值。
        src = info["pinned"]
        if src is None:
            src = self._load_disk(i)
        self._copy_into(slot, src)
        self._owner[sig][slot_idx] = i
        self._prefetched = getattr(self, "_prefetched", {})
        self._prefetched[i] = slot_idx

    def _load_disk(self, i: int) -> dict[str, torch.Tensor]:
        """从后备（safetensors）读第 i 块权重。

        缺 key 就地抛错，而不是让一个 `meta` 张量漏进前向 ——
        后者会在几个算子之后报「Tensor on device meta is not supported」，
        离真正的原因（loader 少给了一个 key）隔了半个模型。
        """
        if self.block_loader is None:
            raise RuntimeError(
                f"块 {i} 既没有常驻副本，也没有 block_loader —— 无法前向。"
                "这是调度错误：pin 预算耗尽的块必须在 takeover 时带上 loader。"
            )
        tensors = self.block_loader(i)
        self.stats_disk += 1
        want = self._meta[i]["shapes"]
        missing = [n for n in want if n not in tensors]
        if missing:
            raise RuntimeError(
                f"块 {i} 的 loader 少了 {len(missing)}/{len(want)} 个张量，"
                f"例如 {missing[:3]}"
            )
        return tensors

    def _copy_into(self, slot: dict[str, torch.Tensor], pinned: dict[str, torch.Tensor]) -> None:
        """把 pinned 拷进槽位，且**不覆盖可能还在被读取的数据**。

        核心：host 侧 `forward()` 返回时，kernel 只是**入队**了，还没执行完。
        换出后槽位立刻变「空闲」，另一条 stream 上的预取会马上往里写 ——
        而上一批 kernel 可能正读到一半。表现是：权重逐张比对完全正确，
        但这一次前向的输出是错的，且只在部分机器 / 部分步数偶发（实测 25 次错 3 次）。

        所以拷贝流必须先等计算流到达当前点，再开始写。这样仍然保留了重叠：
        预取发生在「当前块开始算之前」，等的是**上一块**的计算，
        写完正好赶上当前块算完，下一块直接命中。
        """
        if self._copy_stream is None:
            for name, dst in slot.items():
                dst.copy_(pinned[name], non_blocking=True)
            return
        cur = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._copy_stream):
            self._copy_stream.wait_stream(cur)
            for name, dst in slot.items():
                dst.copy_(pinned[name], non_blocking=True)

    def _free_slot(self, sig: str) -> int | None:
        owners = self._owner.get(sig) or []
        for idx, o in enumerate(owners):
            if o is None:
                return idx
        return None

    def _touch(self, i: int) -> None:
        try:
            self._lru.remove(i)
        except ValueError:
            pass
        self._lru.append(i)

    def _evict_lru(self, keep: int | None = None) -> None:
        for cand in list(self._lru):
            if cand == keep:
                continue
            if cand in self._loaded:
                self._evict(cand)
                return

    def _evict(self, i: int) -> None:
        slot_idx = self._loaded.pop(i, None)
        if slot_idx is None:
            return
        info = self._meta[i]
        blk = self._blocks[i]
        tmp = self._temp.pop(i, None)

        # ---- 磁盘后备的块：没有常驻副本可回写
        #
        # 它的「原值」在 safetensors 里，比内存里任何一份都权威。
        # 回写不是「省一步」，而是**凭空造出一个和文件不一致的副本**，
        # 下一步从文件读回来就把这次前向悄悄丢掉的东西又丢一遍。
        # buffer 的变化（缓存扩容）也一并放弃：推理态不改 buffer，
        # 真改了就该在 loader 里重新给，而不是在这里补。
        if info.get("disk"):
            with torch.no_grad():
                for name, (shape, dtype) in info["shapes"].items():
                    _assign(blk, name,
                            torch.empty(shape, dtype=dtype, device="meta"),
                            info["flags"][name])
            if tmp is None and slot_idx is not None and slot_idx >= 0:
                self._owner[info["sig"]][slot_idx] = None
            try:
                self._lru.remove(i)
            except ValueError:
                pass
            self.stats_evict += 1
            return

        slot = tmp if tmp is not None else self._slots[info["sig"]][slot_idx]

        # 回写规则：
        # · 参数：推理态不回写。前向不改权重，pinned 里那份才是原值，
        #   GPU 槽位只是搬运缓冲 —— 省掉这一步，换出就是 O(1) 的指针切换。
        # · buffer：**一律回写**。有些模型把 rotary / pos-embed 缓存放在 buffer 里，
        #   前向会往里面写；不回写的话换出后 pinned 里还是旧值，
        #   下一步拿到的是过期缓存，结果错了但不报错 —— 最难查的一类。
        #   这些 buffer 通常只有几 MB，回写代价可以忽略。
        with torch.no_grad():
            for name, src in slot.items():
                if info["flags"][name] and not blk.training:
                    continue
                dst = info["pinned"][name]
                try:
                    dst.copy_(src)
                except RuntimeError:
                    # 形状变了（缓存扩容）：重建 pinned 并替换引用，
                    # 而不是把旧尺寸的拷贝硬塞进去。
                    fresh = src.detach().to("cpu", copy=True)
                    try:
                        fresh = fresh.pin_memory()
                    except RuntimeError:
                        pass
                    info["pinned"][name] = fresh
                    _assign(blk, name, fresh, info["flags"][name])
                    self.stats_repin += 1
                    continue
        for name in info["pinned"]:
            _assign(blk, name, info["pinned"][name], info["flags"][name])
        # 临时分配不占槽位，不要动 owner，否则会把别人的槽标成空闲
        if tmp is None:
            self._owner[info["sig"]][slot_idx] = None
        try:
            self._lru.remove(i)
        except ValueError:
            pass
        self.stats_evict += 1

    # ---------------------------------------------------------------- 收尾

    def detach(self) -> None:
        """摘 hook，把块收回 CPU。

        **不要搬回 GPU**：接管的前提就是「全部上卡放不下」。旧实现这里
        `blk.to(self.device)` 无条件全量搬回，在 12 GB 卡上等于把清理动作
        变成一次必定的 OOM —— 任务明明已经跑完了，却在收尾时崩掉。
        """
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self.enabled = False
        for key in list(self._slots):
            for slot in self._slots[key]:
                for t in slot.values():
                    del t
            self._slots[key] = []
        self._loaded.clear()
        self._temp.clear()
        self._owner.clear()
        if getattr(self, "_prefetched", None):
            self._prefetched.clear()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def stats(self) -> dict[str, Any]:
        n = max(1, len(self._blocks))
        return {
            "blocks": len(self._blocks),
            "resident": self.resident,
            "loads": self.stats_loads,
            "evictions": self.stats_evict,
            "movedGB": round(self.stats_bytes / 1e9, 2),
            "passes": round(self.stats_loads / n, 2),
            "takeoverSec": round(self.took, 1),
            "repin": self.stats_repin,
            "temp": self.stats_temp,
            "pinnedGB": round(self.pinned_bytes / 1e9, 2),
            "unpinnedGB": round(self.unpinned_bytes / 1e9, 2),
            "diskGB": round(self.disk_bytes / 1e9, 2),
            "diskReads": self.stats_disk,
        }


def attach(
    module: Any,
    device: str | torch.device = "cuda",
    resident: int = 0,
    prefetch: int = 1,
    verbose: bool = True,
    pin_budget_gb: float | None = None,
    move_head: bool = False,
    block_loader: Any = None,
) -> BlockStreamer | None:
    """便捷入口：接管成功返回 streamer，失败返回 None（调用方回退）。

    `move_head=True` 会顺手把非 block 的头部模块搬上卡 —— 独立流式场景下
    这是必须的，否则第一次前向就是 device mismatch。

    `block_loader(i) -> dict[str, Tensor]` 给内存不够的机器用：pin 预算之外的块
    会被丢到 `meta`（内存立即释放），用到时从 safetensors 现读一块。
    """
    st = BlockStreamer(module, device=device, resident=resident, prefetch=prefetch,
                       verbose=verbose, pin_budget_gb=pin_budget_gb,
                       block_loader=block_loader)
    try:
        n = st.takeover()
    except Exception as e:  # noqa: BLE001
        _log(f"接管失败，回退原 offload：{e!r}")
        try:
            st.detach()
        except Exception:
            pass
        return None
    if not n:
        return None
    if move_head:
        try:
            st.head_to()
        except Exception as e:  # noqa: BLE001
            _log(f"头部上卡失败：{e!r}")
    return st
