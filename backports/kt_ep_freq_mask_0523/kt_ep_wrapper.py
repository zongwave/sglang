# SPDX-License-Identifier: Apache-2.0
"""
KT Expert Parallelism Wrapper for MoE layers.

This module provides a generic wrapper that enables CPU-GPU expert parallelism
for any MoE quantization method. It coordinates parallel execution of GPU experts
(using any quantization method) and CPU experts (using AMX/AVX instructions).
"""

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.arg_groups.overrides import model_config_of
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import get_compiler_backend

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.server_args import ServerArgs

try:
    from kt_kernel import KTMoEWrapper

    KTRANSFORMERS_AVAILABLE = True
except ImportError:
    KTRANSFORMERS_AVAILABLE = False


@dataclass
class KTConfig:
    """Configuration for KTransformers heterogeneous computing CPU part.

    Args:
        layer_idx: Layer index in the model
        num_gpu_experts: Number of experts to run on GPU
        cpuinfer_threads: Number of CPU inference threads
        threadpool_count: Number of thread pools for CPU computation
        weight_path: Path to CPU quantized weights
        chunked_prefill_size: Chunk size for prefill computation
        method: CPU computation method (e.g., "int4")
        num_layers: Total number of layers in the model (optional)
    """

    layer_idx: int
    num_gpu_experts: int
    cpuinfer_threads: int
    threadpool_count: int
    weight_path: str
    chunked_prefill_size: int
    max_deferred_experts_per_token: int
    method: str
    num_layers: Optional[int] = None
    # ---- WZ frequency-mask (non-contiguous GPU expert placement) ----
    gpu_experts_mask: Optional["torch.Tensor"] = None
    logical_to_gpu_index: Optional["torch.Tensor"] = None
    gpu_index_to_logical: Optional["torch.Tensor"] = None


def create_kt_config_from_server_args(
    server_args: "ServerArgs", layer_idx: int
) -> Optional[KTConfig]:
    """Create KTConfig from ServerArgs if KT is configured.

    Args:
        server_args: Global server arguments
        layer_idx: Layer index in the model

    Returns:
        KTConfig if KT is configured, None otherwise
    """
    if get_exec().moe.kt_weight_path is None:
        return None


    num_layers = getattr(
        model_config_of(server_args).hf_config, "num_hidden_layers", None
    )

    # ---- 8< ---- WZ kt_draft_weight_path (see tools/patch_kt_draft_path.py)
    # The MTP/nextn layer is exported into the same gguf as blk.48, but the draft's
    # FusedMoE is layer 0 -> without this it would compute the target's layer-0 experts.
    draft_idx = os.environ.get("KT_DRAFT_LAYER_IDX")
    _wz_draft_internal = layer_idx
    if draft_idx and get_flags().moe.in_speculative_scope:
        # ---- WZ kt_draft_weight_path v2 (see tools/patch_kt_draft_path.py) ----
        # A draft model can hold MORE THAN ONE MoE layer: DeepSeek-V4.1's DSpark head has 3
        # nextn layers (mtp.0..2), while qwen3.8-flash-next's NextN head has exactly 1.  v1
        # pinned every draft MoE to the single block KT_DRAFT_LAYER_IDX, which makes all 3
        # DSpark layers read the same gguf block.  Treat the env as the gguf block of the
        # draft's FIRST layer and keep the draft-internal index as the offset; for a 1-layer
        # draft (qwen: internal idx 0 -> blk.48) the result is identical to v1.
        layer_idx = int(draft_idx) + layer_idx
        weight_path = os.environ.get("KT_DRAFT_WEIGHT_PATH") or get_exec().moe.kt_weight_path
        num_layers = int(os.environ.get("KT_DRAFT_NUM_LAYERS", str(layer_idx + 1)))
        logging.getLogger(__name__).info(
            "WZ kt_draft_weight_path: draft MoE layer -> kt weight_path=%s "
            "layer_idx=%d num_layers=%d", weight_path, layer_idx, num_layers)
    else:
        weight_path = get_exec().moe.kt_weight_path
    # ---- >8< ----

    # WZ(patch #26): KT_DRAFT_GPU_ALL=1 -> draft MoE fully on GPU (see docstring above).
    _wz_ngpu = get_exec().moe.kt_num_gpu_experts
    if (
        draft_idx
        and os.environ.get("KT_DRAFT_GPU_ALL") == "1"
        and get_flags().moe.in_speculative_scope
    ):
        _wz_ngpu = 10**9  # sentinel; clamped to num_experts in create_weights
    _init_kt_gpu_experts_masks(server_args)
    _mg = _KT_MASK_GLOBAL
    return KTConfig(
        layer_idx=layer_idx,
        num_gpu_experts=_wz_ngpu,
        cpuinfer_threads=get_exec().moe.kt_cpuinfer,
        threadpool_count=get_exec().moe.kt_threadpool_count,
        weight_path=weight_path,
        chunked_prefill_size=get_schedule().chunked_prefill_size,
        method=get_exec().moe.kt_method,
        max_deferred_experts_per_token=get_exec().moe.kt_max_deferred_experts_per_token,
        num_layers=num_layers,
        gpu_experts_mask=_mg["mask"][layer_idx] if _mg else None,
        logical_to_gpu_index=_mg["logical_to_gpu"][layer_idx] if _mg else None,
        gpu_index_to_logical=_mg["gpu_to_logical"][layer_idx] if _mg else None,
    )


@torch.compile(dynamic=True, backend=get_compiler_backend())
def _wz_shapes(tag, *objs):  # WZ(sm89) shape probe
    import os as _os

    if not _os.environ.get("WZ_SHAPE_DEBUG"):
        return
    parts = []
    for o in objs:
        if o is None:
            continue
        if isinstance(o, str):
            parts.append(o)
        elif hasattr(o, "shape"):
            parts.append(f"{tuple(o.shape)}:{str(o.dtype).replace('torch.', '')}")
        else:
            parts.append(repr(o))
    print(f"[WZ moe-shape] {tag}: " + " ".join(parts), flush=True)


def _wz_layer_params(tag, layer):  # WZ(sm89) shape probe
    import os as _os

    if not _os.environ.get("WZ_SHAPE_DEBUG"):
        return
    names = [n for n, _ in layer.named_parameters()]
    keep = [n for n in names if any(k in n for k in ("w13", "w2", "w1", "scale"))][:14]
    _wz_shapes(
        tag,
        "params=" + str(len(names)),
        *sum([[f"{n}=", getattr(layer, n.replace('.', '_'), None)] for n in keep], []),
    )



# ==== WZ frequency-mask machinery (backport of zongwave sglang-zw) ====
_KT_MASK_GLOBAL = {}  # {"mask": [L,E]bool, "logical_to_gpu": [L,E]int32, "gpu_to_logical":[L,kge]int32}

# ==== WZ dual-stream staging (backport of zongwave sglang-zw 2550L wrapper) ====
# OFF by default; enabled when flag file /home/ft/kt34/kt_staged_enable exists
# (env-free: sglang spawn filters scheduler env). Overlaps CPU submit/sync on a
# dedicated CPU stream using a shared staging buffer. Capture-unsafe -> apply
# falls back to legacy path during CUDA graph capture (must run with
# --cuda-graph-max-bs-decode 0 to see decode benefit).
class SharedStagingBuffer:
    def __init__(self, max_tokens, hidden_size, dtype, device):
        self.max_tokens = max_tokens
        self.hidden_size = hidden_size
        self.buffer = torch.empty((max_tokens, hidden_size), dtype=dtype, device=device)

    def get_slice(self, num_tokens):
        assert num_tokens <= self.max_tokens
        return self.buffer[:num_tokens]


_SHARED_STAGING_BUFFER = None
_WZ_STAGED_FLAG = "/home/ft/kt34/kt_staged_enable"


def _get_or_create_shared_staging_buffer(max_tokens, hidden_size, dtype, device):
    global _SHARED_STAGING_BUFFER
    if _SHARED_STAGING_BUFFER is None:
        _SHARED_STAGING_BUFFER = SharedStagingBuffer(
            max_tokens=max_tokens, hidden_size=hidden_size, dtype=dtype, device=device
        )
    return _SHARED_STAGING_BUFFER


def _staged_flag_enabled() -> bool:
    try:
        import os as _o

        return _o.path.exists(_WZ_STAGED_FLAG)
    except Exception:
        return False

# ==== WZ routed-expert recorder (file-flag gated; scheduler env is filtered) ====
_WZ_REC = {"enabled": None, "logs": []}
_WZ_REC_FLAG = "/home/ft/kt34/route_enable"

def _wz_rec_enabled():
    if _WZ_REC["enabled"] is None:
        _WZ_REC["enabled"] = _os.path.exists(_WZ_REC_FLAG)
    return _WZ_REC["enabled"]

def _wz_rec_dump():
    try:
        if _WZ_REC["logs"]:
            p = "/tmp/kt_routing_counts.pt"
            n = len(_WZ_REC["logs"])
            torch.save({"logs": list(_WZ_REC["logs"]),
                        "total": sum(len(i) for _, i in _WZ_REC["logs"])}, p)
            _WZ_REC["logs"].clear()   # WZ fix: must clear after dump, else every
                                      # subsequent record re-saves the whole log
                                      # (O(n^2) disk storms once threshold trips)
            logging.getLogger(__name__).info("WZ-route: dumped %d samples -> %s",
                                             n, p)
    except Exception as e:
        logging.getLogger(__name__).error("WZ-route dump err %r", e)

def _wz_rec_record(layer_id, topk_ids):
    try:
        if not _wz_rec_enabled():
            return
        if torch.cuda.is_current_stream_capturing():
            return
        ids = topk_ids.detach().reshape(-1)
        m = (ids >= 0) & (ids < 384)
        ids = ids[m]
        n = ids.numel()
        if n == 0:
            return
        _WZ_REC["logs"].append((int(layer_id), [int(v) for v in ids.tolist()]))
        if len(_WZ_REC["logs"]) >= 3000 or _WZ_REC["total"] >= 200000:
            _wz_rec_dump()
    except Exception as e:
        logging.getLogger(__name__).debug("WZ-route rec err %r", e)

def _init_kt_gpu_experts_masks(server_args: "ServerArgs") -> None:
    if _KT_MASK_GLOBAL:
        return
    import os as _os
    from sglang.srt.runtime_context import get_exec
    mask_path = _os.environ.get("KT_MASK_PATH")
    if not mask_path:
        # sglang spawn filters shell env for scheduler subprocs, so also fall
        # back to a fixed well-known path for production deployment.
        for cand in ("/home/ft/kt34/kt_mask.pt", "/data/kt_mask.pt"):
            if _os.path.exists(cand):
                mask_path = cand
                break
    if mask_path and _os.path.exists(mask_path):
        try:
            data = torch.load(mask_path, map_location="cpu", weights_only=False)
            _KT_MASK_GLOBAL["mask"] = data["mask"].to(torch.bool)
            _KT_MASK_GLOBAL["logical_to_gpu"] = data["logical_to_gpu"].to(torch.int32)
            _KT_MASK_GLOBAL["gpu_to_logical"] = data["gpu_to_logical"].to(torch.int32)
            logging.getLogger(__name__).info(
                "WZ mask: loaded %s (shape %s, kge/layer %s)",
                mask_path, tuple(data["mask"].shape), int(data["mask"].sum(dim=1).max().item()),
            )
            return
        except Exception as e:
            logging.getLogger(__name__).error("WZ mask: load %s failed: %r; default contiguous", mask_path, e)
    # default: contiguous first kge experts on GPU per layer (matches old behavior)
    hf_cfg = model_config_of(server_args).hf_config
    if getattr(hf_cfg, "text_config", None) is not None:
        hf_cfg = hf_cfg.text_config
    num_layers = getattr(hf_cfg, "num_hidden_layers", None)
    num_experts = getattr(hf_cfg, "n_routed_experts", None) or getattr(hf_cfg, "num_experts", None)
    kge = get_exec().moe.kt_num_gpu_experts or 0
    if not num_layers or not num_experts:
        return
    E = int(num_experts)
    mask = torch.zeros(num_layers, E, dtype=torch.bool)
    mask[:, : min(kge, E)] = True
    ltog = torch.full((num_layers, E), -1, dtype=torch.int32)
    for l in range(num_layers):
        for g in range(min(kge, E)):
            ltog[l, g] = g
    gtol = torch.arange(0, kge, dtype=torch.int32).unsqueeze(0).repeat(num_layers, 1)
    _KT_MASK_GLOBAL["mask"] = mask
    _KT_MASK_GLOBAL["logical_to_gpu"] = ltog
    _KT_MASK_GLOBAL["gpu_to_logical"] = gtol


def mask_and_remap_expert_ids(
    topk_ids: torch.Tensor,
    gpu_experts_mask: torch.Tensor,
    logical_to_gpu_index: torch.Tensor,
    neg_one: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mask CPU expert ids to -1 and remap GPU ids to compact weight indices."""
    gpu_experts_mask = gpu_experts_mask.to(device=topk_ids.device)
    logical_to_gpu_index = logical_to_gpu_index.to(device=topk_ids.device)
    is_gpu = gpu_experts_mask[topk_ids]
    if neg_one is None:
        # Fallback only used off-capture; keep a persistent scalar for graph-safe path.
        neg_one = torch.tensor(-1, device=topk_ids.device, dtype=torch.int32)
    remapped = torch.where(is_gpu, logical_to_gpu_index[topk_ids], neg_one.to(topk_ids.dtype))
    return remapped


def mask_cpu_expert_ids(topk_ids: torch.Tensor, num_gpu_experts: int) -> torch.Tensor:
    """Mask CPU expert IDs by setting them to -1.

    This function masks expert IDs that should be computed on CPU (IDs >= num_gpu_experts)
    so they won't be computed on GPU. The masked IDs are set to -1, which causes the
    GPU MoE kernel to skip those experts.

    Args:
        topk_ids: Tensor of shape [num_tokens, top_k] containing expert IDs
        num_gpu_experts: Number of experts that should run on GPU (experts 0 to num_gpu_experts-1)

    Returns:
        Modified topk_ids tensor with CPU expert IDs masked as -1
    """
    topk_ids[topk_ids >= num_gpu_experts] = -1
    return topk_ids


class KTEPWrapperMethod(FusedMoEMethodBase):
    """Wrapper for any MoE quantization method to enable CPU-GPU expert parallelism.

    This wrapper coordinates parallel execution of:
    - GPU experts (0 to num_gpu_experts-1) using any quantization method
    - CPU experts (num_gpu_experts to total_experts-1) using AMX/AVX instructions

    The wrapper implements the submit-compute-sync pattern:
    1. Submit CPU expert computation (non-blocking)
    2. Execute GPU expert computation in parallel
    3. Synchronize and merge CPU+GPU results

    Example:
        # Wrap any GPU method with AMX/AVX CPU expert support
        gpu_method = CompressedTensorsWNA16MoE(quant_config, prefix)
        kt_config = KTConfig(layer_idx=0, num_gpu_experts=4, ...)
        method = KTEPWrapperMethod(gpu_method, kt_config)
    """

    def __init__(
        self,
        gpu_method: FusedMoEMethodBase,
        kt_config: KTConfig,
    ):
        """Initialize the KT EP wrapper.

        Args:
            gpu_method: The quantization method to use for GPU experts
            kt_config: Configuration for KT CPU expert computation
        """
        if not KTRANSFORMERS_AVAILABLE:
            raise ImportError(
                "kt_kernel is not installed. To use KTransformers EP wrapper, please install kt_kernel."
            )

        self.gpu_method = gpu_method
        self.kt_config = kt_config
        self.num_gpu_experts = kt_config.num_gpu_experts
        self.override_num_local_experts = True
        self.gpu_method.num_gpu_experts = self.num_gpu_experts
        self.tp_rank = get_parallel().tp_rank

        # KT wrapper will be initialized in create_weights
        self.wrapper: Optional[KTMoEWrapper] = None
        self._wz_mask = None
        self._wz_ltog = None
        self._wz_gtol = None
        self._wz_mask_gpu = None
        self._wz_ltog_gpu = None
        self._wz_neg1 = None
        self._use_staged = self.tp_rank == 0 and _staged_flag_enabled()
        self._cpu_stream = None
        self._sync_done_event = None
        self._shared_staging_buffer = None

        # Store parameters needed for KT initialization
        self._layer_params = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Create weights for both GPU and CPU experts.

        Args:
            layer: The MoE layer module
            num_experts: Total number of experts (GPU + CPU)
            hidden_size: Hidden dimension size
            intermediate_size_per_partition: Intermediate size per TP partition
            params_dtype: Data type for parameters
            **extra_weight_attrs: Additional weight attributes
        """
        self.global_num_experts = num_experts
        if self.num_gpu_experts >= num_experts:  # WZ(patch #26): clamp sentinel
            self.num_gpu_experts = num_experts
            self.gpu_method.num_gpu_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size_per_partition

        # Get required parameters from layer object
        # top_k: number of experts selected per token
        num_experts_per_tok = layer.top_k

        # intermediate_size_full: full intermediate size before TP partitioning
        intermediate_size_full = (
            layer.intermediate_size_per_partition * layer.moe_tp_size
        )

        layer_max_deferred = self.kt_config.max_deferred_experts_per_token or 0
        if (
            self.kt_config.max_deferred_experts_per_token is not None
            and self.kt_config.num_layers is not None
            and self.kt_config.layer_idx == self.kt_config.num_layers - 1
        ):
            layer_max_deferred = 0

        # 1. Create weights for GPU experts using the wrapped method
        # GPU experts: 0 to num_gpu_experts-1
        self.gpu_method.create_weights(
            layer=layer,
            num_experts=self.num_gpu_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

        # 2. Initialize KT wrapper for CPU experts
        _wz_shapes(  # WZ(sm89) shape probe: fires during weight load
            f"create_weights L{self.kt_config.layer_idx} gpu_method={type(self.gpu_method).__name__} hidden={hidden_size}"
            f" inter={intermediate_size_per_partition} E={num_experts} E_gpu={self.num_gpu_experts}",
            getattr(layer, "w13_weight", None),
            getattr(layer, "w2_weight", None),
        )
        _wz_shapes(  # WZ(sm89) shape probe: fires during weight load
            f"create_weights L{self.kt_config.layer_idx} gpu_only hidden={hidden_size}"
            f" inter_full={intermediate_size_full} E_gpu={self.num_gpu_experts}",
            getattr(layer, "w13_weight", None),
            getattr(layer, "w2_weight", None),
        )
        # CPU experts: num_gpu_experts to num_experts-1
        # WZ(patch #26): with KT_DRAFT_GPU_ALL the draft keeps NO CPU experts.
        self._wz_mask = self.kt_config.gpu_experts_mask
        self._wz_ltog = self.kt_config.logical_to_gpu_index
        self._wz_gtol = self.kt_config.gpu_index_to_logical
        # Pre-move mask/maps to CUDA: apply() must not do H2D copies during CUDA
        # graph capture (capture disallows non-pinned host->device copies).
        try:
            _dev = next(layer.parameters()).device
        except Exception:
            _dev = None
        if _dev is not None and _dev.type == "cuda":
            self._wz_mask_gpu = self._wz_mask.to(_dev) if self._wz_mask is not None else None
            self._wz_ltog_gpu = self._wz_ltog.to(_dev) if self._wz_ltog is not None else None
            self._wz_neg1 = torch.tensor(-1, dtype=torch.int32, device=_dev)
        else:
            self._wz_mask_gpu = self._wz_mask
            self._wz_ltog_gpu = self._wz_ltog
            self._wz_neg1 = None
        if self.tp_rank == 0 and self.num_gpu_experts < num_experts:
            self.wrapper = KTMoEWrapper(
                layer_idx=self.kt_config.layer_idx,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                hidden_size=hidden_size,
                moe_intermediate_size=intermediate_size_full,
                num_gpu_experts=self.num_gpu_experts,
                cpuinfer_threads=self.kt_config.cpuinfer_threads,
                threadpool_count=self.kt_config.threadpool_count,
                weight_path=self.kt_config.weight_path,
                chunked_prefill_size=self.kt_config.chunked_prefill_size,
                method=self.kt_config.method,
                max_deferred_experts_per_token=layer_max_deferred,
                gpu_experts_mask=self._wz_mask,
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Process weights after loading from checkpoint.

        Args:
            layer: The MoE layer module
        """
        # 1. Process GPU weights
        if hasattr(self.gpu_method, "process_weights_after_loading"):
            self.gpu_method.process_weights_after_loading(layer)

        # 2. Load CPU weights using KT wrapper
        if self.tp_rank == 0 and self.wrapper is not None:
            torch.cuda.synchronize()

            # Get expert location metadata for CPU expert mapping
            from sglang.srt.eplb.expert_location_dispatch import (
                get_global_expert_location_metadata,
            )

            # WZ kt_draft_weight_path: that map covers the target's layers only; the
            # draft's gguf blk index must not index it (identity map when EPLB is off).
            _map = get_global_expert_location_metadata().physical_to_logical_map_cpu
            _idx = min(self.kt_config.layer_idx, _map.shape[0] - 1)
            physical_to_logical_map_cpu = _map[_idx].contiguous()
            self.wrapper.load_weights(physical_to_logical_map_cpu)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ):
        """Create MoE runner for computation.

        Args:
            layer: The MoE layer module
            moe_runner_config: Configuration for MoE runner
        """
        self.moe_runner_config = moe_runner_config
        if self.override_num_local_experts:
            moe_runner_config.num_local_experts = self.num_gpu_experts
        # Delegate to GPU method to create its runner
        self.gpu_method.create_moe_runner(layer, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return self.gpu_method.get_moe_runner_backend(layer)

    def get_moe_routing_method_type(self, layer, requested_method):
        return self.gpu_method.get_moe_routing_method_type(layer, requested_method)


    def kt_weight_loader_remap(self, expert_id: Optional[int]):
        """Map a logical (checkpoint) expert id to the compact GPU weight index.

        Returns compact index into GPU weights, or None when on CPU. Without a
        mask (legacy) keeps the contiguous-first-kge behavior.
        """
        if self._wz_ltog is None:
            if expert_id is None or expert_id >= self.num_gpu_experts:
                return None
            return expert_id
        if expert_id is None or expert_id >= self._wz_ltog.numel():
            return None
        idx = int(self._wz_ltog[expert_id].item())
        return None if idx < 0 else idx

    def submit(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> None:
        """Submit CPU expert computation asynchronously (non-blocking).

        This method submits the CPU expert computation to AMX/AVX without waiting
        for completion, allowing GPU computation to proceed in parallel.

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information
        """
        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        if self.tp_rank != 0 or self.wrapper is None:
            return

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output

        # WZ(sm89) patch #24 submit probe (WZ_SHAPE_DEBUG=1)
        import os as _os
        if _os.environ.get("WZ_SHAPE_DEBUG"):
            _tc = getattr(getattr(layer, "topk", None), "topk_config", None)
            print(
                "[WZ kt-submit] prefix=%s layer.top_k=%s ids=%s w=%s "
                "topk_config.top_k=%s n_fused_shared=%s"
                % (
                    getattr(layer, "prefix", "?"),
                    getattr(layer, "top_k", "?"),
                    tuple(topk_ids.shape),
                    tuple(topk_weights.shape),
                    getattr(_tc, "top_k", "?"),
                    getattr(_tc, "num_fused_shared_experts", "?"),
                ),
                flush=True,
            )

        # Submit forward task to CPU (non-blocking)
        self.wrapper.submit_forward(
            x, topk_ids, topk_weights, torch.cuda.current_stream(x.device).cuda_stream
        )

    def sync(self, x: torch.Tensor) -> torch.Tensor:
        """Synchronize and retrieve CPU expert computation results.

        This method waits for the CPU computation to complete and returns the results.

        Args:
            x: Reference tensor for shape and device information

        Returns:
            CPU expert computation results
        """
        if self.tp_rank != 0 or self.wrapper is None:
            return torch.zeros_like(x)

        # Wait for CPU computation and retrieve results
        return self.wrapper.sync_forward(
            x, torch.cuda.current_stream(x.device).cuda_stream
        )

    def _ensure_staged_resources(self, x: torch.Tensor) -> None:
        if self._shared_staging_buffer is not None:
            return
        max_tokens = int(
            getattr(self.kt_config, "chunked_prefill_size", None) or 8192
        )
        self._cpu_stream = torch.cuda.Stream(device=x.device)
        self._sync_done_event = torch.cuda.Event()
        self._shared_staging_buffer = _get_or_create_shared_staging_buffer(
            max_tokens=max_tokens,
            hidden_size=int(x.shape[-1]),
            dtype=x.dtype,
            device=x.device,
        )

    def _submit_with_staged_input(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
        staged_hidden_states: torch.Tensor,
    ) -> None:
        if self.tp_rank != 0 or self.wrapper is None:
            return
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output
        self.wrapper.submit_forward(
            staged_hidden_states,
            topk_ids,
            topk_weights,
            torch.cuda.current_stream(staged_hidden_states.device).cuda_stream,
        )

    def _sync_with_staged_input(self, staged_hidden_states: torch.Tensor) -> torch.Tensor:
        if self.tp_rank != 0 or self.wrapper is None:
            return torch.zeros_like(staged_hidden_states)
        return self.wrapper.sync_forward(
            staged_hidden_states,
            torch.cuda.current_stream(staged_hidden_states.device).cuda_stream,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> "CombineInput":
        """Execute hybrid CPU+GPU MoE forward pass with parallelism.

        This is the main computation method that coordinates:
        1. Submit CPU expert computation (non-blocking)
        2. Execute GPU expert computation in parallel
        3. Synchronize CPU results and merge with GPU results

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information

        Returns:
            Combined computation results from CPU and GPU experts
        """
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        if TopKOutputChecker.format_is_bypassed(dispatch_output.topk_output):
            dispatch_output = dispatch_output._replace(
                topk_output=dispatch_output.topk_output.to_standard()
            )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        n_tok = int(x.shape[0]) if x.dim() > 0 else 0
        _staging = None
        staged = (
            self._use_staged
            and self.tp_rank == 0
            and n_tok > 0
            and x.dim() == 2
            and not torch.cuda.is_current_stream_capturing()
            and n_tok
            <= int(getattr(self.kt_config, "chunked_prefill_size", None) or 8192)
        )

        # Step 1: Submit CPU expert computation (non-blocking)
        # staged path: copy to shared staging buffer on main stream, then submit
        # on a dedicated CPU stream so the GPU apply can use the original x freely.
        if staged:
            self._ensure_staged_resources(x)
            _staging = self._shared_staging_buffer.get_slice(n_tok)
            _staging.copy_(x, non_blocking=True)
            self._cpu_stream.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(self._cpu_stream):
                self._submit_with_staged_input(layer, dispatch_output, _staging)
        elif self.tp_rank == 0:
            self.submit(layer, dispatch_output)

        # Step 2: Prepare GPU computation by masking CPU expert IDs
        # CPU expert IDs (>= num_gpu_experts) are set to -1 so GPU kernel skips them
        topk_ids = topk_output.topk_ids
        if self.tp_rank == 0:
            _wz_rec_record(
                self.layer_idx if hasattr(self, "layer_idx") else -1, topk_ids
            )
        if self._wz_mask_gpu is not None and self._wz_ltog_gpu is not None:
            masked_topk_ids = mask_and_remap_expert_ids(
                topk_ids, self._wz_mask_gpu, self._wz_ltog_gpu, self._wz_neg1
            )
        else:
            masked_topk_ids = mask_cpu_expert_ids(topk_ids, self.num_gpu_experts)

        # Create modified dispatch output for GPU computation
        masked_topk_output = topk_output._replace(topk_ids=masked_topk_ids)
        masked_dispatch_output = dispatch_output._replace(
            topk_output=masked_topk_output
        )

        # Step 3: Execute GPU expert computation (any quantization method)
        # This runs in parallel with CPU computation
        if not getattr(self, "_wz_applied", False):  # WZ(sm89) shape probe
            self._wz_applied = True
            _wz_shapes(
                f"apply L{self.layer_idx if hasattr(self, 'layer_idx') else '?'}"
                f" gpu_method={type(self.gpu_method).__name__}",
                "x=",
                x,
                "w13=",
                getattr(layer, "w13_weight", None),
                "w2=",
                getattr(layer, "w2_weight", None),
            )
            _wz_layer_params("layer params", layer)
        gpu_combine_input = self.gpu_method.apply(layer, masked_dispatch_output)

        # Step 4: Synchronize CPU results and merge with GPU results
        output = gpu_combine_input.hidden_states
        if staged:
            with torch.cuda.stream(self._cpu_stream):
                cpu_output = self._sync_with_staged_input(_staging)
                self._sync_done_event.record(self._cpu_stream)
            torch.cuda.current_stream(x.device).wait_event(self._sync_done_event)
            output = output + cpu_output
        elif self.tp_rank == 0:
            cpu_output = self.sync(x)
            output = output + cpu_output

        return StandardCombineInput(hidden_states=output)

    def __getattr__(self, name: str):
        """Delegate attribute access to the wrapped GPU method.

        This allows the wrapper to transparently expose attributes and methods
        from the wrapped GPU quantization method.

        Args:
            name: Attribute name

        Returns:
            Attribute value from gpu_method
        """
        # Avoid infinite recursion for internal attributes
        if name in ("gpu_method", "wrapper", "kt_config"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        return getattr(self.gpu_method, name)
