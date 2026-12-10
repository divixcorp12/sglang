from __future__ import annotations

import logging
import os
from abc import ABC
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Generator, List, Mapping, Optional

import torch
from torch.func import functional_call

from sglang.srt.distributed.naive_distributed import (
    NaiveDistributed,
    get_naive_distributed,
    set_naive_distributed,
)
from sglang.srt.layers.parameter import ModelWeightParameter
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_stream,
)
from sglang.srt.utils import MultiprocessingSerializer, is_pin_memory_available
from sglang.srt.utils.host_shared_memory import (
    HostSharedMemoryManager,
    get_host_shared_memory_manager,
    set_host_shared_memory_manager,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs

_SubmoduleAccessor = Callable[[torch.nn.Module], torch.nn.Module]
_WhitelistParamNamesCreator = Callable[[torch.nn.Module], List[str]]

NVFP4_OFFLOAD_PARAMETER_NAMES = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_blockscale_swizzled",
    "w2_blockscale_swizzled",
)
NVFP4_FILE_PARAMETER_NAMES = NVFP4_OFFLOAD_PARAMETER_NAMES[:4]


def _iter_streamed_nvfp4_parameters(
    module: torch.nn.Module, parameter_names=NVFP4_OFFLOAD_PARAMETER_NAMES
):
    """Yield decoder ModelOpt NVFP4 expert tensors eligible for streaming."""
    for submodule in module.modules():
        quant_method = getattr(submodule, "quant_method", None)
        if type(quant_method).__name__ != "ModelOptNvFp4FusedMoEMethod":
            continue
        if getattr(quant_method, "engine_streamed", False):
            # The native expert engine streams this layer's experts (formats/nvfp4.py): create_weights allocated no
            # expert tensor, so there is nothing to place on the host or bind to expert files.
            continue

        missing = [
            name
            for name in parameter_names
            if name in NVFP4_FILE_PARAMETER_NAMES
            and submodule._parameters.get(name) is None
        ]
        if missing:
            raise RuntimeError(
                "ModelOpt NVFP4 expert module is missing streamable parameters: "
                + ", ".join(missing)
            )
        for name in parameter_names:
            parameter = submodule._parameters.get(name)
            if parameter is not None:
                yield submodule, name, parameter


def copy_to_expert_file(parameter: torch.nn.Parameter, value: torch.Tensor) -> None:
    """Retain a checkpoint mapping while replacing its bytes and runtime view."""
    from sglang.srt.model_loader.file_tensor_cache import FileTensorSpec

    group = parameter._sglang_file_cache_group
    tag = parameter._sglang_file_cache_tag
    loader_spec = next(spec for spec in group.specs if spec.tag == tag)
    runtime_spec = FileTensorSpec(
        tag, tuple(value.shape), tuple(value.stride()), value.dtype
    )
    if (
        runtime_spec.dtype != loader_spec.dtype
        or runtime_spec.nbytes != loader_spec.nbytes
    ):
        raise RuntimeError(
            f"NVFP4 file-cache runtime byte length or dtype mismatch for {tag}"
        )
    mapped = torch.as_strided(
        group.tensors[tag], runtime_spec.shape, runtime_spec.stride
    )
    if value.data_ptr() != mapped.data_ptr() or value.stride() != mapped.stride():
        mapped.copy_(value.detach())
    parameter.data = mapped
    group.tensors[tag] = mapped


class BaseOffloader(ABC):
    def wrap_modules(
        self,
        all_modules_generator: Generator[torch.nn.Module, None, None],
        submodule_accessor: Optional[_SubmoduleAccessor] = None,
        whitelist_param_names_creator: Optional[_WhitelistParamNamesCreator] = None,
    ):
        return list(all_modules_generator)

    def post_init(self):
        pass

    def abort(self):
        """Release resources held by an unsuccessful model load."""
        pass

    @property
    def forbid_copy_engine_usage(self):
        return False


class NoopOffloader(BaseOffloader):
    pass


# For simplicity use singleton, but can surely support multi instance
_instance: Optional[BaseOffloader] = NoopOffloader()


def get_offloader():
    assert _instance is not None
    return _instance


def set_offloader(instance: BaseOffloader):
    global _instance
    _instance = instance


def create_offloader_from_server_args(
    server_args: ServerArgs,
    model_config: ModelConfig | None = None,
) -> BaseOffloader:
    checkpoint_cache_identity = None
    if model_config is not None:
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            _checkpoint_cache_identity,
        )

        checkpoint_cache_identity = _checkpoint_cache_identity(
            model_config=model_config, server_args=server_args
        )

    offload = get_exec().offload
    if offload.cpu_offload_gb > 0:
        return OffloaderV1(
            cpu_offload_max_bytes=int(offload.cpu_offload_gb * 1024**3),
            checkpoint_cache_identity=checkpoint_cache_identity,
        )
    if offload.offload_group_size > 0:
        assert offload.cpu_offload_gb == 0, (
            "V2 offload does not support cpu_offload_gb yet"
        )
        return OffloaderV2(
            group_size=offload.offload_group_size,
            num_in_group=offload.offload_num_in_group,
            prefetch_step=offload.offload_prefetch_step,
            mode=offload.offload_mode,
        )
    return NoopOffloader()


def _get_offloaded_device_state(module: torch.nn.Module, device: torch.device):
    transferred = {}
    device_state = {}
    for name, value in module.state_dict(keep_vars=True).items():
        key = id(value)
        if key not in transferred:
            transferred[key] = value.detach().to(device, non_blocking=True)
        device_state[name] = transferred[key]
    return device_state


def _get_resident_parameter_ids(module: torch.nn.Module):
    # functional_call only replaces registered parameters and buffers, so cached
    # tensors held as ordinary attributes need their backing weights to stay put.
    resident = set()
    for owner in module.modules():
        # MLA post_load_weights derives w_kc/w_vc from kv_b_proj weights on
        # their current device. These attributes already exist before loading.
        projection = getattr(owner, "kv_b_proj", None)
        if (
            isinstance(projection, torch.nn.Module)
            and hasattr(owner, "w_kc")
            and hasattr(owner, "w_vc")
        ):
            resident.update(id(parameter) for parameter in projection.parameters())
        # KDA caches a storage-sharing view of qkv_conv1d.weight in conv_weights
        # during construction. Offloading the weight would leave that view stale.
        projection = getattr(owner, "qkv_conv1d", None)
        attention = getattr(owner, "attn", None)
        if isinstance(projection, torch.nn.Module) and isinstance(
            attention, torch.nn.Module
        ):
            weight = getattr(projection, "weight", None)
            cached = getattr(attention, "conv_weights", None)
            if (
                isinstance(weight, torch.nn.Parameter)
                and isinstance(cached, torch.Tensor)
                and cached.device == weight.device
            ):
                weight_storage = weight.untyped_storage()
                cached_storage = cached.untyped_storage()
                if (
                    weight_storage.nbytes() > 0
                    and weight_storage.data_ptr() != 0
                    and weight_storage.nbytes() == cached_storage.nbytes()
                    and weight_storage.data_ptr() == cached_storage.data_ptr()
                ):
                    resident.add(id(weight))
    return resident


class OffloaderV1(BaseOffloader):
    def __init__(
        self,
        cpu_offload_max_bytes: int,
        checkpoint_cache_identity: Mapping[str, Any] | None = None,
    ):
        self._cpu_offload_bytes = 0
        self._cpu_offload_max_bytes = cpu_offload_max_bytes
        self.checkpoint_cache_identity = MappingProxyType(
            dict(checkpoint_cache_identity or {})
        )
        self._expert_file_groups = {}
        self._expert_file_coverage = {}

    def _bind_expert_files(self, parameters, directory: str) -> None:
        from sglang.srt.model_loader.file_tensor_cache import (
            FileTensorCacheGroup,
            FileTensorSpec,
        )

        modules = {}
        for submodule, name, parameter in parameters:
            modules.setdefault(submodule, []).append((name, parameter))
        try:
            for submodule, members in modules.items():
                layer_id = submodule.quant_method.moe_runner_config.layer_id
                if layer_id in self._expert_file_groups:
                    raise RuntimeError(f"Duplicate NVFP4 file-cache layer {layer_id}")
                specs = tuple(
                    FileTensorSpec(
                        name,
                        tuple(parameter.shape),
                        tuple(parameter.stride()),
                        parameter.dtype,
                    )
                    for name, parameter in members
                )
                runtime_specs = tuple(
                    FileTensorSpec(
                        spec.tag,
                        spec.shape,
                        torch.empty(
                            spec.shape, device="meta", dtype=spec.dtype
                        ).stride(),
                        spec.dtype,
                    )
                    for spec in specs
                )
                if any(
                    runtime.nbytes != loader.nbytes
                    for runtime, loader in zip(runtime_specs, specs)
                ):
                    raise RuntimeError(
                        "NVFP4 file-cache runtime byte length differs from loader layout"
                    )
                identity = dict(self.checkpoint_cache_identity)
                identity.update(
                    layer_id=layer_id,
                    layout="modelopt_nvfp4_cutlass_runtime_v1",
                    runtime_layout=[
                        dict(
                            tag=spec.tag,
                            shape=list(spec.shape),
                            stride=list(spec.stride),
                            dtype=str(spec.dtype),
                            nbytes=spec.nbytes,
                        )
                        for spec in runtime_specs
                    ],
                    inference_moe_w13_interleaved=getattr(
                        submodule, "inference_moe_w13_interleaved", False
                    ),
                    moe_tp_rank=getattr(submodule, "moe_tp_rank", 0),
                    moe_tp_size=getattr(submodule, "moe_tp_size", 1),
                    moe_ep_rank=getattr(submodule, "moe_ep_rank", 0),
                    moe_ep_size=getattr(submodule, "moe_ep_size", 1),
                    use_flashinfer_trtllm_moe=getattr(
                        submodule, "use_flashinfer_trtllm_moe", False
                    ),
                )
                group = FileTensorCacheGroup.open(
                    directory, "modelopt_nvfp4_experts", identity, specs
                )
                self._expert_file_groups[layer_id] = group
                self._expert_file_coverage[group] = set()
                group._nvfp4_runtime_specs = runtime_specs
                group._nvfp4_runtime_ready = group.cache_hit
                if group.cache_hit:
                    for spec in runtime_specs:
                        group.tensors[spec.tag] = torch.as_strided(
                            group.tensors[spec.tag], spec.shape, spec.stride
                        )
                for name, parameter in members:
                    parameter.data = group.tensors[name]
                    parameter._sglang_skip_device_loading = True
                    parameter._sglang_file_cache_hit = group.cache_hit
                    parameter._sglang_file_cache_group = group
                    parameter._sglang_file_cache_tag = name
                    parameter._sglang_file_cache_offloader = self
        except Exception:
            self.abort()
            raise

    def record_expert_shard(self, parameter, expert_id: int, shard_id: str) -> None:
        """Record a successfully copied checkpoint shard in destination expert space."""
        group = parameter._sglang_file_cache_group
        tag = parameter._sglang_file_cache_tag
        shards = ("w1", "w3") if tag.startswith("w13") else ("w2",)
        if not 0 <= expert_id < group.tensors[tag].shape[0] or shard_id not in shards:
            raise RuntimeError(
                f"Invalid NVFP4 file-cache coverage: {tag}/{expert_id}/{shard_id}"
            )
        self._expert_file_coverage[group].add((tag, expert_id, shard_id))

    def finalize_expert_files(self, layer: torch.nn.Module) -> None:
        """Verify all final views still occupy their verified file mappings."""
        group = layer.w13_weight._sglang_file_cache_group
        for spec in group._nvfp4_runtime_specs:
            parameter = getattr(layer, spec.tag)
            mapped = group.tensors[spec.tag]
            if (
                tuple(parameter.shape) != spec.shape
                or tuple(parameter.stride()) != spec.stride
                or parameter.dtype != spec.dtype
                or parameter.device.type != "cpu"
                or parameter.data_ptr() != mapped.data_ptr()
            ):
                raise RuntimeError(
                    f"NVFP4 file-cache runtime layout mismatch for {spec.tag}"
                )
        group._nvfp4_runtime_ready = True

    def post_init(self):
        """Publish only after all checkpoint copies and postprocessing succeeded."""
        try:
            for layer_id, group in self._expert_file_groups.items():
                if group.cache_hit:
                    continue
                expected = {
                    (spec.tag, expert_id, shard_id)
                    for spec in group.specs
                    for expert_id in range(spec.shape[0])
                    for shard_id in (
                        ("w1", "w3") if spec.tag.startswith("w13") else ("w2",)
                    )
                }
                if self._expert_file_coverage[group] != expected:
                    missing = expected - self._expert_file_coverage[group]
                    raise RuntimeError(
                        f"Incomplete NVFP4 file-cache coverage for layer {layer_id}: "
                        f"{len(missing)} missing shards"
                    )
                if not group._nvfp4_runtime_ready:
                    raise RuntimeError(
                        f"Incomplete NVFP4 file-cache runtime layout for layer {layer_id}"
                    )
            for group in self._expert_file_groups.values():
                if group.cache_hit:
                    group.close()
                else:
                    group.complete()
        except Exception:
            self.abort()
            raise

    def abort(self):
        """Invalidate unfinished groups and release every cache lock."""
        for group in self._expert_file_groups.values():
            try:
                group.abort()
            except Exception:
                logger.exception("Could not abort NVFP4 expert file-cache group")

    def wrap_modules(
        self,
        all_modules_generator: Generator[torch.nn.Module, None, None],
        submodule_accessor: Optional[_SubmoduleAccessor] = None,
        whitelist_param_names_creator: Optional[_WhitelistParamNamesCreator] = None,
    ):
        return [self.maybe_offload_to_cpu(module) for module in all_modules_generator]

    def maybe_offload_to_cpu(self, module: torch.nn.Module) -> torch.nn.Module:
        from sglang.srt.layers.moe.expert_engine.config import stream_config

        config = stream_config()
        if config.enabled:
            directory = config.tiers.file_cache_dir
            names = (
                NVFP4_FILE_PARAMETER_NAMES
                if directory
                else NVFP4_OFFLOAD_PARAMETER_NAMES
            )
            parameters = list(_iter_streamed_nvfp4_parameters(module, names))
            if not parameters:
                return module

            required_bytes = sum(
                parameter.numel() * parameter.element_size()
                for _, _, parameter in parameters
            )
            remaining_bytes = self._cpu_offload_max_bytes - self._cpu_offload_bytes
            if required_bytes > remaining_bytes:
                raise RuntimeError(
                    "--cpu-offload-gb cannot fit a complete ModelOpt NVFP4 expert "
                    f"module: requires {required_bytes} bytes with "
                    f"{max(remaining_bytes, 0)} bytes remaining"
                )
            if directory:
                self._bind_expert_files(parameters, directory)
                self._cpu_offload_bytes += required_bytes
                return module
            for _, _, parameter in parameters:
                cpu_data = torch.empty_strided(
                    size=parameter.data.size(),
                    stride=parameter.data.stride(),
                    dtype=parameter.data.dtype,
                    layout=parameter.data.layout,
                    device="cpu",
                    pin_memory=False,
                )
                cpu_data.copy_(parameter.data)
                parameter.data = cpu_data
                parameter._sglang_skip_device_loading = True
            self._cpu_offload_bytes += required_bytes
            logger.info(
                "[offloader] stored %.1f MiB of ModelOpt NVFP4 expert tensors "
                "(total %.1f MiB)",
                required_bytes / 1024**2,
                self._cpu_offload_bytes / 1024**2,
            )
            return module

        if (params := next(module.parameters(), None)) is None:
            return module

        device = params.device

        if device == torch.device("cpu"):
            return module

        if self._cpu_offload_bytes >= self._cpu_offload_max_bytes:
            return module

        pin_memory = is_pin_memory_available()
        # offload parameters to CPU
        # use pin_memory if possible, which helps cudagraph capture speed
        offloaded_parameters = False
        resident_parameter_ids = _get_resident_parameter_ids(module)
        for p in module.parameters():
            if id(p) in resident_parameter_ids:
                continue
            if self._cpu_offload_bytes >= self._cpu_offload_max_bytes:
                # we use per-parameter offloading
                # one module might have some parameters offloaded and some not
                break

            # `torch.empty_like` does not support `pin_memory` argument
            cpu_data = torch.empty_strided(
                size=p.data.size(),
                stride=p.data.stride(),
                dtype=p.data.dtype,
                layout=p.data.layout,
                device="cpu",
                pin_memory=pin_memory,
            )
            cpu_data.copy_(p.data)
            p.data = cpu_data
            self._cpu_offload_bytes += p.data.numel() * p.data.element_size()
            offloaded_parameters = True

        if offloaded_parameters:
            original_forward = module.forward

            def forward(*args, **kwargs):
                module.forward = original_forward
                device_state = _get_offloaded_device_state(module, device)
                output = functional_call(module, device_state, args=args, kwargs=kwargs)
                module.forward = forward
                return output

            module.forward = forward

        return module


class OffloaderV2(BaseOffloader):
    def __init__(
        self,
        group_size: int,
        num_in_group: int,
        prefetch_step: int,
        mode: str,
    ):
        parallel = get_parallel()
        dp_rank, num_dp_ranks = parallel.dp_rank, parallel.num_dp_ranks
        self.group_size = group_size
        self.num_in_group = num_in_group
        self.prefetch_step = prefetch_step
        self.mode = mode

        run_id = os.environ["SGLANG_RUN_ID"]

        # Temporarily init inside Offloader, can move if other modules also need this
        if self.mode in {"sharded_gpu", "shm_cpu"}:
            assert get_parallel().tp_size == 1, "not yet support tp_size!=1"
            set_naive_distributed(
                NaiveDistributed(
                    rank=dp_rank,
                    world_size=num_dp_ranks,
                    rendezvous=f"/tmp/{run_id}",
                )
            )
        if self.mode in {"shm_cpu"}:
            set_host_shared_memory_manager(
                HostSharedMemoryManager(
                    base_name=run_id,
                )
            )

        self.offloaders = []

    def wrap_modules(
        self,
        all_modules_generator: Generator[torch.nn.Module, None, None],
        submodule_accessor: Optional[_SubmoduleAccessor] = None,
        whitelist_param_names_creator: Optional[_WhitelistParamNamesCreator] = None,
    ):
        assert len(self.offloaders) == 0, "should only call wrap_modules once"

        # The offloader's async prefetch/offload copies run on their own
        # stream — sharing the models' "alt" overlap stream would serialize
        # unrelated copy and compute work.
        alt_stream = get_stream("offload")

        all_modules = []
        offload_submodules = []
        for module_index, module in enumerate(all_modules_generator):
            all_modules.append(module)
            if module_index % self.group_size >= self.group_size - self.num_in_group:
                submodule = submodule_accessor(module)
                whitelist_param_names = whitelist_param_names_creator(submodule)
                logger.info(
                    f"[offloader] offload {module_index=} submodule={type(submodule)} params={whitelist_param_names} memory_allocated={torch.cuda.memory_allocated()}"
                )
                offload_submodules.append(submodule)
                self.offloaders.append(
                    _ModuleOffloader(
                        mode=self.mode,
                        module=submodule,
                        alt_stream=alt_stream,
                        whitelist_param_names=whitelist_param_names,
                    )
                )

        graph_onload = _BreakableGraphOnload(
            offloaders=self.offloaders,
            prefetch_step=self.prefetch_step,
            alt_stream=alt_stream,
        )
        for index, module in enumerate(offload_submodules):
            _hook_module_forward_for_offloader(
                index=index,
                module=module,
                offloaders=self.offloaders,
                prefetch_step=self.prefetch_step,
                graph_onload=graph_onload,
            )

        return all_modules

    def post_init(self):
        for offloader in self.offloaders:
            offloader.post_init()

        for i in range(self.prefetch_step):
            self.offloaders[i].start_onload()

    @property
    def forbid_copy_engine_usage(self):
        return self.mode == "cpu"


def _hook_module_forward_for_offloader(
    index, module, offloaders, prefetch_step, graph_onload: _BreakableGraphOnload
):
    following = (index + prefetch_step) % len(offloaders)

    def _on_forward_end():
        if graph_onload.capturing():
            graph_onload.start(following)
            return
        offloaders[following].start_onload()
        offloaders[index].offload()

    def _get_parameter_and_buffer_dicts():
        if graph_onload.capturing():
            graph_onload.wait(index)
            return graph_onload.device_tensors(index)
        return offloaders[index].wait_and_get_device_tensors()

    _hook_module_forward_raw(
        module,
        on_forward_end=_on_forward_end,
        get_parameter_and_buffer_dicts=_get_parameter_and_buffer_dicts,
    )


def _hook_module_forward_raw(module, on_forward_end, get_parameter_and_buffer_dicts):
    original_forward = module.forward

    def forward(*args, **kwargs):
        module.forward = original_forward
        output = functional_call(
            module, get_parameter_and_buffer_dicts(), args=args, kwargs=kwargs
        )
        on_forward_end()
        module.forward = forward
        return output

    module.forward = forward



class _BreakableGraphOnload:
    """V2's onloads inside a breakable CUDA graph capture.

    Captured, an onload would be a memcpy inside a segment, and the next eager break (a CPU expert call) would wait
    for it. Here each onload is an eager break instead: on every replay it copies the pinned host weights on the
    offload stream into one of ``prefetch_step + 1`` static device buffers and records an event, which a second
    break makes the replay stream wait on just before the module's forward. The copy overlaps whatever runs eagerly
    in between, as V2's eager path does. Only mode "cpu" (pinned host copies) is supported.
    """

    _ALIGN = 256

    def __init__(self, offloaders: List["_ModuleOffloader"], prefetch_step: int, alt_stream: torch.cuda.Stream):
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            eager_on_graph,
            is_in_breakable_cuda_graph,
        )

        self._offloaders = offloaders
        self._alt_stream = alt_stream
        self._is_in_breakable_cuda_graph = is_in_breakable_cuda_graph
        count = len(offloaders)
        # Offloader j's copy starts once offloader j - prefetch_step has run, so it may reuse that one's buffer but
        # none of the prefetch_step - 1 in between, which are loaded and waiting (cyclically: the last ones prefetch
        # the next forward's first). The smallest ring of j % ring that keeps them apart; count buffers always do.
        ring = min(prefetch_step + 1, count)
        while any(
            j % ring == ((j - back) % count) % ring
            for j in range(count)
            for back in range(1, min(prefetch_step, count))
        ):
            ring += 1
        self._slot = [j % ring for j in range(count)]
        self._events = [torch.cuda.Event() for _ in range(count)]
        self._buffers: Optional[List[torch.Tensor]] = None
        self._views: List[dict] = []
        self.start = eager_on_graph(self._start)
        self.wait = eager_on_graph(self._wait)

    def capturing(self) -> bool:
        return self._is_in_breakable_cuda_graph() and torch.cuda.is_current_stream_capturing()

    def device_tensors(self, index: int) -> dict:
        """The static device views a captured forward of offloader ``index``'s module reads."""
        self._ensure_buffers()
        return self._views[index]

    def _host_params(self, index: int) -> dict:
        offloader = self._offloaders[index]
        for param_offloader in offloader._param_offloaders.values():
            if not isinstance(param_offloader, _CpuParamOffloader):
                raise NotImplementedError(
                    f"breakable CUDA graph offload supports mode 'cpu' only, not {offloader.mode!r}"
                )
        return {name: p._param.data for name, p in offloader._param_offloaders.items()}

    def _ensure_buffers(self) -> None:
        # Allocated outside any capture (the first break that needs them), so they are not graph-pool memory.
        if self._buffers is not None:
            return
        assert not torch.cuda.is_current_stream_capturing()
        layouts = []
        for index in range(len(self._offloaders)):
            offset, layout = 0, {}
            for name, host in self._host_params(index).items():
                layout[name] = (offset, host)
                offset += -(-host.numel() * host.element_size() // self._ALIGN) * self._ALIGN
            layouts.append((offset, layout))
        sizes = [0] * (max(self._slot) + 1)
        for index, (nbytes, _) in enumerate(layouts):
            sizes[self._slot[index]] = max(sizes[self._slot[index]], nbytes)
        device = self._offloaders[0].device
        self._buffers = [torch.empty(size, dtype=torch.uint8, device=device) for size in sizes]
        for index, (_, layout) in enumerate(layouts):
            buffer = self._buffers[self._slot[index]]
            self._views.append(
                {
                    name: buffer[offset : offset + host.numel() * host.element_size()]
                    .view(host.dtype)
                    .view(host.shape)
                    for name, (offset, host) in layout.items()
                }
            )

    def _start(self, index: int) -> None:
        self._ensure_buffers()
        hosts = self._host_params(index)
        # The buffer may hold the weights of a module the replay stream has queued but not yet run.
        self._alt_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._alt_stream):
            for name, view in self._views[index].items():
                view.copy_(hosts[name], non_blocking=True)
            self._events[index].record()

    def _wait(self, index: int) -> None:
        self._ensure_buffers()
        torch.cuda.current_stream().wait_event(self._events[index])


class _ModuleOffloader(ABC):
    def __init__(
        self,
        mode: str,
        module: torch.nn.Module,
        alt_stream: torch.cuda.Stream,
        whitelist_param_names: List[str],
    ):
        self.mode = mode
        self.module = module
        self.device = next(module.parameters()).device
        self.alt_stream = alt_stream

        assert self.device != torch.device("cpu"), (
            "not handled device=cpu case yet (should skip this tensor)"
        )

        self._device_tensors = None
        self._load_event = None

        param_dict = dict(self.module.named_parameters())
        assert all(name in param_dict for name in whitelist_param_names), (
            f"{whitelist_param_names=} {list(param_dict.keys())=}"
        )

        self._param_offloaders = {
            name: _BaseParamOffloader.create(mode, module=module, param_name=name)
            for name in whitelist_param_names
        }

    def post_init(self):
        for name, param_offloader in self._param_offloaders.items():
            param_offloader.post_init()

    def start_onload(self):
        if torch.cuda.is_current_stream_capturing():
            self._device_tensors = self._create_device_tensors()
            self._load_event = None
            return
        self.alt_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.alt_stream):
            self._device_tensors = self._create_device_tensors()
            self._load_event = torch.cuda.Event()
            self._load_event.record()

    def offload(self):
        self._device_tensors = None
        self._load_event = None

    def wait_and_get_device_tensors(self):
        assert self._device_tensors is not None
        if torch.cuda.is_current_stream_capturing():
            if self._load_event is not None:
                self._device_tensors = self._create_device_tensors()
                self._load_event = None
            return self._device_tensors
        if self._load_event is not None:
            self._load_event.wait()
        return self._device_tensors

    def _create_device_tensors(self):
        return {k: v.create_device_tensor() for k, v in self._param_offloaders.items()}


class _BaseParamOffloader(ABC):
    @staticmethod
    def create(mode: str, **kwargs) -> "_BaseParamOffloader":
        return {
            "meta": _MetaParamOffloader,
            "cpu": _CpuParamOffloader,
            "shm_cpu": _ShmCpuParamOffloader,
            "sharded_gpu": _ShardedGpuParamOffloader,
        }[mode](**kwargs)

    def __init__(self, module, param_name):
        self._module = module
        self._param_name = param_name

    @property
    def _param(self):
        return getattr(self._module, self._param_name)

    def post_init(self):
        pass

    def create_device_tensor(self):
        raise NotImplementedError


class _MetaParamOffloader(_BaseParamOffloader):
    """Usually used for debugging."""

    def __init__(self, module, param_name):
        super().__init__(module, param_name)
        _move_param_to_meta(module, param_name)

    def create_device_tensor(self):
        return torch.empty_like(self._param.data, device="cuda")


class _CpuParamOffloader(_BaseParamOffloader):
    def __init__(self, module, param_name):
        super().__init__(module, param_name)
        _move_param_to_cpu(self._param, pin_memory=True)

    def create_device_tensor(self):
        return self._param.to("cuda", non_blocking=True)


class _ShmCpuParamOffloader(_BaseParamOffloader):
    def __init__(self, module, param_name):
        super().__init__(module, param_name)
        self._rank = get_naive_distributed().get_rank()
        self._world_size = get_naive_distributed().get_world_size()

        assert get_parallel().tp_size == 1, "not yet support tp_size!=1"
        assert self._param.data.is_contiguous(), (
            f"not yet support non-contiguous tensor {self._param.shape=} {self._param.stride()=}"
        )

        self.shm_cpu_data = get_host_shared_memory_manager().malloc(
            shape=self._param.shape, dtype=self._param.dtype
        )

        if self._rank == 0:
            self.shm_cpu_data.copy_(self._param.data.to("cpu"))
            self._param.data = self.shm_cpu_data
        else:
            _move_param_to_meta(self._module, self._param_name)
        get_naive_distributed().barrier()

    def post_init(self):
        if self._rank == 0:
            assert self.shm_cpu_data.data_ptr() == self._param.data.data_ptr(), (
                f"{self.shm_cpu_data.data_ptr()=} {self._param.data.data_ptr()=} {self.shm_cpu_data=} {self._param.data=}"
            )

        _move_param_to_meta(self._module, self._param_name)

    def create_device_tensor(self):
        return self.shm_cpu_data.to("cuda", non_blocking=True)


def update_param(param, new_tensor):
    """Update parameter while keeping properties needed by Offloader (e.g. pinned host memory)."""

    if param.device == new_tensor.device:
        param.data = new_tensor
    else:
        assert param.device == torch.device("cpu"), (
            f"{param.device=} {new_tensor.device=}"
        )
        param.data = _create_cpu_data(new_tensor, pin_memory=True)


def _move_param_to_cpu(param, pin_memory: bool):
    param.data = _create_cpu_data(param.data, pin_memory=pin_memory)


def _create_cpu_data(data, pin_memory: bool):
    cpu_data = _empty_strided_like(
        data,
        device="cpu",
        pin_memory=pin_memory,
    )
    cpu_data.copy_(data)
    return cpu_data


def _move_param_to_meta(module, param_name):
    old_param = getattr(module, param_name)
    old_param_type = type(old_param)

    new_data = old_param.data.to("meta")

    if old_param_type == ModelWeightParameter:
        # manually checked how `w13_weight` and `w2_weight` are constructed
        new_param = ModelWeightParameter(
            data=new_data,
            **{
                k: getattr(old_param, k)
                for k in ["input_dim", "output_dim", "weight_loader"]
            },
        )
    elif old_param_type == torch.nn.Parameter:
        new_param = torch.nn.Parameter(
            data=new_data,
            requires_grad=False,
        )
        if hasattr(old_param, "weight_loader"):
            new_param.weight_loader = old_param.weight_loader
        else:
            new_param.weight_loader = lambda *args, **kwargs: None
    else:
        raise ValueError(f"Unknown {old_param_type=} {old_param=}")

    setattr(module, param_name, new_param)


def _empty_strided_like(x: torch.Tensor, device, pin_memory=False):
    return torch.empty_strided(
        size=x.size(),
        stride=x.stride(),
        dtype=x.dtype,
        layout=x.layout,
        device=device,
        pin_memory=pin_memory,
    )


# ----------------------------------------- ShardedGpu ------------------------------------------------------


# TODO unify with ShmCpu mode
class _ShardedGpuParamOffloader(_BaseParamOffloader):
    def __init__(self, module, param_name):
        super().__init__(module, param_name)
        self._rank = get_naive_distributed().get_rank()
        self._world_size = get_naive_distributed().get_world_size()

        assert get_parallel().tp_size == 1, "not yet support tp_size!=1"
        assert self._param.data.is_contiguous(), (
            f"not yet support non-contiguous tensor {self._param.shape=} {self._param.stride()=}"
        )

        if self._rank == 0:
            _move_param_to_cpu(self._param, pin_memory=True)
        else:
            _move_param_to_meta(self._module, self._param_name)

        self.sharded_param_handles = None

    def post_init(self):
        # check again since it may be changed
        assert self._param.data.is_contiguous(), (
            f"not yet support non-contiguous tensor {self._param.shape=} {self._param.stride()=}"
        )

        scatter_src = self._param.data

        logger.info(
            f"[offloader] post_init {scatter_src.nbytes=} {scatter_src.dtype=} {scatter_src.shape=} {torch.cuda.memory_allocated()=}"
        )

        if self._rank == 0:
            scatter_src = scatter_src.to("cuda")
        scatter_list = _even_chunk(scatter_src, self._world_size)

        sharded_param = torch.empty(
            scatter_list[0].shape, dtype=scatter_list[0].dtype, device="cuda"
        )
        self.sharded_param_handles = _create_shared_buffer_tensors(
            local_tensor=sharded_param
        )

        get_naive_distributed().scatter(
            sharded_param, scatter_list if self._rank == 0 else None
        )

        _move_param_to_meta(self._module, self._param_name)

    def create_device_tensor(self):
        output = _empty_strided_like(self._param, device="cuda")
        output_chunks = output.chunk(self._world_size)

        for index in range(self._world_size):
            src_rank = (self._rank + index) % self._world_size
            src_buf = self.sharded_param_handles[src_rank]
            output_chunks[src_rank].copy_(src_buf)

        return output


def _even_chunk(x: torch.Tensor, chunks: int):
    assert x.shape[0] % chunks == 0, f"{x.shape=} {chunks=}"
    return list(x.chunk(chunks))


def _create_shared_buffer_tensors(local_tensor: torch.Tensor) -> List[torch.Tensor]:
    self_rank = get_naive_distributed().get_rank()
    world_size = get_naive_distributed().get_world_size()

    object_list = get_naive_distributed().all_gather_object(
        dict(
            dup_serialized_local_tensor=[
                (
                    None
                    if interesting_rank == self_rank
                    else MultiprocessingSerializer.serialize(local_tensor)
                )
                for interesting_rank in range(world_size)
            ]
        )
    )

    output_tensors = []
    for output_rank in range(world_size):
        remote_serialized_tensor = object_list[output_rank][
            "dup_serialized_local_tensor"
        ][self_rank]
        if output_rank == self_rank:
            assert remote_serialized_tensor is None
            output_tensors.append(local_tensor)
        else:
            output_tensors.append(
                MultiprocessingSerializer.deserialize(remote_serialized_tensor)
            )

    return output_tensors
