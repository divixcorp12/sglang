"""Host work as eager breaks of a breakable CUDA graph: the GPTQ INT3 CPU expert call and V2's offload copies.

Both replay bit-identically to the eager path with new inputs on every replay.
"""

import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _capture(forward):
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        enable_breakable_cuda_graph,
    )

    graph = BreakableCUDAGraph()
    with enable_breakable_cuda_graph():
        with BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()):
            output = forward()
    return graph, output


def _replay(graph):
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        enable_breakable_cuda_graph,
    )

    with enable_breakable_cuda_graph():
        graph.replay()
    torch.cuda.synchronize()


def _int3_runtime(*, slots, forward):
    """GptqInt3Runtime's surface as a layer cache uses it, around a stand-in kernel ``forward(x, slot_ids, w, out)``."""
    landed = [0]
    gate = threading.Condition()

    def land(ticket):
        with gate:
            landed[0] = ticket
            gate.notify_all()

    def call(hidden, intermediate, capacity, limit, ptrs, sizes, x, slot_ids, w, out, late, ticket):
        if late.numel():
            with gate:
                assert gate.wait_for(lambda: landed[0] == ticket, timeout=60)
        forward(x, slot_ids, w, out)

    def load_into(layer, expert, planes):
        # The expert's id is written into its slot, where the stand-in kernel reads it back.
        for plane in planes.values():
            plane.fill_(expert)

    return SimpleNamespace(
        experts_per_layer=slots,
        caches={},
        max_rows=4096,
        max_routes=8,
        native=SimpleNamespace(forward=call, land=land),
        reader=SimpleNamespace(load_into=load_into),
        pool=ThreadPoolExecutor(max_workers=2),
        no_late=torch.empty(0, dtype=torch.uint8),
        next_ticket=itertools.count(1).__next__,
        record_loads=lambda count, seconds: None,
        record_forward=lambda rows, experts, seconds: None,
        record_layer=lambda rows, entered, copied, computed, left: None,
    )


def test_int3_cpu_experts_break_reads_each_replays_routes_and_hidden_states(monkeypatch):
    """The CPU expert call is a break that reads the replay's own hidden states and routes, given as the model gives
    them (a StandardTopKOutput, which a break would otherwise see as a plain tuple), and returns the eager bits."""
    from sglang.srt.layers.moe.cpu_experts import gptq_int3_moe
    from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    h, i, num_experts, k, rows = 256, 128, 24, 8, 4

    def forward(x, slot_ids, w, out):
        tag = experts.cache.slabs[SLAB_NAMES[0]][:, 0, 0].to(torch.float32)
        valid = slot_ids >= 0
        scale = torch.where(valid, w * (tag[slot_ids.clamp(min=0).long()] + 1), torch.zeros_like(w))
        out.copy_(scale.sum(1, keepdim=True) * x.float())

    runtime = _int3_runtime(slots=32, forward=forward)
    monkeypatch.setattr(gptq_int3_moe, "gptq_int3_runtime", lambda config: runtime)
    experts = gptq_int3_moe.GptqInt3CpuExperts(
        config=None, layer_id=1, num_experts=num_experts, top_k=k, hidden_size=h, intermediate_size=i
    )
    g = torch.Generator().manual_seed(5)

    def inputs():
        ids = torch.stack([torch.randperm(num_experts, generator=g)[:k] for _ in range(rows)])
        return torch.randn((rows, h), generator=g).bfloat16(), ids, torch.rand((rows, k), generator=g)

    x, ids, weights = (t.cuda() for t in inputs())
    logits = torch.zeros((rows, num_experts), device="cuda")

    def model():
        hidden = x * 2
        routed = experts(hidden, StandardTopKOutput(weights * 1, ids + 0, logits))
        return routed + 1

    graph, output = _capture(model)
    assert len(graph._break_fns) == 1
    for _ in range(3):
        new_x, new_ids, new_weights = inputs()
        x.copy_(new_x)
        ids.copy_(new_ids)
        weights.copy_(new_weights)
        _replay(graph)
        assert torch.equal(output, model())


def test_offloaded_modules_onload_in_breaks_and_replay_the_eager_bits():
    """Under a breakable capture V2's copies run in eager breaks (one onload and one wait per module) into a ring of
    static buffers that wraps around the forward; a buffer reused too early or a lost wait gives another module's
    weights. Eager forwards between replays keep V2's own path."""
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph
    from sglang.srt.utils import offloader as offload

    count, prefetch_step, width = 5, 2, 64
    torch.manual_seed(0)
    modules = [torch.nn.Linear(width, width, bias=False).cuda() for _ in range(count)]
    stream = torch.cuda.Stream()
    offloaders = [
        offload._ModuleOffloader(mode="cpu", module=m, alt_stream=stream, whitelist_param_names=["weight"])
        for m in modules
    ]
    graph_onload = offload._BreakableGraphOnload(offloaders=offloaders, prefetch_step=prefetch_step, alt_stream=stream)
    for index, module in enumerate(modules):
        offload._hook_module_forward_for_offloader(
            index=index,
            module=module,
            offloaders=offloaders,
            prefetch_step=prefetch_step,
            graph_onload=graph_onload,
        )
    for offloader in offloaders:
        offloader.post_init()
    for index in range(prefetch_step):
        offloaders[index].start_onload()

    @eager_on_graph
    def on_host(t):
        return (t.to("cpu") * 0.5).to("cuda")

    x = torch.randn((4, width), device="cuda")

    def model():
        h = x
        for module in modules:
            h = on_host(module(h))
        return h

    expected = model()
    graph, output = _capture(model)
    assert len(graph._break_fns) == 3 * count
    for _ in range(3):
        x.copy_(torch.randn_like(x))
        _replay(graph)
        replayed = output.clone()
        assert torch.equal(replayed, model())
        assert not torch.equal(replayed, expected)
