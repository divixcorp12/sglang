"""Host work as eager breaks of a breakable CUDA graph: V2's offload copies.

They replay bit-identically to the eager path with new inputs on every replay.
"""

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
