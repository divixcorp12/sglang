"""One DFLY draft step with the real drafter and the real target's shared modules.

The embedding and the EXL3 LM head are the serving module types, loaded from the
target checkpoint; no server or target backbone runs. The hidden state and the
context latents are random, so this proves a finite step, not acceptance.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors import safe_open

import sglang
from sglang.srt.speculative.dfly_components.dfly_config import DFlySpec
from sglang.srt.speculative.dfly_components.dfly_exl3 import DFlyExl3Experts
from sglang.srt.speculative.dfly_components.dfly_graph import (
    DFlyDraftGraphs,
    DFlyDraftInputs,
)
from sglang.srt.speculative.dfly_components.dfly_loader import load_dfly_draft
from sglang.srt.speculative.dfly_components.dfly_proposer import DFlyBlockProposer
from sglang.test.test_utils import CustomTestCase

REPO = Path(__file__).resolve().parents[3]
CHECKPOINT = Path("/mnt/nvme0/dsv41-1214/dfly2-b6")

# Anchors (committed lengths) of a long context and of one shorter than the window.
ANCHORS = (700, 5)
BONUS_TOKENS = (1000, 2000)

# DSpark's draft experts under DFly's names: the real geometry, the wrong weights.
STANDIN_EXPERTS = Path("/data/models/slang/nvfp4-work/dfly-exl3/standin-mtp")


def _recipe():
    """The serving recipe, for the target path and the EXL3 build settings."""
    path = REPO / "benchmarks/dsv41_baseline/arm_env.py"
    spec = importlib.util.spec_from_file_location("dsv41_arm_env", path)
    assert spec is not None and spec.loader is not None, f"cannot import {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The CPU expert kernel needs the recipe's compiler, and the toolchain keeps the
# first CXX it reads: set it before any test builds a module.
if os.path.isfile(_recipe().EXL3_CPU_CXX):
    os.environ.setdefault("CXX", _recipe().EXL3_CPU_CXX)


def _target_tensors(target: Path) -> dict:
    """The target's embedding and LM head tensors, under the model's names."""
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

    tensors = {}
    for shard in sorted(target.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                name = DeepseekV4ForCausalLM.remap_weight_name_to_dpsk_hf_format(key)
                if name == "model.embed_tokens.weight" or name.startswith("lm_head."):
                    tensors[name] = f.get_tensor(key)
    return tensors


def _load_shared_modules(target: Path):
    from sglang.srt.layers.quantization.exl3 import Exl3Config
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    config = json.loads((target / "config.json").read_text())
    quant_config = Exl3Config.from_config(config["quantization_config"])
    text_config = config["text_config"]
    sizes = (text_config["vocab_size"], text_config["hidden_size"])
    with torch.device("cuda"):
        embed_tokens = VocabParallelEmbedding(
            *sizes,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="model.embed_tokens",
        )
        lm_head = ParallelLMHead(
            *sizes,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="lm_head",
        )

    tensors = _target_tensors(target)
    weight = tensors.pop("model.embed_tokens.weight")
    embed_tokens.weight.weight_loader(embed_tokens.weight, weight.cuda())
    for name, tensor in tensors.items():
        param = lm_head.get_parameter(name.removeprefix("lm_head."))
        param.weight_loader(param, tensor.cuda())
    for module in (embed_tokens, lm_head):
        module.quant_method.process_weights_after_loading(module)
    return embed_tokens, lm_head


def _run_identity() -> dict:
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {
        "commit": commit,
        "worktree": str(REPO),
        "argv": sys.argv,
        "interpreter": sys.executable,
        "sglang_path": sglang.__file__,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "affinity": sorted(os.sched_getaffinity(0)),
    }


def _emit(name: str, record: dict) -> None:
    path = Path(tempfile.mkdtemp(prefix="f220-dfly-")) / name
    path.write_text(json.dumps({**_run_identity(), **record}, indent=1))
    print(path.read_text())
    print(f"F220_ARTIFACT {path}")


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestDFlyRealDraftStep(CustomTestCase):
    expert_path = None

    @classmethod
    def setUpClass(cls):
        from sglang.test.layer_ut_utils import init_single_process_dist

        recipe = _recipe()
        target = Path(recipe.MODEL_PATH)
        assert CHECKPOINT.is_dir(), f"{CHECKPOINT} is not available"
        assert target.is_dir(), f"{target} is not available"
        environment = mock.patch.dict(
            os.environ,
            {
                "SGLANG_EXL3_SRC": os.environ.get("SGLANG_EXL3_SRC", recipe.EXL3_SRC),
                "SGLANG_EXL3_BUILD_DIR": os.environ.get(
                    "SGLANG_EXL3_BUILD_DIR", recipe.EXL3_BUILD_DIR
                ),
            },
        )
        environment.start()
        cls.addClassCleanup(environment.stop)
        init_single_process_dist()

        cls.spec = DFlySpec.from_config(
            json.loads((CHECKPOINT / "config.json").read_text())
        )
        cls.embed_tokens, cls.lm_head = _load_shared_modules(target)
        cls.model = load_dfly_draft(
            str(CHECKPOINT),
            cls.spec,
            torch.device("cuda"),
            expert_path=cls.expert_path,
        )
        cls.model.attach_shared_modules(cls.embed_tokens, cls.lm_head)

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.embed_tokens, cls.lm_head
        torch.cuda.empty_cache()

    def test_draft_block_produces_finite_logits_through_the_target_head(self):
        spec = self.spec
        batch = len(ANCHORS)
        generator = torch.Generator(device="cuda").manual_seed(0)

        def randn(*shape):
            values = torch.randn(shape, generator=generator, device="cuda")
            return values.bfloat16()

        num_keys = spec.window_size + spec.index_topk
        context_keys = randn(batch, spec.num_layers, num_keys, spec.head_dim)
        context_mask = torch.zeros(
            batch, spec.num_layers, num_keys, dtype=torch.bool, device="cuda"
        )
        context_mask[0] = True
        context_mask[1, :, : ANCHORS[1]] = True
        slots, slot_logits = [], []

        def sample_fn(*, logits, slot):
            slots.append(slot)
            slot_logits.append(logits.detach().float().clone())
            return logits.argmax(dim=-1)

        self.assertIs(self.model.embed_tokens, self.embed_tokens)
        self.assertIs(self.model.lm_head, self.lm_head)
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()

        with torch.inference_mode():
            draft_tokens, corrected_logits = self.model.draft_block(
                torch.tensor(BONUS_TOKENS, device="cuda"),
                randn(batch, spec.hidden_size),
                torch.tensor(ANCHORS, device="cuda"),
                context_keys,
                context_mask,
                sample_fn,
            )

        num_drafts = spec.block_size - 1
        finite = bool(torch.isfinite(corrected_logits).all())
        _emit(
            "finite_step.json",
            {
                "finite_logits": finite,
                "max_abs_logit": float(corrected_logits.float().abs().max()),
                "draft_tokens": draft_tokens.tolist(),
                "step_peak_bytes": torch.cuda.max_memory_allocated() - before,
            },
        )
        self.assertEqual(slots, list(range(1, spec.block_size)))
        self.assertEqual(tuple(draft_tokens.shape), (batch, num_drafts))
        self.assertEqual(
            tuple(corrected_logits.shape), (batch, num_drafts, spec.vocab_size)
        )
        self.assertTrue(finite)
        for logits in slot_logits:
            self.assertTrue(bool(torch.isfinite(logits).all()))
            # An unloaded or zeroed head gives one value for the whole vocabulary.
            self.assertTrue(bool((logits.std(dim=-1) > 0).all()))
        self.assertTrue(
            bool(((draft_tokens >= 0) & (draft_tokens < spec.vocab_size)).all())
        )

    def test_a_graph_replay_equals_the_eager_block_through_the_target_head(self):
        """The EXL3 head and the shared embedding are recorded with the drafter."""
        spec = self.spec
        proposer = DFlyBlockProposer(
            draft_model=self.model,
            state=mock.Mock(),
            gather_context=mock.Mock(),
            context_len=1 << 20,
            random_seed=0,
            device=torch.device("cuda"),
        )
        num_keys = spec.window_size + spec.index_topk

        def random_inputs(seed):
            generator = torch.Generator(device="cuda").manual_seed(seed)

            def randn(*shape):
                values = torch.randn(shape, generator=generator, device="cuda")
                return values.bfloat16()

            return DFlyDraftInputs(
                bonus_tokens=torch.tensor(BONUS_TOKENS, device="cuda") + seed,
                target_hidden=randn(2, spec.hidden_size),
                anchors=torch.tensor(ANCHORS, device="cuda") + seed,
                context_keys=randn(2, spec.num_layers, num_keys, spec.head_dim),
                context_mask=randn(2, spec.num_layers, num_keys) > 0,
                step_temperatures=torch.tensor((0.0, 0.6), device="cuda"),
            )

        self.assertTrue(self.model.can_capture(bs=2))
        graphs = DFlyDraftGraphs(draft_fn=proposer._draft_block)
        self.addCleanup(graphs.release)
        with torch.no_grad():
            graphs.capture(buffers=random_inputs(0), batch_sizes=[2])
            for seed in (1, 2):
                inputs = random_inputs(seed)
                tokens, logits = graphs.run(inputs)
                want_tokens, want_logits = proposer._draft_block(inputs)
                self.assertEqual(tokens.tolist(), want_tokens.tolist())
                self.assertTrue(torch.equal(logits, want_logits))


@unittest.skipUnless(
    torch.cuda.is_available() and STANDIN_EXPERTS.is_dir(),
    "needs a GPU and the stand-in expert directory",
)
class TestDFlyRealDraftStepExl3Experts(TestDFlyRealDraftStep):
    """The same step and replay with every routed expert from an EXL3 directory."""

    expert_path = str(STANDIN_EXPERTS)

    def test_every_expert_is_on_the_gpu_and_counted(self):
        spec = self.spec
        experts = [layer.ffn.routed_experts for layer in self.model.layers]
        self.assertTrue(all(isinstance(e, DFlyExl3Experts) for e in experts))
        held = [t for e in experts for t in e.moe.tensors.values()]
        self.assertTrue(all(tensor.is_cuda for tensor in held))
        # 4 bits a weight, three matrices an expert, plus the fp16 scale vectors.
        weights = 3 * spec.hidden_size * spec.moe_intermediate_size // 2
        vectors = 3 * 2 * (spec.hidden_size + spec.moe_intermediate_size)
        want = spec.num_layers * spec.num_experts * (weights + vectors)
        self.assertEqual(sum(t.numel() * t.element_size() for t in held), want)
        counted = {buffer.data_ptr() for buffer in self.model.buffers()}
        self.assertTrue(all(tensor.data_ptr() in counted for tensor in held))


@unittest.skipUnless(
    torch.cuda.is_available() and STANDIN_EXPERTS.is_dir(),
    "needs a GPU and the stand-in expert directory",
)
class TestDFlyRealDraftStepTieredExperts(TestDFlyRealDraftStep):
    """The same step and replay with a resident set of each layer on the GPU and the
    other experts on a draft-only CPU engine."""

    expert_path = str(STANDIN_EXPERTS)
    num_resident = (48, 48, 16)

    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.moe.cpu_experts import draft
        from sglang.srt.layers.moe.cpu_experts.draft_resident import write_resident_set

        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        path = os.path.join(directory.name, "resident.json")
        stages = {layer: list(range(n)) for layer, n in enumerate(cls.num_resident)}
        write_resident_set(path, stages, n=max(cls.num_resident), source="")
        cores = sorted(os.sched_getaffinity(0) & set(range(6, 16)))
        settings = {
            "SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS": "1",
            "SGLANG_EXPERT_STREAM_DRAFT_RESIDENT_PATH": path,
            "SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES": ",".join(map(str, cores)),
            "SGLANG_EXL3_MOE_CPU_PIN": "0",
            "SGLANG_EXL3_CPU_ACT_RESIDUAL": "1",
            "SGLANG_EXL3_CPU_ACT_BLOCK": "128",
        }
        cls.registry = draft.DraftCpuExpertsRegistry()
        for patcher in (
            mock.patch.dict(os.environ, settings),
            mock.patch.object(draft, "DRAFT_CPU_EXPERTS", cls.registry),
        ):
            patcher.start()
            cls.addClassCleanup(patcher.stop)
        cls.addClassCleanup(cls.registry.close)
        super().setUpClass()

    def test_only_the_resident_sets_are_on_the_gpu_and_counted(self):
        spec = self.spec
        slabs = [layer.ffn.routed_experts.moe.tensors for layer in self.model.layers]
        self.assertEqual(tuple(len(s["w2_suh"]) for s in slabs), self.num_resident)
        counted = {buffer.data_ptr() for buffer in self.model.buffers()}
        self.assertTrue(all(t.data_ptr() in counted for s in slabs for t in s.values()))
        self.assertEqual(
            [int(layer.on_cpu.sum()) for layer in self.registry._layers.values()],
            [spec.num_experts - n for n in self.num_resident],
        )

    def test_a_replayed_block_uses_the_cpu(self):
        def jobs():
            torch.cuda.synchronize()
            return self.registry.runtime().stats()["jobs"]

        before = jobs()
        self.test_a_graph_replay_equals_the_eager_block_through_the_target_head()
        # Two warm-ups, then a replay and an eager block for each of two inputs; one
        # CPU job a layer holds a block's twelve rows.
        self.assertEqual(jobs() - before, 6 * self.spec.num_layers)


if __name__ == "__main__":
    unittest.main()
