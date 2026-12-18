"""The PyTorch runtime of setup 2: adapter names map to the right T5 modules, adapters switch per thread."""
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from paper_benchmark.common.thelivu_torch import (MultiLoRALinear, MultiTokenDelta, _ActiveAdapter,  # noqa: E402
                                                  module_name)


@pytest.mark.parametrize("tensor, module, half", [
    ("encoder.layers.0.self_attn.q_proj.lora_A", "encoder.block.0.layer.0.SelfAttention.q", "A"),
    ("encoder.layers.23.ffn.gate_proj.lora_B", "encoder.block.23.layer.1.DenseReluDense.wi_0", "B"),
    ("encoder.layers.5.ffn.up_proj.lora_A", "encoder.block.5.layer.1.DenseReluDense.wi_1", "A"),
    ("decoder.layers.3.self_attn.o_proj.lora_A", "decoder.block.3.layer.0.SelfAttention.o", "A"),
    ("decoder.layers.3.cross_attn.k_proj.lora_A", "decoder.block.3.layer.1.EncDecAttention.k", "A"),
    ("decoder.layers.7.ffn.down_proj.lora_B", "decoder.block.7.layer.2.DenseReluDense.wo", "B"),
])
def test_adapter_names_map_to_t5_modules(tensor, module, half):
    assert module_name(tensor) == (module, half)


@pytest.mark.parametrize("tensor", ["token_embedding_delta", "encoder.layers.0.cross_attn.q_proj.lora_A",
                                    "decoder.layers.0.attn.q_proj.lora_A"])
def test_unknown_names_are_refused(tensor):
    with pytest.raises(ValueError):
        module_name(tensor)


def test_the_active_adapter_is_applied_and_only_in_its_own_thread():
    active = _ActiveAdapter()
    layer = MultiLoRALinear(torch.nn.Linear(4, 3, bias=False), active)
    torch.nn.init.zeros_(layer.base.weight)
    layer.add("one", torch.ones(1, 4), torch.full((3, 1), 2.0))
    x = torch.ones(1, 4)
    assert torch.equal(layer(x), torch.zeros(1, 3))                # no adapter active: the base alone
    active.name = "one"
    assert torch.equal(layer(x), torch.full((1, 3), 8.0))          # B @ A @ x = 2 * 4
    seen = []
    worker = threading.Thread(target=lambda: seen.append(layer(x)))
    worker.start()
    worker.join()
    assert torch.equal(seen[0], torch.zeros(1, 3))                 # another thread has its own choice


def test_token_delta_changes_only_its_tokens():
    active = _ActiveAdapter()
    embed = MultiTokenDelta(torch.nn.Embedding(5, 2), active)
    embed.add("one", [1, 3], torch.tensor([[1.0, 1.0], [2.0, 2.0]]))
    ids = torch.tensor([[0, 1, 3]])
    base = embed.base(ids)
    active.name = "one"
    assert torch.equal(embed(ids) - base, torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]]))
