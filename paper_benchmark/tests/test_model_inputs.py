"""Model inputs built on the server must be the ones the browser builds."""
import importlib.util
import json
import struct

import numpy as np
import pytest

from paper_benchmark.common.config import DEMO_LIB, REPO_ROOT
from paper_benchmark.common.thelivu import Adapter, graph_of, hidden_state_patch, restrict

from .test_text import run_node


def test_hidden_state_patch_matches_the_browser_and_the_index_builder():
    script = f"""
import {{ hiddenStatePatch }} from '{(DEMO_LIB / "model-patch.js").as_uri()}';
console.log(JSON.stringify(Array.from(hiddenStatePatch('rms_norm__3493'))));
"""
    assert list(hidden_state_patch()) == run_node(script)
    spec = importlib.util.spec_from_file_location("build_index", REPO_ROOT / "github_site/RAG_Demo/tools/build_index.py")
    build_index = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(build_index)
    except ImportError as error:
        pytest.skip(f"the index builder's dependencies are missing: {error}")
    assert hidden_state_patch() == build_index.hidden_state_patch("rms_norm__3493")


def test_adapter_weights_go_to_the_graph_that_holds_them():
    assert graph_of("encoder.layers.0.self_attn.q_proj.lora_A") == "encoder"
    assert graph_of("decoder.layers.0.cross_attn.k_proj.lora_A") == "encoder"
    assert graph_of("decoder.layers.0.cross_attn.q_proj.lora_A") == "decoder"


def write_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, array in tensors.items():
        data = array.astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def test_adapter_is_transposed_and_scaled_like_the_browser(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.arange(6, dtype=np.float32).reshape(3, 2) / 7
    write_safetensors(tmp_path / "adapter.safetensors", {
        "encoder.layers.0.ffn.up_proj.lora_A": a,
        "decoder.layers.5.ffn.up_proj.lora_B": b,
        "token_embedding_delta": np.ones((2, 4), np.float32),
    })
    adapter = Adapter.load(tmp_path, scale=0.3, trainable_tokens=[9, 4])
    np.testing.assert_array_equal(adapter.encoder["encoder.layers.0.ffn.up_proj.lora_A"], a.T)
    np.testing.assert_array_equal(adapter.decoder["decoder.layers.5.ffn.up_proj.lora_B"],
                                  (b.astype(np.float64) * 0.3).astype(np.float32).T)
    np.testing.assert_array_equal(adapter.decoder["token_delta.ids"], [4, 9])
    assert restrict(adapter.decoder, {"token_delta.ids"}) == {"token_delta.ids": adapter.decoder["token_delta.ids"]}
