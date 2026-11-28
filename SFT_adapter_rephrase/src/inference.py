"""
Using a trained adapter: base + adapter in, rewrites out.

    from src.inference import RephraseAdapter

    rephraser = RephraseAdapter.load("SFT_adapter_rephrase/runs/<run>/final")
    rephraser.rephrase(["Please make sure that you submit the report by Friday."])

The base checkpoint defaults to the one recorded in the adapter, and the
adapter refuses to attach to any other weights (fingerprint check).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Sequence

import torch

from .adapter_io import load_adapter, read_adapter_config
from .base_model import load_base_model
from .batching import collate
from .codec import TextCodec
from .config import DecodingConfig
from .data import SFTExample
from .decoding import decode_batch
from .errors import AdapterError
from .interop import DEFAULT_TOKENIZER_DIR

DEFAULT_DECODING = DecodingConfig(
    strategy="greedy", num_beams=4, length_penalty=1.0, no_repeat_ngram_size=3, max_new_tokens=384
)


class RephraseAdapter:
    """A base model with one style adapter attached, in eval mode, and the codec that frames its input."""

    def __init__(self, model, codec: TextCodec, device: torch.device) -> None:
        self.model = model.eval()
        self.codec = codec
        self.device = device
        # The tokenizer writes every digit as its own token ("50000" is 5 0 0 0 0), so the
        # n-gram ban would forbid repeating "0 0 0" and force a digit to change. The chrome
        # extension exempts the same ten tokens (models/thelivu-int8/model.json).
        self.digit_token_ids = tuple(sorted({codec.encode(str(digit))[-1] for digit in range(10)}))

    def default_decoding(self, decoding: DecodingConfig = DEFAULT_DECODING) -> DecodingConfig:
        """
        `decoding` as the extension runs it: the digit tokens exempt from the n-gram ban
        (unless it already lists exempt tokens) and the ban lifted inside URLs. A tokenizer
        that cannot name its pieces keeps the URL ban.
        """
        return replace(
            decoding,
            no_repeat_exempt_tokens=decoding.no_repeat_exempt_tokens or self.digit_token_ids,
            no_repeat_exempt_urls=self.codec.piece is not None,
        )

    @classmethod
    def load(
        cls,
        adapter_dir: str | Path,
        *,
        base_checkpoint: str | Path | None = None,
        tokenizer_dir: str | Path = DEFAULT_TOKENIZER_DIR,
        device: str = "cpu",
    ) -> "RephraseAdapter":
        """
        Load the adapter in `adapter_dir` onto its base checkpoint.

        The style token and, unless `base_checkpoint` is given, the base come
        from the adapter's own config; the adapter refuses weights other than
        the ones it was trained on.
        """
        document = read_adapter_config(adapter_dir)
        style_token = document.get("style_token")
        if not style_token:
            raise AdapterError(f"{adapter_dir} does not record its style token")
        codec = TextCodec.from_tokenizer_dir(tokenizer_dir, style_token)
        model, _ = load_base_model(Path(base_checkpoint or document["base"]["checkpoint"]))
        load_adapter(model, adapter_dir, token_map=codec.token_map)
        torch_device = torch.device(device)
        return cls(model.to(torch_device), codec, torch_device)

    @torch.no_grad()
    def rephrase(
        self, texts: Sequence[str], *, decoding: DecodingConfig | None = None, batch_size: int = 16
    ) -> list[str]:
        """Rewrite each text. `decoding=None` is the default setting with the digits exempt from the n-gram ban."""
        decoding = self.default_decoding() if decoding is None else decoding
        outputs: list[str] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            examples = [
                SFTExample(
                    key="",
                    source_text=text,
                    target_text="",
                    encoder_input_ids=tuple(self.codec.frame.source(self.codec.encode(text))),
                    target_ids=(self.codec.frame.eos_id,),
                )
                for text in chunk
            ]
            batch = collate(examples, self.codec.frame).to(self.device)
            result = decode_batch(
                self.model, batch.encoder_input_ids, batch.encoder_attention_mask, decoding, url_piece=self.codec.piece
            )
            outputs.extend(self.codec.decode(ids).strip() for ids in result.sequences)
        return outputs
