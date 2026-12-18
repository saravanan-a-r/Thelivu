"""The answer model of the two-model setup: an instruction-tuned generator from the Hugging Face Hub.

Each model family gets the prompt it follows best. A chat model gets numbered passages and is asked to cite
them, as Thelivu's answering adapter does. Flan-T5 answers with a bare citation such as "[1]" when the
passages are numbered, so it gets them unnumbered, with a plain instruction.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, StoppingCriteriaList

from ..common.config import GENERATORS, MAX_ANSWER_TOKENS, MAX_SOURCE_TOKENS
from ..common.generation import FirstTokenTimer
from ..common.text import Passage

CHAT_INSTRUCTION = ("Answer the question using only the passages below. Cite the passages you use as [1], [2] and so "
                    "on. If the passages do not contain the answer, say that you do not know.")
SEQ2SEQ_INSTRUCTION = "Answer the question using the passages below."


@dataclass
class Answer:
    text: str
    tokens: int             # generated tokens, the end token not counted
    finished: bool          # ended with the end token, not at the length limit
    input_tokens: int
    passages_used: int
    first_token_ms: float   # from the start, the encoder pass of a sequence-to-sequence model included
    total_ms: float


class Generator:
    def __init__(self, name: str, device: str = "cpu", dtype: str = "float32"):
        if name not in GENERATORS:
            raise ValueError(f"unknown generator {name}; choose from {', '.join(GENERATORS)}")
        spec = GENERATORS[name]
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
        loader = AutoModelForSeq2SeqLM if name.startswith("flan-t5") else AutoModelForCausalLM
        self.model = loader.from_pretrained(spec.repo, revision=spec.revision, dtype=getattr(torch, dtype))
        self.model.to(device).eval()
        self.seq2seq = bool(self.model.config.is_encoder_decoder)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos) if isinstance(eos, list) else {eos}

    def prompt(self, question: str, passages: list[Passage]) -> str:
        if self.seq2seq:
            context = "\n".join(f"{p.title}: {p.text}" for p in passages)
            return f"{SEQ2SEQ_INSTRUCTION}\n\n{context}\n\nQuestion: {question}\nAnswer:"
        context = "\n".join(f"[{n}] {p.title}: {p.text}" for n, p in enumerate(passages, 1))
        message = f"{CHAT_INSTRUCTION}\n\nPassages:\n{context}\n\nQuestion: {question}"
        return self.tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                                  add_generation_prompt=True)

    def input_ids(self, question: str, passages: list[Passage]) -> tuple[list[int], int]:
        """The prompt with as many passages (best first) as fit in the input limit Thelivu has too."""
        for used in range(len(passages), -1, -1):
            ids = self.tokenizer(self.prompt(question, passages[:used]), add_special_tokens=self.seq2seq)["input_ids"]
            if len(ids) <= MAX_SOURCE_TOKENS:
                return ids, used
        raise ValueError(f"the question alone is longer than {MAX_SOURCE_TOKENS} tokens")

    def answer(self, question: str, passages: list[Passage]) -> Answer:
        ids, used = self.input_ids(question, passages)
        inputs = torch.tensor([ids], device=self.device)
        timer = FirstTokenTimer()
        with torch.inference_mode():
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                         max_new_tokens=MAX_ANSWER_TOKENS, stopping_criteria=StoppingCriteriaList([timer]))
        total_ms = (time.perf_counter() - timer.started) * 1000
        # a sequence-to-sequence output starts with the decoder start token; a decoder-only one repeats the input
        generated = [int(t) for t in (output[0, 1:] if self.seq2seq else output[0, len(ids):])]
        finished = bool(generated) and generated[-1] in self.eos_ids
        tokens = generated[:-1] if finished else generated
        return Answer(self.tokenizer.decode(tokens, skip_special_tokens=True).strip(), len(tokens), finished, len(ids),
                      used, timer.first_ms if timer.first_ms is not None else total_ms, total_ms)
