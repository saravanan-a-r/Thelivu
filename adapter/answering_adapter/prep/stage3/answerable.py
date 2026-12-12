"""
Answerability judge for stage-3 no_gold rows: does any passage contain the information the question asks for?

    /root/venv_addsmiley/bin/python -I adapter/answering_adapter/prep/stage3/answerable.py <teach_out.jsonl> <out.jsonl>

The answer-writing teacher (teach.py) rarely says IDK when the passages are on the same product: on the hard no_gold
rows (synth.py nogold) it wrote an answer 3 times in 4, often from loosely related passages. The first stage-3 models
learned that and invented answers ("The next Dreamforce conference is on April 29th"). This judge asks only the
yes/no question, in Qwen3 thinking mode, twice with different seeds; a row becomes an IDK training row only if BOTH
runs say NO. Output: the input rows with "answerable_votes" added; build.py turns rows with votes ["NO", "NO"] into
IDK rows. Rows the teacher already called IDK are kept as they are.
"""
from __future__ import annotations

import json
import re
import sys

SYSTEM = """You check whether a help assistant can answer a user's question from the passages it was given.
Answer YES only if the passages state the specific information the question asks for (the steps, the value, the
reason, the yes/no fact). Related background, a similar feature, or a different procedure is NOT enough: then answer NO.
Think it through, then end your reply with exactly one line: VERDICT: YES or VERDICT: NO"""


def prompt(row):
    hist = ""
    if row.get("history"):
        hist = "Conversation so far:\n" + "\n".join(f"{h['role']}: {h['text']}" for h in row["history"]) + "\n\n"
    ps = "\n\n".join(f"[{i}] {(c['title'] + ': ') if c['title'] else ''}{c['text']}" for i, c in enumerate(row["chunks"], 1))
    return f"{hist}Question: {row['question']}\n\nPassages:\n{ps}"


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    todo = [r for r in rows if r.get("decision", r.get("kind")) == "answer"]   # teach.py output or training rows
    from vllm import LLM, SamplingParams
    llm = LLM(model="Qwen/Qwen3-30B-A3B-GPTQ-Int4", dtype="float16", max_model_len=12288, gpu_memory_utilization=0.80,
              enable_prefix_caching=True, max_num_seqs=128)
    convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(r)}] for r in todo]
    votes = {r["id"]: [] for r in todo}
    for seed in (0, 1):
        res = llm.chat(convs, SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=4000, seed=seed),
                       chat_template_kwargs={"enable_thinking": True})
        for r, o in zip(todo, res):
            m = re.findall(r"VERDICT:\s*(YES|NO)", o.outputs[0].text)
            votes[r["id"]].append(m[-1] if m else "?")
    with open(dst, "w", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in votes:
                r["answerable_votes"] = votes[r["id"]]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    both_no = sum(v == ["NO", "NO"] for v in votes.values())
    print("judged", len(todo), "both NO", both_no)


if __name__ == "__main__":
    main()
