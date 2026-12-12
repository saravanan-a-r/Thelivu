"""
Stage-3 teacher: Qwen3-30B-A3B (local, vLLM) writes a cited answer for each candidate row (prep/stage3/candidates.py).

    /root/venv_addsmiley/bin/python -I adapter/answering_adapter/prep/stage3/teach.py --rows <in.jsonl> --out <out.jsonl>
        [--thinking] [--limit N]

Each output line is the input row plus "teacher" (the raw reply), "think" (thinking-mode reasoning, if any) and
"decision": "answer" or "idk". The checks (prep/stage3/check.py) decide what is kept; nothing is filtered here.

The answer style the stage-1/2 adapter lacks, and the prompt asks for: the direct answer first, then every detail
the passages give that the user needs (conditions, exceptions, limits); a procedure as numbered steps, one per
line; length set by the question, not by habit; one or more [n] citations at the end of every sentence and step;
nothing that is not in the passages; and "IDK" when the passages do not answer the question.
"""
from __future__ import annotations

import argparse
import json
import random
import re

SYSTEM = """You write the answers of a retrieval assistant that may only use the numbered passages it is given.

Rules:
1. Use only facts stated in the passages. Never add outside knowledge, guesses or advice the passages do not give.
2. End every sentence, and every list step, with the number(s) of the passage(s) that support it, like [2] or [1][3]. Cite only passages that really contain that information.
3. Start with the direct answer to the question. Then add the details from the passages that the user needs to act on it: conditions, exceptions, limits, numbers, where to go or what to click. Leave out passage content that does not help answer this question.
4. If the question asks how to do something and the passages give steps, write the steps as a numbered list, one step per line ("1. ...", "2. ..."), in the order the passages give, with a citation at the end of each step. A short sentence may introduce the list.
5. Match the length to the question: a simple fact gets one sentence; a why/what-is/difference question gets two to five sentences; a procedure gets its steps. Do not pad.
6. Write plain, complete sentences in a neutral, helpful tone. Do not mention "the passages", "the context", "the document" or the citation numbers in words. No headings, no bold, no closing remarks.
7. If the conversation history is given, use it to understand what the question refers to, but answer only the last question.
8. If the passages do not contain the information needed to answer the question, reply with exactly: IDK
9. Stay close to the passages' wording. Do not draw conclusions the passages do not state, do not turn "may" into "will", and do not answer "yes" or "no" unless a passage says so. If the passages answer only part of the question, answer that part.

Every sentence needs its citation, including the first one. A list may be introduced by a short line ending with a colon, without a citation.

Example (passages not shown):
Question: How do I add several users at once?
Answer:
You can add up to 10 users at a time, and your edition sets the maximum number of users [2].
1. From Setup, enter Users in the Quick Find box, then select Users [2].
2. Click Add Multiple Users [2].
3. If several user license types are available, select the license for the new users [2].
4. Enter the information for each user [2].
5. To email each new user a login name and temporary password, select Generate passwords and notify user via email [4].
6. Click Save [4].
To add details such as a role, edit each user afterwards [4]."""


def user_prompt(row):
    parts = []
    if row.get("history"):
        parts.append("Conversation so far:\n" + "\n".join(f"{h['role']}: {h['text']}" for h in row["history"]))
    parts.append(f"Question: {row['question']}")
    parts.append("Passages:\n" + "\n\n".join(f"[{i}] {(c['title'] + ': ') if c['title'] else ''}{c['text']}"
                                            for i, c in enumerate(row["chunks"], 1)))
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (a second attempt for rejected rows uses another)")
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-GPTQ-Int4")
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rows)]
    if a.limit:
        rows = random.Random(0).sample(rows, min(a.limit, len(rows)))
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="float16", max_model_len=12288 if a.thinking else 6144,
              gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=True, max_num_seqs=128)
    # Qwen3 model card: non-thinking temp 0.7 / top_p 0.8, thinking 0.6 / 0.95; top_k 20.
    sp = SamplingParams(temperature=0.6 if a.thinking else 0.7, top_p=0.95 if a.thinking else 0.8, top_k=20,
                        max_tokens=6000 if a.thinking else 900, seed=a.seed)
    convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(r)}] for r in rows]
    res = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": a.thinking})
    with open(a.out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, res):
            text = o.outputs[0].text
            think = ""
            m = re.search(r"<think>(.*?)</think>", text, re.S)
            if m:
                think, text = m.group(1).strip(), text[m.end():]
            text = text.strip()
            r = dict(r, teacher=text, think=think, finish=o.outputs[0].finish_reason,
                     decision="idk" if re.fullmatch(r"\W*IDK\W*", text) else "answer")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("done", a.out, len(rows))


if __name__ == "__main__":
    main()
