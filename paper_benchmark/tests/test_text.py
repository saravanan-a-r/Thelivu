"""The Python text helpers must match the RAG demo's JavaScript exactly; node runs the JavaScript side."""
import json
import shutil
import subprocess

import pytest

from paper_benchmark.common.config import DEMO_LIB
from paper_benchmark.common.text import ESC, SPACE, Passage, TextCodec, clean_answer, escape_text, unescape_text

SAMPLES = [
    "To add multiple users, follow these steps:\n1. Open Users [1].\n2. Select a profile, which sets the minimum permissions and access [4].\n"
    "3. Select a profile, which sets the minimum permissions and access [4].\n4. Click Save [5].",
    "You can add up to 10 users at a time [1]. Your edition sets the maximum [1].",
    "Open the Files app [1]. Open the Files app and click the plus icon [1]. Click the plus icon in the Files app [2].",
    "Dr. A. Smith wrote it. The app works offline. The app works offline today, too.",
    "  \n\n1.  First step [1].\n\n7. Second step [2].\n",
    f"a literal {SPACE} and an {ESC} character",
]


def run_node(script: str) -> object:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def test_clean_answer_matches_the_browser():
    script = f"""
import {{ cleanAnswer }} from '{(DEMO_LIB / "answer.js").as_uri()}';
console.log(JSON.stringify({json.dumps(SAMPLES)}.map(cleanAnswer)));
"""
    assert [clean_answer(text) for text in SAMPLES] == run_node(script)


def test_escaping_matches_the_browser():
    script = f"""
import {{ escapeText, unescapeText }} from '{(DEMO_LIB / "prompt.js").as_uri()}';
const samples = {json.dumps(SAMPLES)};
console.log(JSON.stringify(samples.map((t) => [escapeText(t), unescapeText(escapeText(t))])));
"""
    assert [[escape_text(t), unescape_text(escape_text(t))] for t in SAMPLES] == run_node(script)


def test_clean_answer_drops_a_repeated_step_and_renumbers():
    text = "Steps:\n1. Open the Files app and select the folder [1].\n2. Open the Files app and select the folder [1].\n3. Click Share [2]."
    assert clean_answer(text) == "Steps:\n1. Open the Files app and select the folder [1].\n2. Click Share [2]."


def test_escape_round_trip():
    for text in SAMPLES:
        assert SPACE not in escape_text(text)
        assert unescape_text(escape_text(text)) == text


class StubCodec(TextCodec):
    """Every character is one token 100; frame tokens have small ids."""

    def __init__(self):
        self.ids = {"<reserved_5>": 5, "<reserved_6>": 6, "<reserved_7>": 7, "<reserved_8>": 8, "<reserved_9>": 9, "</s>": 1}
        self.eos = 1

    def token_id(self, token):
        return self.ids[token]

    def encode(self, text):
        return [100] * len(text)


def test_answer_input_frames_the_question_and_keeps_what_fits():
    passages = [Passage("0", "t", "x"), Passage("1", "t", "y" * 50)]
    ids, used = StubCodec().answer_input("q", passages, 30)
    assert used == 1
    assert [ids[0], ids[1], ids[3], ids[4], ids[-2], ids[-1]] == [5, 6, 7, 8, 9, 1]


def test_query_ids_are_cut_before_the_end_token():
    assert StubCodec().query_ids("abcdef", "q: ", 4) == [100, 100, 100, 1]
