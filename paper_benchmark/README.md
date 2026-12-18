# Serving benchmark: one base model, four ways to serve it

This folder holds the code that measures what it costs to serve retrieval-augmented question answering
with the [Thelivu-750M](https://huggingface.co/Thelivu/Thelivu-750M) base model and two of its LoRA
adapters: [Thelivu-750M-Embedding](https://huggingface.co/Thelivu/Thelivu-750M-Embedding) finds passages,
and [Thelivu-750M-Answering](https://huggingface.co/Thelivu/Thelivu-750M-Answering) writes the answer
from them. The same task is served in four ways, from mostly on the user's device to entirely on the
server, and each way is measured for speed, memory, network traffic and behaviour under load.

The document collection is the one the [RAG demo](../github_site/RAG_Demo/) searches: the Nextcloud User
Manual (Nextcloud 35), split into 477 passages of up to 256 tokens, each within one section of the manual.

## The four setups

| Setup | Module | In the browser | On the server | Sent over the network |
|---|---|---|---|---|
| **1. The browser answers** | `client_answers/` | Question vector; answer (full encoder and decoder) | Passage search | Question vector, passages |
| **2. Server, one base model** | `server_one_model/` | Nothing (shows the answer) | Question vector, search and answer, with one copy of the base model and both adapters | Question text, answer |
| **3. Server, two models** | `server_two_models/` | Nothing (shows the answer) | A separate retriever (bge-base-en-v1.5) and a separate generator (Flan-T5-large or Qwen2.5-0.5B-Instruct) | Question text, answer |
| **4. Split model** | `split_model/` | Question vector; encoder; decoder layers 1-18; output head | Passage search; decoder layers 19-24 | Question vector, passages, encoder keys and values for layers 19-24 once, then one hidden state each way per token |

In setups 1 and 4 the question text never leaves the browser. In setup 4 the full model is never sent
to the browser: decoder layers 19-24 stay on the server, and the server receives hidden states, not
token ids.

Setups 1, 2 and 4 run the same model files (the int8 ONNX export) and compute their int8 matrix
products in float32, as onnxruntime-web does in the browser. They therefore write the same answer, token
for token, which `common/results.py compare` checks. Setup 3 uses different models, so its answers differ.

### Settings shared by every setup

| Setting | Value |
|---|---|
| Passages per question | top 5 by cosine similarity (Elasticsearch, HNSW) |
| Question for search | `query: ` + question, at most 64 tokens |
| Answer input | at most 2,048 tokens; passages that do not fit are left out, best first |
| Answer | greedy decoding, at most 512 tokens |
| Thelivu model files | `onnx/int8/` and `onnx/split/` of Thelivu-750M, at a pinned revision |
| Browser runtime | onnxruntime-web 1.31.1, WebAssembly (CPU) |

Model revisions are pinned in `common/config.py`.

## What is measured

- **Download to the browser**: every file the page fetches, with its size.
- **Memory**: the browser's (Chrome's own measurement, and the peak of all Chromium processes in the
  headless runs) and the server's (resident memory, peak, and GPU memory when the GPU is used).
- **Time per question**: question vector, search, encoder, time to first answer token, whole answer.
- **Network**: bytes sent and received per question.
- **Under load**: questions per second, latency percentiles, errors, and server CPU and memory with
  1, 8, 32 and 64 simulated users.

## Layout

```
paper_benchmark/
  common/              shared code: configuration, model loading, prompt building, search, servers, results
    web/               shared browser code: model loading, test harness, binary messages
  client_answers/      setup 1: search server + browser page
  server_one_model/    setup 2: server + client
  server_two_models/   setup 3: server + client
  split_model/         setup 4: search and decoder-layer server + browser page
  load_test/           simulated users against any setup
  tests/               unit tests
  compose.yaml         Elasticsearch
  requirements.txt
```

The browser pages reuse the RAG demo's libraries (`github_site/RAG_Demo/js/lib/`) unchanged, so the
benchmark runs exactly the demo's prompt building, tokenizer and decoding.

## Reproducing the runs

All commands run from the repository root, with Python 3.10 or newer.

### 1. Install

```bash
pip install -r paper_benchmark/requirements.txt
playwright install chromium        # only for headless browser runs
```

To run setup 2 on an NVIDIA GPU, replace the CPU build of ONNX Runtime with the GPU build. Version 1.26.0
is the newest one built for CUDA 12 (later versions need CUDA 13):

```bash
pip uninstall -y onnxruntime && pip install "onnxruntime-gpu[cuda,cudnn]==1.26.0"
```

### 2. Download the models and the browser runtime

```bash
python -m paper_benchmark.common.models --out models              # Thelivu base model and both adapters (1.3 GB)
python -m paper_benchmark.common.models --out models --two-models # also bge, Flan-T5 and Qwen2.5 (setup 3)
python -m paper_benchmark.common.models --out models --torch      # also Thelivu's full-precision weights (3 GB)
python -m paper_benchmark.common.fetch_ort --out ort              # onnxruntime-web, checked against SHA-256 sums
```

### 3. Start Elasticsearch and load the passages

```bash
docker compose -f paper_benchmark/compose.yaml up -d
python -m paper_benchmark.common.index --catalogue github_site/RAG_Demo/data/catalogue.trag
```

This creates two indexes: `thelivu_passages` with the Thelivu vectors stored in the demo's catalogue, and
`bge_passages` with bge-base-en-v1.5 vectors of the same passages. To rebuild the catalogue itself from
the manual's source, follow the instructions at the top of `github_site/RAG_Demo/tools/build_index.py`.

### 4. Prepare the questions

A JSONL file with one question per line:

```json
{"id": "q001", "question": "How do I share a folder with a link?"}
```

### 5. Run each setup

Each setup is a server plus a client. A result file holds one JSON row per question: the passages, the
answer (with token ids for Thelivu), the timings in milliseconds and the bytes on the network.

**Setup 1, the browser answers**

```bash
python -m paper_benchmark.client_answers.server --models models --ort ort --questions questions.jsonl --port 8000
python -m paper_benchmark.common.browser --url http://localhost:8000/ --out results/client_answers.jsonl
```

**Setup 2, server with one base model**

```bash
python -m paper_benchmark.server_one_model.server --models models --workers 4 --threads 8 --port 8000
python -m paper_benchmark.server_one_model.client --url http://127.0.0.1:8000 --questions questions.jsonl \
    --out results/server_one_model.jsonl
```

Options of the server:

- `--device cuda` runs the model on the GPU (needs `onnxruntime-gpu`, see step 1).
- `--matmul fast` lets the CPU compute the int8 matrix products in int8. The default, `--matmul exact`,
  computes them in float32 as onnxruntime-web does in the browser, so the answers match setups 1 and 4
  token for token; `fast` is much faster on a CPU, but its answers can differ slightly. On a GPU the
  setting makes no difference.
- `--runtime torch` runs the full-precision checkpoint on PyTorch with Transformers' `generate()`, the way
  setup 3 runs its models, with `--dtype float32` or `--dtype bfloat16` (download it with `--torch` in
  step 2). Both adapters stay separate from the base weights and are switched per request.

**Setup 3, server with two models**

```bash
python -m paper_benchmark.server_two_models.server --generator flan-t5-large --device cuda --port 8000
python -m paper_benchmark.server_two_models.client --url http://127.0.0.1:8000 --questions questions.jsonl \
    --out results/server_two_models_flan-t5-large.jsonl
```

`--generator qwen2.5-0.5b-instruct` selects the other generator. `--device cpu` runs it on the CPU.

**Setup 4, split model**

```bash
python -m paper_benchmark.split_model.server --models models --ort ort --questions questions.jsonl --port 8000
python -m paper_benchmark.common.browser --url http://localhost:8000/ --out results/split_model.jsonl
```

Every server reports its memory and CPU time at `GET /stats`. `--workers` sets how many requests a
server works on at the same time, and `--threads` the CPU threads of each model run.

**On a real laptop.** Open the page of setup 1 or 4 in Chrome, press *Run the questions*, then *Save the
results*. The page needs cross-origin isolation for several WebAssembly threads, which browsers grant
only on `localhost` or HTTPS. For a remote server, forward the port first:

```bash
ssh -L 8000:localhost:8000 user@server     # then open http://localhost:8000/
```

Add `?threads=N` to the address to set the number of threads, and `?limit=N` to run only the first N
questions.

### 6. Check that setups 1, 2 and 4 give the same answers

```bash
python -m paper_benchmark.common.results compare results/server_one_model.jsonl results/client_answers.jsonl
python -m paper_benchmark.common.results compare results/server_one_model.jsonl results/split_model.jsonl
```

### 7. Load test

```bash
python -m paper_benchmark.load_test.run --setup server_one_model --url http://127.0.0.1:8000 \
    --questions questions.jsonl --users 1 8 32 64 --per-user 4 --out results/load_server_one_model.json
```

Each simulated user asks `--per-user` questions one after another, all users at the same time. The run
writes a summary (per number of users: questions per second, latency percentiles, errors, bytes, server
CPU and memory) and every request as `<out>.requests.jsonl`.

For the client-side setups the load test sends the server's share of the work only, as many browsers
would, without running the browser's share:

- `client_answers` sends the real question vectors (made once before the run; give `--models`).
- `split_model` also opens one decoding session per question, with the input and answer lengths of a
  real run (`--profile results/split_model.jsonl`). The tensors have the real shapes and fixed
  pseudo-random values: a transformer layer does the same work whatever the values are. The answers
  themselves are checked by the real browser run (step 6).
- `--pace` makes each simulated user also wait as long as the real browser spent on its own work in the
  profile run, so the server sees the request rate of real users.

## Tests

```bash
python -m pytest paper_benchmark/tests
```

The tests check, among other things, that the Python text escaping and answer clean-up, the encoder
patch and the binary messages match the browser's JavaScript exactly (they run it with Node.js when it is
installed).

## Hardware

Client: MacBook Air (Apple M4, 16 GB RAM) with Chrome, and headless Chromium on the server machine.
Server: a Linux machine with an NVIDIA A100 GPU. The server-side setups run on the CPU or the GPU
(`--device`); the server parts of setups 1 and 4 run on the CPU.

## Licences

| Component | Licence |
|---|---|
| Thelivu-750M and its adapters | see each model card on Hugging Face |
| Nextcloud User Manual | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), Nextcloud GmbH and Nextcloud contributors |
| bge-base-en-v1.5 | MIT |
| Flan-T5-large, Qwen2.5-0.5B-Instruct | Apache 2.0 |
| onnxruntime-web | MIT |
| Elasticsearch | AGPL 3.0, SSPL or Elastic License 2.0, at the user's choice |
