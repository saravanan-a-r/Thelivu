# Thelivu Embedding Adapter

**Semantic search and RAG retrieval on the Thelivu base model, from one 61 MB LoRA adapter.**

The embedding adapter turns the encoder of the Thelivu base model into a text embedding model. It maps a
question or a passage to a 1,024-dimension unit vector, so that texts with close meanings get close vectors.
The base weights are never changed: the adapter is a separate file, and the same base keeps serving every
other Thelivu adapter.

| | |
|---|---|
| **Task** | English text embeddings for semantic search, retrieval and RAG (query to passage) |
| **Adapter** | Rank-32 LoRA on the encoder, 15,138,816 trainable parameters, 61 MB in fp32 |
| **Vectors** | 1,024 dimensions, trained to be cut to 512, 256 or 128 (Matryoshka) |
| **Context** | 512 tokens per passage for ordinary search; up to 2,048 tokens in one pass with late chunking |
| **Runs on** | CPU or GPU; only the encoder is loaded (358M of the base's parameters) |
| **Language** | English |

## Highlights

- **From about 0.04 to 0.610.** On its own the base model scores about 0.04 nDCG@10 on retrieval. With
  the adapter, the average over ten public English retrieval tasks is **0.610**, ahead of all-MiniLM-L6
  (0.589) and sentence-t5-large (0.542) on the same tasks.
- **Strong on question-style retrieval.** Quora **0.946** (ahead of e5-base), HotpotQA **0.863**,
  FiQA **0.387**, SciFact **0.661**.
- **Science and technical text.** Training on title and abstract pairs with formulas and notation lifted
  SciFact from 0.618 to 0.661 and SciDocs from 0.158 to 0.178, both significant at 95%.
- **Long documents.** One vector per document reaches **0.494** nDCG@10, ahead of every model tested
  with a 512-token window or shorter, because the adapter reads up to 2,048 tokens in one pass.
- **Late chunking built in.** A long document is encoded whole and every chunk vector keeps the context
  around it. On the needle task it holds **0.76 to 0.92** accuracy at every length from 256 to 32,768
  tokens, the best late-chunking result of the models tested.
- **Smaller vectors at almost no cost.** 512 dimensions keep 99.5% of the full score and halve the index.
- **Reproducible training.** A stopped run resumes to the same tensors as an uninterrupted one, and the
  recipe is stable across seeds (standard deviation 0.0024 nDCG@10 over three seeds).

## Quick start

The module reads the base model code from `model/src` and nothing else from this repository. It needs a
Thelivu base model folder (`config.json`, `model.safetensors`, `tokenizer.json`) and a trained adapter
folder (`adapter.safetensors`, `adapter_config.json`). Model weights are not stored in git.

```bash
pip install torch numpy safetensors tokenizers pyyaml
cd adapter/embedding_adapter
```

```python
from src.embedder import TextEmbedder

embedder = TextEmbedder.from_pretrained(base_folder, adapter_folder, device="cpu")   # or "gpu"

passages = [
    "Open Settings, choose Security, then select Reset password and follow the emailed link.",
    "Aurorae are produced when charged particles from the solar wind hit gases in the upper atmosphere.",
    "The invoice is due thirty days after the delivery date.",
]
queries = embedder.encode_queries(["how do I reset my password?"])    # [1, 1024], unit length
scores = queries @ embedder.encode_passages(passages).T               # cosine similarity

short = embedder.encode_passages(passages, dim=256)                   # smaller vectors, smaller index
chunks = embedder.late_chunk(long_document, title="Refund policy")    # one vector per ~256-token chunk
```

The adapter records a fingerprint of the base weights and refuses to load onto any other base.
`adapter=None` gives the plain base encoder, which is useful as a zero-training baseline.

The same is available from the command line:

```bash
python embed.py encode --adapter ADAPTER_DIR --query "how do I reset my password?"
python embed.py encode --adapter ADAPTER_DIR --chunk-file FILE --window-tokens 1024 --overlap-tokens 128 --dim 256
```

## Options

Every option has a default, so the calls above need none of them.

| Option | Where | What it does |
|---|---|---|
| `dim=` | `encode_queries`, `encode_passages`, `late_chunk` | `1024` (default), `512`, `256` or `128`. Each size is unit length on its own. Other sizes are refused, because only these four were trained. |
| `titles=` | `encode_passages` | A title per passage, put in front of its text. |
| `max_tokens=` | `encode_queries`, `encode_passages` | Length limit of each text (defaults: 64 for queries, 512 for passages). |
| `chunk_tokens=` | `late_chunk` | Target size of a chunk made by the built-in splitter (default 256 tokens). |
| `spans=` | `late_chunk` | Your own chunk boundaries as character offsets. |
| `window_tokens=` | `late_chunk`, `token_vectors` | Tokens the encoder reads at once, from 32 up to the model's 2,048 (default 2,048). |
| `overlap_tokens=` | `late_chunk`, `token_vectors` | Tokens shared by neighbouring windows of a long document, from 0 up to half the window (default 256). |
| `load_decoder=` | `from_pretrained` | `True` loads the whole base model as well, for callers that also generate text; the vectors are identical. |

```python
embedder.late_chunking_defaults            # {'window_tokens': 2048, 'overlap_tokens': 256, 'chunk_tokens': 256}
embedder.supported_dims                    # [1024, 512, 256, 128]
embedder.truncate(stored_vectors, 256)     # cut vectors you already hold, unit length again
embedder.matryoshka(stored_vectors)        # {1024: ..., 512: ..., 256: ..., 128: ...}

tokens = embedder.token_vectors(document)  # the final-layer vector of every token
tokens.pool(a, b)                          # mean vector of the tokens in document[a:b]

with embedder.base_behaviour():            # the plain base encoder inside the block
    ...
```

The window and the overlap shape the vectors of a long document, so build one index with one setting.

### How late chunking works

The document is encoded whole, up to 2,048 tokens in one pass. A longer document is encoded in overlapping
windows (256 tokens of overlap, split at the middle of the overlap), so every token sees at least 128 tokens
of context on each side. Each chunk vector is the mean of its own token vectors, so it carries the context of
the whole document. The built-in splitter keeps sentences whole, prefers paragraph breaks and cuts a sentence
only when it alone is longer than a chunk. The chunks, joined, are exactly the document.

## How it works

| | |
|---|---|
| **Base model** | Thelivu, 24-layer encoder, d_model 1,024 (weights frozen and unchanged) |
| **Method** | LoRA with rank-stabilized scaling (rsLoRA), rank 32, alpha 8, dropout 0.05 |
| **Where** | Encoder only: `q`, `k`, `v`, `o`, `gate`, `up` and `down` projections in all 24 layers |
| **Input** | `query: <text>` for questions, `passage: <title>. <text>` for documents, end token appended |
| **Pooling** | Mean over the final-layer token vectors, then L2 normalisation |
| **Loss** | InfoNCE, temperature 0.02, averaged over the four Matryoshka sizes; duplicates of a query's positives are masked out of the negatives |
| **Batches** | One data source per step, so the model cannot tell passages apart by source style; GradCache, so the batch size does not depend on GPU memory |

The model is *asymmetric*: questions and passages are encoded with different prefixes. `encode_queries`
and `encode_passages` add them for you.

## Training

Training runs in two stages from one entry point, `embed.py`. Every setting lives in
`embedding_config.yml`; any key can be overridden with `--set section.key=value`, and an unknown key is an
error.

```bash
python embed.py prepare                                   # tokenise the training data once (CPU, all cores)
python embed.py info                                      # sources and steps of each stage
python embed.py estimate --device gpu                     # measured duration of the full run

python embed.py train --stage 1 --run main --device gpu   # in-batch negatives, 1,024 pairs per step
python embed.py mine          --run main --device gpu     # hard negatives with the stage-1 adapter
python embed.py train --stage 2 --run main --device gpu   # 256 queries with 4 hard negatives each
python embed.py evaluate --adapter runs/main/stage_1/best --device gpu --dims 512,256,128
```

- **Deterministic step plan.** Which records go into each step is decided before training, from the seed,
  the settings and the data only. Dev records never appear in training.
- **Resumable.** `--resume` continues a stopped run with the same tensors an uninterrupted run would have;
  Ctrl-C and `--max-steps` write a checkpoint first. A checkpoint records digests of the step plan, the
  settings and the token cache, and resuming refuses a run whose data or settings changed.
- **Continued training.** `--init DIR` starts from an existing adapter with a new optimizer; each stage can
  cap the records of a source and set its own number of epochs.
- **CPU support.** Every command also runs with `--device cpu`, which suits smoke runs, small experiments
  and encoding.
- **Safe on a shared GPU.** The GPU commands refuse to start while another process holds GPU memory.

**Data.** Public English text-pair datasets: question and answer pairs, FAQ pairs, claim and evidence pairs,
and title and abstract pairs from science and encyclopedic text. Only data whose licence allows commercial
use was kept, the data was cleaned before training, and every query that matches a test query of the
benchmark tasks was removed.

**The released recipe.** The first full run trained stage 1 for 11,219 steps and stage 2 for 7,898 steps.
An improvement round then continued stage 1 on new science and encyclopedic data and merged three trained
adapters (0.5 continued-training, 0.375 stage 1, 0.125 stage 2) exactly, before compressing the result back
to rank 32 by SVD. The merge added +0.0072 nDCG@10 (95% interval +0.0046 to +0.0099) over stage 1.
