# Thelivu-750M-Embedding

**Semantic search and RAG retrieval on the Thelivu base model, from one 61 MB LoRA adapter.**

Thelivu-750M-Embedding is a LoRA adapter that turns the encoder of the
[Thelivu-750M](https://huggingface.co/Thelivu/Thelivu-750M) base model into a text embedding model. It maps a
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
| **Weights** | [Thelivu/Thelivu-750M-Embedding](https://huggingface.co/Thelivu/Thelivu-750M-Embedding) on Hugging Face |
| **Project page** | [Benchmarks, demo and usage](https://saravanan-a-r.github.io/Thelivu/embedding.html) |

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

The module reads the base model code from `model/src` and nothing else from this repository. The weights
are on Hugging Face: the base needs only three files (`config.json`, `model.safetensors`,
`tokenizer.json`), and the adapter is `adapter.safetensors` with its `adapter_config.json`. Model weights
are not stored in git.

```bash
git clone https://github.com/saravanan-a-r/Thelivu
pip install torch numpy safetensors tokenizers pyyaml huggingface_hub
```

```python
import sys
from huggingface_hub import snapshot_download

sys.path.insert(0, "Thelivu/adapter/embedding_adapter")
from src.embedder import TextEmbedder

base = snapshot_download(
    "Thelivu/Thelivu-750M",
    allow_patterns=["config.json", "model.safetensors", "tokenizer.json"],
)
adapter = snapshot_download("Thelivu/Thelivu-750M-Embedding")

embedder = TextEmbedder.from_pretrained(base, adapter, device="cpu")   # or "gpu"

passages = [
    "Open Settings, choose Security, then select Reset password and follow the emailed link.",
    "Aurorae are produced when charged particles from the solar wind hit gases in the upper atmosphere.",
    "The invoice is due thirty days after the delivery date.",
]
queries = embedder.encode_queries(["how do I reset my password?"])    # [1, 1024], unit length
scores = queries @ embedder.encode_passages(passages).T               # cosine similarity
# [[0.79, 0.02, 0.11]]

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

## Evaluation

Ten public English retrieval tasks (BEIR-style) and one similarity task, scored with the same data and
script for every model. Each model used its own documented prefixes and pooling. The metric is nDCG@10
(Spearman correlation for STS-B). Five tasks use the full corpus (scifact, nfcorpus, arguana, fiqa,
scidocs); the other five (trec-covid, quora, nq, hotpotqa, msmarco) use a corpus sampled to 100,000
documents that keeps every relevant document. Sampled corpora make those tasks easier, so the numbers are
comparable with each other but not with the public MTEB leaderboard.

| Model | Params | scifact | nfcorpus | arguana | fiqa | scidocs | trec-covid | quora | nq | hotpotqa | msmarco | **Avg** | STS-B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bge-base-en-v1.5 | 109M | 0.742 | 0.372 | 0.628 | 0.406 | 0.219 | 0.792 | 0.956 | 0.890 | 0.885 | 0.889 | **0.678** | 0.864 |
| e5-base-v2 | 109M | 0.728 | 0.352 | 0.525 | 0.398 | 0.188 | 0.704 | 0.942 | 0.908 | 0.879 | 0.891 | **0.651** | 0.865 |
| **Thelivu-750M-Embedding** | 373M | 0.661 | 0.334 | 0.467 | 0.387 | 0.178 | 0.646 | 0.946 | 0.818 | 0.863 | 0.798 | **0.610** | 0.797 |
| all-MiniLM-L6-v2 | 23M | 0.652 | 0.310 | 0.479 | 0.361 | 0.217 | 0.516 | 0.951 | 0.844 | 0.700 | 0.864 | **0.589** | 0.820 |
| sentence-t5-large | 335M | 0.518 | 0.315 | 0.373 | 0.432 | 0.156 | 0.484 | 0.940 | 0.829 | 0.618 | 0.758 | **0.542** | 0.854 |
| Thelivu base, no adapter | 373M | 0.057 | 0.027 | n/a | 0.002 | 0.010 | 0.017 | 0.240 | 0.001 | 0.028 | 0.012 | **~0.04** | 0.081 |

Other metrics (average over the ten tasks): MRR@10 0.656, Recall@10 0.607, Recall@100 0.735.

The adapter is strongest on question-style retrieval: quora, hotpotqa and fiqa are within 0.01 to 0.02 of
bge-base, and quora is ahead of e5-base. Web passage ranking (nq, msmarco) and argument and biomedical
retrieval (arguana, trec-covid) are where the compact bge-base and e5-base lead today.

**Full corpora.** Scored again on the full corpora of all ten tasks (up to 8.8 million documents for
msmarco), the average is 0.4771 at 1,024 dimensions. The five tasks that were already full are unchanged;
the larger corpora are harder for every retriever, so this number is not comparable with the sampled
table above.

**Stability.** The stage-1 recipe was trained with three seeds: 0.6036 ± 0.0024 average nDCG@10 at 1,024
dimensions.

### Smaller vectors

| Dimensions | Avg nDCG@10 | Share of 1,024 | Float32 storage per 1M vectors |
|---|---|---|---|
| 1,024 | 0.6098 | 100.0% | 4.1 GB |
| 512 | 0.6068 | 99.5% | 2.0 GB |
| 256 | 0.5953 | 97.6% | 1.0 GB |
| 128 | 0.5615 | 92.1% | 0.5 GB |

The Matryoshka loss is what makes the cut work: a control trained without it keeps only 0.4622 at 128
dimensions, against 0.5504 with it.

### Long documents

Tested on LongEmbed (2WikiMultihopQA, QMSum, SummScreenFD, NarrativeQA, needle, passkey) and MLDR-en (a
10,000-document sample). Average nDCG@10 over the five real tasks:

| Setting | Thelivu-750M-Embedding | bge-base | e5-base | all-MiniLM-L6 | bge-m3 (8k) |
|---|---|---|---|---|---|
| One vector per document (cut to the model's window) | **0.494** | 0.421 | 0.462 | 0.355 | 0.644 |
| Same 256-token chunks, best chunk wins | 0.790 | 0.789 | 0.831 | 0.758 | 0.843 |

- With one vector per document, the 2,048-token window beats every model tested with a 512-token window or
  shorter; the 8k-token models score higher.
- With ordinary chunked search, the context length makes no difference and the adapter is at bge-base
  level.
- Late chunking shines at finding one specific fact inside a long document: on the needle task the adapter
  keeps 0.76 to 0.92 accuracy from 256 to 32,768 tokens. On the real long-document tasks late chunking
  scored lower than plain chunks for every model, so use it for fact lookup in long manuals or contracts
  rather than as a general default.

## Limitations

- **Where other models lead.** On the ten-task average the adapter is within about 10% of bge-base and 6%
  of e5-base. The largest gaps are argument retrieval, biomedical question retrieval and sentence
  similarity; check these first on your own data.
- **Public benchmarks only.** Test with a few hundred of your own queries before choosing a retriever.
  Speed, memory and end-to-end RAG answer quality have not been measured yet.
- **Asymmetric by design.** Use `encode_queries` for questions and `encode_passages` for documents.
- **English only.** Other languages were not trained or tested.
- **Needs the base model.** The adapter loads only onto the Thelivu base it was trained on.

## Project layout

```
embed.py               the one entry point: prepare, info, benchmark, estimate, train, mine, evaluate, encode
embedding_config.yml   every setting; an unknown key is an error
src/embedder.py        TextEmbedder: vectors, late chunking, Matryoshka sizes
src/chunking.py        sentence and paragraph aware chunk splitting
src/lora.py            LoRA on the encoder projections
src/loss.py            masked InfoNCE over the Matryoshka sizes
src/gradcache.py       GradCache: large batches in bounded memory
src/plan.py            the deterministic step plan
src/cache.py           the token cache built by `prepare`
src/mining.py          hard-negative mining for stage 2
src/trainer.py         training loop with resumable checkpoints
src/evaluation.py      dev and benchmark evaluation
src/adapter_io.py      saving and loading adapters with the base fingerprint
test/                  unit and integration tests on a tiny model
```

## Tests

```bash
cd adapter/embedding_adapter
python -m pytest            # 93 tests, CPU only, about 20 seconds
```

The suite runs a tiny model, so it needs no base checkpoint and no GPU. It covers the step plan, the token
cache, the loss and GradCache against plain backpropagation, LoRA save and load, late chunking, resumed
training and the evaluation metrics.

The detailed run history (every experiment, including the ones that did not help) is kept in a local
`progress.md` beside this file, which is not published.

## License

- **This module's code** is covered by the [Thelivu License](../../LICENSE) at the repository root, like the
  rest of the repository.
- **The released adapter weights** (`adapter.safetensors`, `adapter_config.json`, `config.json`) are under
  the Apache License 2.0, as stated on the
  [model card](https://huggingface.co/Thelivu/Thelivu-750M-Embedding).
- **The base model, Thelivu-750M,** is under the Thelivu License. The adapter does nothing without the base
  and loads only onto it, so running the two together means following the base model's license for the
  base's part.

Commercial use of the base model is available under a separate written agreement; see [Contact](#contact).

## Contact

For collaboration or anything else:

- **Email:** sararavi.ar@gmail.com
- **GitHub:** [@saravanan-a-r](https://github.com/saravanan-a-r)
- **LinkedIn:** [saravanan-a-r](https://www.linkedin.com/in/saravanan-a-r/)
