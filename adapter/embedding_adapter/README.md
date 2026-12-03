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
