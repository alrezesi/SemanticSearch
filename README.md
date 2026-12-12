# Semantic Search over a Help Centre Corpus

A small, complete semantic search service: 120 help centre documents, a
Sentence Transformers model, a cached embedding index, cosine similarity
retrieval, an evaluation on 22 labelled queries, a comparison of three
embedding models and a FastAPI wrapper.

The point of the project is not the size of the stack. It is that the retrieval
quality is measured, the numbers are reproducible, and every design choice
(caching, normalisation, model choice) is justified by a measurement in
`reports/`.

**Measured result (default model, k = 5):** Recall@5 **0.9318**, MRR@5
**0.8447**, and 22 of 22 queries return an expected document. The keyword
baseline on the same queries reaches Recall@5 0.6818 and MRR@5 0.5750, and
misses four queries completely.

---

## Contents

1. [Quick start](#quick-start)
2. [How a query flows through the system](#how-a-query-flows-through-the-system)
3. [Part 1: what an embedding is](#part-1-what-an-embedding-is)
4. [Project layout](#project-layout)
5. [The data](#the-data)
6. [Evaluation method](#evaluation-method)
7. [Results](#results)
8. [Model comparison](#model-comparison)
9. [Keyword search versus semantic search](#keyword-search-versus-semantic-search)
10. [API](#api)
11. [Tests](#tests)
12. [Answers to the review questions](#answers-to-the-review-questions)
13. [Reproducibility](#reproducibility)
14. [Limitations](#limitations)

---

## Quick start

```bash
cd semantic-search
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                 # 52 tests
python experiments/evaluate.py   # writes reports/evaluation.md
python experiments/compare_models.py   # writes reports/model_comparison.md

uvicorn src.api:app --host 127.0.0.1 --port 8000
```

The first run downloads the model (about 90 MB) from the Hugging Face hub and
caches it. The experiments and the API embed the 120 documents once on first use
and reuse `.cache/index/` afterwards. If the hub is unreachable, a complete
snapshot placed in `.cache/models/<owner>__<name>/` is used instead.

Python 3.11 or newer. Everything runs on CPU; no GPU, database or vector store
is required.

---

## How a query flows through the system

The six required steps map to code like this:

1. **Read the documents** - `src/index.py:load_documents` parses
   `data/documents.jsonl`, rejects duplicate ids and empty text.
2. **Turn text into vectors** - `src/embeddings.py:embed_documents` calls
   `SentenceTransformer.encode(..., normalize_embeddings=True)`.
3. **Store the vectors so they are computed once** - `src/index.py:EmbeddingIndex`
   keeps a `(120, 384)` float32 matrix; `save`/`load` persist it to
   `.cache/index/<model>/{vectors.npy,meta.json}`. The cache key is the model
   name plus a SHA-1 fingerprint of the corpus, so changing one document or the
   model rebuilds it, and nothing else does.
4. **Embed the query** - one forward pass per request, about 25 ms on CPU.
5. **Compare** - one matrix-vector product (`vectors @ query`), about 0.11 ms
   for 120 documents.
6. **Return the top five** - `SemanticSearch.search` returns documents with
   their cosine score, sorted descending.

Because vectors are L2-normalised when written, `vectors @ query` *is* the
cosine similarity, so the scoring path does no extra division.

---

## Part 1: what an embedding is

### Embedding

An embedding is a fixed-length vector learned so that distance in the vector
space reflects meaning. `all-MiniLM-L6-v2` maps any sentence to 384 floats.
Nothing in the vector is human-readable; what matters is that two sentences
about the same thing land in nearby directions and unrelated sentences do not.

### Token embedding versus sentence embedding

| | Token embedding | Sentence embedding |
|---|---|---|
| Shape | one vector per token, `[sequence_length, hidden]` | one vector for the whole text, `[hidden]` |
| Context | a lookup table entry for a token id, the same in every sentence | computed from the whole sentence, so it changes with context |
| Typical source | embedding matrix inside the model | last hidden layer pooled over tokens (then usually projected/normalised) |
| Comparable across texts of different length | no | yes |

The sentence vector is derived from token states, not a separate kind of model:
run the tokens through the transformer, pool the resulting states into one
vector, and train that vector to be close for paraphrases.

### Why do two similar sentences end up close?

Sentence embedding models are trained with a contrastive objective: pairs that
mean the same thing are pulled together, random or contradictory pairs are
pushed apart. The model therefore learns to discard surface form (word order,
synonyms, inflection) and keep what the pair shares. Measured with
`all-MiniLM-L6-v2` on this machine, all vectors unit length:

| pair | cosine |
|---|---|
| "how do I reset my password" vs "I forgot my password and want to set a new one" | **0.8346** |
| "how do I reset my password" vs "the courier charges extra for bulky furniture" | **-0.0248** |

Same topic, different words: 0.83. Different topic: -0.02. That gap is the
entire mechanism of semantic search.

### Cosine similarity, with a worked example

Cosine similarity is the cosine of the angle between two vectors:

```
cos(a, b) = (a . b) / (||a|| * ||b||)
```

It ranges from -1 (opposite) through 0 (unrelated) to 1 (same direction).
Take a query vector `q = [1, 2, 1]`, `||q|| = sqrt(6) = 2.4495`, and two
document vectors:

```
d1 = [2, 0, 1]      d1 . q = 2 + 0 + 1 = 3
                    ||d1|| = sqrt(5) = 2.2361
                    cos = 3 / (2.4495 * 2.2361) = 0.5477

d2 = [1, 2, 2]      d2 . q = 1 + 4 + 2 = 7
                    ||d2|| = 3
                    cos = 7 / (2.4495 * 3) = 0.9526
```

So `d2` ranks above `d1`, which is what a search returns. Now scale `d2` by ten,
`d3 = [10, 20, 20]`: the dot product jumps from 7 to 70, but
`cos(q, d3) = 70 / (2.4495 * 30) = 0.9526`, identical to `cos(q, d2)`. Cosine
measures direction only, which is why long documents are not automatically
"more similar" than short ones.

### Why a high score does not mean a correct answer

The score says "these two texts sit in a similar direction", not "this document
answers the question". Three failure modes show up in this project's own
results: a closely related but wrong document can outrank the right one (query
`q07` ranks the gateway-timeout article above the failed-payment article), the
corpus may contain nothing that answers the question while still holding
topically similar text, and a question can be ambiguous ("point my own web
address at the store" pulled the embed-a-buy-button article to rank 1). Section
[Results](#results) lists each of these with the actual ranks.

A similarity score is evidence, not verification.

---

## Project layout

```
semantic-search/
├── README.md
├── requirements.txt
├── conftest.py              # shared test fixtures, deterministic fake embedder
├── pytest.ini
├── data/
│   ├── documents.jsonl      # 120 documents with id, category, title, text
│   └── queries.jsonl        # 22 queries with the expected document ids
├── src/
│   ├── embeddings.py        # model loading and normalisation
│   ├── index.py             # corpus loading, index build/save/load, search
│   ├── search.py            # SemanticSearch service + keyword baseline
│   ├── metrics.py           # Recall@k, MRR@k, labelled query loader
│   └── api.py               # FastAPI app (/search, /health)
├── experiments/
│   ├── evaluate.py          # one model, per-query report
│   └── compare_models.py    # three models, same data and queries
├── tests/                   # 52 tests
├── reports/                 # generated evaluation and comparison reports
└── .cache/                  # index cache, local model snapshots (git-ignored)
```

---

## The data

`data/documents.jsonl` holds 120 short help centre articles for a fictional
online store platform, twelve per category: account and security, billing,
orders and shipping, catalogue and inventory, payments, discounts, analytics,
integrations, storefront design, support.

`data/queries.jsonl` holds 22 labelled queries. Each line names the query and
the document ids that a human would accept as relevant:

```json
{"id": "q07", "query": "the customer paid but the order never appeared in the dashboard", "relevant": ["doc_050", "doc_059"]}
```

Four queries are deliberately worded so that keyword search fails (no shared
vocabulary), and two (`q21`, `q22`) contain exact identifiers (`SKU-1024`,
`ERR_GATEWAY_TIMEOUT`) where keyword search should win. The labels are written
by hand before running any model; no metric is derived from the similarity
scores themselves.

---

## Evaluation method

For every query the system returns five document ids. Those ids are compared
with the labelled `relevant` ids:

- **Recall@5** = `|relevant ∩ top5| / |relevant|`. Did the top five contain
  every expected document? Averaged over queries.
- **MRR@5** = `1 / rank` of the first relevant document in the top five, or 0
  if none appears. Averaged over queries. This rewards putting the right
  document first, which Recall@5 ignores.

Both live in `src/metrics.py` with unit tests covering the edge cases. The
keyword baseline is scored with exactly the same function, so the comparison
is apples to apples.

`experiments/evaluate.py` also records timings: document encoding (one-off),
query embedding, vector comparison, and total query latency.

---

## Results

Machine: Windows, CPU only, Python 3.14.5, `sentence-transformers` 6.3.0,
`torch` 2.15.0, `transformers` 5.27.0. Model:
`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). Full per-query table:
[`reports/evaluation.md`](reports/evaluation.md).

### Retrieval quality (k = 5, 22 queries)

| System | Recall@5 | MRR@5 | Queries with an expected document |
|---|---|---|---|
| Semantic search | **0.9318** | **0.8447** | 22/22 |
| Keyword baseline | 0.6818 | 0.5750 | 18/22 |

Semantic search ranked strictly better on 11 queries, keyword search on none,
and they tied on the other 11. No query returned zero relevant documents with
the semantic index.

The remaining 0.068 of Recall@5 is entirely made of queries where the label has
two expected documents and only one fits in the top five (`q07`, `q09`, `q15`).

### Timing

| Stage | Measured |
|---|---|
| Document encoding, 120 documents, cold | 4.66 s (about 39 ms per document) |
| Index load from cache | 2.0 ms (no encoding) |
| Query embedding (median of 22) | 25.15 ms |
| Vector comparison, 120 × 384 (median) | 0.119 ms |
| **Total query latency (median)** | **25.26 ms** |
| Process startup including model load | 25.11 s |

Query cost is dominated by the model forward pass, not by the comparison. That
is why the same code would still answer in tens of milliseconds with tens of
thousands of documents; the vector scan only becomes visible in the millions,
which is when an approximate index earns its complexity.

### Where the top five went wrong

| Query | What ranked first | Why |
|---|---|---|
| `q02` "no text message with my login code" | "Forgot your password" | the reset flow and the code delivery are one topic in embedding space; the correct article was rank 2 |
| `q07` "paid but no order in the dashboard" | `ERR_GATEWAY_TIMEOUT` article | both describe money that moved without an order appearing |
| `q12` "point my own web address at the store" | embed-a-buy-button article | "web address" and "embed on another site" share the vocabulary of URLs and pages |
| `q20` "keep a copy of shop data in case something breaks" | "Hide a product" | "keep ... data" and "keep its history" are close; the backup article was rank 4 |
| `q14` "where does the traffic come from" | Google Analytics integration | analytics and acquisition reports are two articles on one subject |

Every one of these is a "the right document is in the list, but not first"
case. That is exactly the failure a cross-encoder reranker fixes, and exactly
the case Recall@5 forgives while MRR@5 does not.

---

## Model comparison

Same 120 documents, same 22 queries, same gold labels. Full report:
[`reports/model_comparison.md`](reports/model_comparison.md).

| Model | Dim | Document encoding | Query latency (median) | Recall@5 | MRR@5 | Hits |
|---|---|---|---|---|---|---|
| `all-MiniLM-L6-v2` | 384 | 4.66 s | 23.6 ms | 0.9318 | 0.8447 | 22/22 |
| `all-mpnet-base-v2` | 768 | 30.74 s | 110.6 ms | 0.9318 | **0.8674** | 22/22 |
| `multi-qa-mpnet-base-dot-v1` | 768 | 32.55 s | 132.9 ms | 0.9318 | 0.7803 | 22/22 |
| keyword baseline | - | - | - | 0.6818 | 0.5750 | 18/22 |

### Which model won

`all-mpnet-base-v2` has the best ranking quality: MRR@5 0.8674 against 0.8447
for the small model, a gain of 0.023, about half a rank position on average
over 22 queries. It wins on `q02`, `q07`, `q14` and `q20` (pushing the expected
document to rank 1), and loses on `q03`, `q15`, `q18` and `q21`.

Recall@5 is identical for all three models. With 120 well-separated documents,
five slots are enough for every model, so the metric saturates and only MRR
separates them. This is a property of the corpus, not evidence that the models
are equally good; on a corpus of thousands of documents recall would separate
them too.

### Was the extra cost worth it

No, not here, and the numbers say why:

- **Cost:** 6.6× longer document encoding (30.7 s vs 4.7 s) and **4.7× slower
  queries** (111 ms vs 24 ms) on CPU, for a 768-dimension index that is twice
  as large.
- **Gain:** 0.023 MRR, i.e. roughly one position on half the queries, with no
  recall gain at all.

The smaller model answers in 25 ms with 93 % Recall@5, so it is the default
(`DEFAULT_MODEL` in `src/embeddings.py`). `all-mpnet-base-v2` is worth switching
to only if top-1 precision has direct business value, such as auto-answering a
customer without a human reading the result. With 22 queries, a 0.023 MRR gap
is also within the noise of the label set; a 200-query set would be needed
before treating it as a real advantage.

`multi-qa-mpnet-base-dot-v1` is the interesting negative result: it is the only
model trained specifically for question-to-passage retrieval, and it scored
worst on MRR (0.7803). It expects short questions against longer passages and
was trained with dot-product scoring; on 120 short articles with normalised
cosine it loses more top-1 positions than it gains (`q02` rank 4, `q19` rank 4).
That is a reminder that "trained for retrieval" is not automatically better for
a different retrieval shape.

---

## Keyword search versus semantic search

The baseline is an IDF-weighted token overlap: a document scores 1.0 if it
contains every meaningful query word, 0.0 if it shares none, and documents with
no match are not returned at all. No stemming, no synonyms.

| Query | Keyword rank | Semantic rank | What happened |
|---|---|---|---|
| `q02` "not receiving the text message with my login code" | miss | 2 | the article says "one-time codes", "phone number", "authenticator"; few shared words |
| `q05` "buy an item that is currently sold out" | miss | 1 | the article talks about "pre-orders" and "continue selling when out of stock" |
| `q07` "paid but no order appeared in the dashboard" | miss | 2 | the article says "authorisation", "attempts", "provider" |
| `q12` "point my own web address at the store" | miss | 3 | the article says "domain", "DNS records", "registrar" |
| `q21` "SKU-1024 needs a different code" | 1 | 1 | exact token `sku`: both find it |
| `q22` "ERR_GATEWAY_TIMEOUT keeps appearing" | **1** | 1 | exact error code: keyword match is instant and unambiguous |

Semantic search wins where the answer uses different words, which is the whole
point. The keyword baseline is not useless, though: exact identifiers, product
codes, error strings and rare names are exactly what an embedding blurs, and
nothing in this table shows the semantic index beating a plain match on a
literal string. That is the argument for hybrid search in the last section.

---

## API

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Interactive docs at `http://127.0.0.1:8000/docs`.

### GET /health

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{"status":"ok","model":"sentence-transformers/all-MiniLM-L6-v2","documents":120,
 "dimension":384}
```

`status` is `ok` when an index is loaded, `degraded` when the service is up but
could not build one. `/health` always answers 200 so a monitor can read it.

### POST /search

Request body: `query` (string, required) and `top_k` (integer, 1-50, default 5).

```bash
curl -s -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"I cannot remember the code that unlocks my account","top_k":3}'
```

Measured response (trimmed to two results):

```json
{"query":"I cannot remember the code that unlocks my account",
 "model":"sentence-transformers/all-MiniLM-L6-v2","top_k":3,"took_ms":71.45,
 "results":[
   {"doc_id":"doc_001","title":"Change your password",
    "text":"Open Settings, then Security, and choose Change password. ...",
    "score":0.505941},
   {"doc_id":"doc_012","title":"Verify your phone number",
    "text":"A verified mobile number is required for password recovery ...",
    "score":0.490775}
 ]}
```

`took_ms` includes the query embedding and the vector scan. A cold first request
includes model warm-up, which is why it is higher than the 25 ms median.

### Defined error behaviour

| Situation | Status | Body |
|---|---|---|
| `query` missing, empty or whitespace | 422 | Pydantic validation detail |
| `query` not a string | 422 | Pydantic validation detail |
| `top_k` outside 1-50, or not a number | 422 | Pydantic validation detail |
| Index is empty (no documents) | 503 | `{"detail": "no documents are indexed"}` |
| Model failed while encoding | 500 | `{"detail": "the embedding model failed: ..."}` |
| Startup could not load a model or corpus | 503 on `/search`, `degraded` on `/health` | message in `detail` |

Configuration is read from the environment, so the model can be swapped without
touching code:

| Variable | Default |
|---|---|
| `SEMANTIC_SEARCH_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` |
| `SEMANTIC_SEARCH_DOCS` | `data/documents.jsonl` |
| `SEMANTIC_SEARCH_CACHE` | `.cache` |

---

## Tests

```bash
python -m pytest          # 52 passed
```

| File | Covers |
|---|---|
| `tests/test_embeddings.py` | zero-vector normalisation, the real model places a paraphrase closer than unrelated text |
| `tests/test_index.py` | index build shape, save/load round-trip, stale-cache rejection, corpus validation (invalid JSON, empty file, duplicate ids), the 120-document corpus |
| `tests/test_search.py` | descending scores, `top_k` limits, blank query, invalid `top_k` values, empty corpus, cache reuse across instances, keyword baseline behaviour |
| `tests/test_metrics.py` | Recall@k and MRR@k edge cases, ranking truncation, aggregate report, every gold id exists in the corpus |
| `tests/test_api.py` | `/health`, `/search`, all 422 cases, 503 on an empty index, 500 when the model raises, startup failure |
| `tests/test_lexical_vs_semantic.py` | one query where keyword search scores the right document 0.0 and semantic search ranks it first |

Most tests use a deterministic hashed bag-of-words embedder, so they need no
model. The two tests that need the real model (the paraphrase comparison and the
keyword-versus-semantic case) skip automatically when it cannot be loaded; the
whole suite takes about 28 s.

---

## Answers to the review questions

**How does an embedding differ from the output of the last transformer layer?**

The last hidden layer is a matrix, one vector per token, and each row is
contextual: the vector for "bank" in "river bank" differs from the one in "bank
account". It is still a sequence, so two sentences of different lengths produce
different shapes and cannot be compared directly. An embedding model adds a
pooling step plus training on a similarity objective, so what it returns is one
vector per text, of fixed size, in a space where cosine distance means
semantic distance. The last layer is *inside* the model; the sentence embedding
is the output contract on top of it.

**Why is pooling needed for sentence embeddings?**

A transformer returns `sequence_length × hidden` activations. Every downstream
use needs a single comparable unit: a matrix cannot be stored per document,
indexed, or compared with another document's matrix of a different length. Mean
pooling (what these models use) averages the token states, giving a
length-independent vector; CLS pooling takes the first token's state instead;
max pooling takes the strongest activation per dimension. Pooling is also where
a lot of the "meaning" is compressed: averaging lets many tokens contribute to
every dimension, instead of one token per vector. The model is then trained
through the pooled vector, so the pooling choice is part of the learned model,
not a post-processing afterthought.

**Cosine similarity versus dot product?**

`a . b` grows with both angle and length; cosine divides out the lengths and
keeps only the angle. Two identical-direction vectors of different magnitude
have dot products 7 and 70 but the same cosine (the worked example above). For
search, this matters when document length or vector magnitude correlates with
something irrelevant: a long article would otherwise win by norm alone. This
project normalises every vector at write time, which makes the two scores
identical and lets a single matrix-vector product compute cosines. Some models
(`multi-qa-...-dot-v1`) are trained for raw dot product and expect it; if you
switch scoring, retrain or at least renormalise consistently, as done here.

**Why does semantic search sometimes rank the wrong document first?**

Because nearest is not the same as correct. The embedding compresses a text into
384 numbers, so it keeps topic and tone and loses specifics: a refund article and
a return article are nearly the same direction, and a timeout article and a
"payment succeeded without an order" article share the notion of money moving
without a visible result (our `q07`). Short queries are ambiguous ("web address"
matched an embed-a-buy-button article, `q12`), boilerplate phrases ("in case
something breaks") pull unrelated documents, and the corpus may simply have no
article that answers the question, in which case the best available neighbour is
still wrong. Nothing in the pipeline verifies that the top result actually
answers the query; that is what a cross-encoder reranker or an LLM reading the
top five adds.

**Recall@5 versus MRR@5?**

Recall@5 asks "did the top five contain the relevant documents" and ignores
order; MRR@5 asks "how high was the first relevant document" and ignores the
rest. They fail differently: a system that puts the right document 5th gets full
recall and 0.2 reciprocal rank, while a system that puts it 1st gets 1.0 for
both. This project shows the split clearly: all three embedding models score
Recall@5 0.9318, but their MRR@5 ranges from 0.7803 to 0.8674, because they
disagree about ordering, not coverage. Use recall when a human will read the
list, MRR when only the first hit is shown.

**When should hybrid search replace pure semantic search?**

When the query contains tokens whose exact form carries the meaning: SKU and
product codes, error identifiers (`ERR_GATEWAY_TIMEOUT`), order numbers, file
names, proper nouns, or domain jargon the model has never seen. A dense vector
smooths exactly that information away, while a lexical index matches it
instantly; our `q21` and `q22` are found by both, but only the keyword side is
guaranteed. Hybrid search combines the two ranked lists (reciprocal rank fusion
or a weighted score) and is the default choice when the corpus mixes natural
language questions with identifiers, when users type two-word keyword queries,
or when a large share of queries are out-of-vocabulary. Pure semantic search is
the better starting point for conversational questions over prose, which is the
case this corpus models.

---

## Reproducibility

- All numbers in this README and in `reports/` come from running the code in
  this folder on the machine described under [Results](#results); nothing is
  estimated.
- The corpus and query labels are versioned in `data/`. The index cache is keyed
  by model name and corpus fingerprint, so a stale cache cannot silently serve
  old vectors.
- Re-running `python experiments/evaluate.py` and `python experiments/compare_models.py`
  reproduces the tables; timings move by tens of percent between runs with
  machine load, metrics do not vary at all.
- If you change `data/`, the fingerprints change, the index is rebuilt on the
  next run, and the reports must be regenerated.

---

## Limitations

- 120 documents is a demo scale. The vector scan is brute force, which is fine
  here and not fine at a million documents; that is when an approximate index
  (HNSW, IVF) and a vector database become justified.
- 22 labelled queries is enough to compare systems, not enough to separate
  models whose MRR differs by 0.02. The full per-query tables are in the
  reports so the noise is visible rather than hidden in an average.
- One relevant document per query for half the queries means Recall@5 mostly
  measures "is it in the top five", not "is the ranking good".
- The keyword baseline is deliberately simple (IDF-weighted overlap, no
  stemming). A tuned BM25 would be a stronger baseline, and a fairer opponent
  for the hybrid search argument.
- No reranking stage, no query expansion, no chunking of long documents. Each
  would change the numbers and each is a separate, measurable step.
