# Gujarati–English RAG Eval: how much worse is RAG in Gujarati, and what fixes it?

Using the same 50 questions on Indian government schemes in English and Gujarati, **retrieval works
equally well in both languages, but answers from a small local model fall from about 0.67 in
English to 0.21–0.30 in Gujarati**. An LLM judge reported about 0.78 for both. The judge could not
tell good Gujarati from broken Gujarati.

## Results

### Retrieval (`results/retrieval_summary.csv`, 40 answerable questions per cell)

| Variant | Hit@5 doc en / gu | MRR en / gu | Hit@5 gold chunk en / gu |
|---|---|---|---|
| R1 vector (bge-m3) | 1.000 / 1.000 | 0.975 / 0.981 | 0.900 / 0.900 |
| R2 hybrid (vector + BM25, RRF) | 0.975 / 0.925 | 0.955 / 0.906 | 0.925 / 0.825 |
| R3 translate-then-retrieve | 0.975 / 0.925 | 0.955 / 0.863 | 0.925 / 0.825 |
| **R4 vector + reranker** | **1.000 / 1.000** | **0.983 / 0.988** | **0.950 / 0.925** |

"Gold chunk" means the chunk that holds the exact sentence of the answer. It is stricter than finding
the right document.

### Answers (`results/answer_summary_human.csv`, 50 questions per cell, R1 and R4 only)

Every answer was graded by hand against the gold answer (yes = 1, partial = 0.5, no = 0). The judge
column is the automatic grade from qwen2.5:3b.

| Variant | Lang | LLM judge | **Hand-graded** |
|---|---|---|---|
| R1 vector | English | 0.77 | **0.68** |
| R1 vector | Gujarati | 0.79 | **0.30** |
| R4 rerank | English | 0.80 | **0.66** |
| R4 rerank | Gujarati | 0.78 | **0.21** |

By question type, hand-graded (`results/answer_by_type_human.csv`):

| Type | R1 en | R1 gu | R4 en | R4 gu |
|---|---|---|---|---|
| Factual (30) | 0.767 | 0.283 | 0.817 | 0.217 |
| Multi-hop (10) | 0.600 | 0.250 | 0.450 | 0.300 |
| Unanswerable (10): correct refusal | 0.500 | 0.400 | 0.400 | 0.100 |

![Judge vs hand-graded](results/answer_quality.png)

**LLM judge agreement with hand labels** on the 160 answerable answers: English 62/80, Gujarati
**17/80**. On the 20-answer spot check (`results/judge_check.csv`): 9/10 English, 3/10 Gujarati.

## Data

- 26 public documents (13 English, 13 Gujarati; `sources.csv`). 11 central schemes, each with an
  English and a Gujarati PIB press release: PM-KISAN, Jan Suraksha, Jan Dhan, Ujjwala, PMAY-Urban,
  Ayushman Bharat 70+, Sukanya Samriddhi, PM-Surya Ghar, PM Vishwakarma, PMFBY and PMMVY. Also 2
  Gujarat state schemes: Manav Kalyan (2 Gujarati documents + 1 English) and Kunvarbai nu Mameru (English).
- 258 chunks (200 words, 40-word overlap), text normalised with NFKC.
- **Test set:** 50 questions, each in English and Gujarati: 30 factual, 10 multi-hop, 10 unanswerable.
  An AI assistant drafted them from the documents, and every gold answer was checked against the
  source text. The unanswerable questions are traps: the document has a nearby fact but not the asked
  one. For example, it says "₹5,000 in two instalments" when the question asks for the *first*
  instalment.

## Approach

- **Embeddings:** BAAI/bge-m3 (multilingual, supports Gujarati).
- **R2 hybrid:** BM25 + vector, merged with Reciprocal Rank Fusion.
- **R3:** translate the Gujarati question to English with the LLM, then retrieve.
- **R4:** take 20 vector candidates and rerank them with BAAI/bge-reranker-v2-m3; keep the top 5.
- **Answering:** qwen2.5:3b (Ollama, local) gets the top-5 chunks. The prompt asks for an answer with
  `[chunk id]` citations, or `NOT_FOUND` if the chunks do not contain the answer.
- **Grading:** a rule for unanswerable questions (the answer must contain `NOT_FOUND`), an LLM judge
  for the rest, then hand grading of all answers because the judge failed on Gujarati.
- **Tests** (`tests/test_pipeline.py`): the whole pipeline on fake data with fake models, no downloads.

## Error analysis

- **Retrieval is not the problem.** For 48 of the 55 wrong Gujarati answers, the gold chunk *was*
  in the top 5. The generator failed.
- **Gujarati generation failures:** long, repetitive or garbled text (the median Gujarati answer is
  297 characters; English, 162); numbers taken from the wrong scheme (for example "₹5 lakh cover" for
  a PM-KISAN question); 3 answers in Hindi script and 3 in English for Gujarati questions.
- **Hallucination on unanswerable questions:** the model often fills the gap with a nearby number
  ("₹5,000 in the first instalment", "cover until age 50"), not `NOT_FOUND`.
- **Grading rule too strict:** 7 real refusals were marked wrong by the exact-word `NOT_FOUND` rule
  (for example "the document does not give the last date"). The hand check counts them
  (`results/unanswerable_human_check.csv`).
- **English failures** are mostly false `NOT_FOUND` on answerable questions (9 answers) and missing
  parts of multi-hop answers.
- **Citations:** only 14 of 200 answers cited a chunk, all in English.

## What didn't work

- **The LLM judge in Gujarati.** A 3B model judging its own Gujarati says "yes" to almost anything (53
  of 77 Gujarati "yes" grades were wrong). Without the hand check, this project would have reported
  "Gujarati is as good as English".
- **BM25 in Gujarati (R2).** Hybrid search was slightly *worse* than pure vector search in Gujarati
  (gold chunk 0.825 vs 0.900). A likely reason: Gujarati attaches suffixes to words (યોજનામાં = "in the
  scheme"), so exact word matching misses.
- **Translate-then-retrieve (R3)** gave no gain over R1.
- **The reranker helps retrieval, not answers:** R4 finds the gold chunk more often but its answers
  are not better, because the 3B generator is the bottleneck.
- **Compute:** about 2.3 minutes per answer on a laptop CPU (answer + judge). R2 and R3 were therefore
  evaluated for retrieval only. More CPU threads (6 not 4) made it *slower*.
- **PDF ligatures:** "reﬁlls" (one ligature character) broke keyword search until NFKC normalisation
  was added.

## How to run

```bash
pip install -r requirements.txt
python -m tests.test_pipeline          # plumbing test, no downloads, no models

# 1. Documents listed in sources.csv
python -m src.download                 # -> data/raw/<doc_id>.pdf/.html, skips files you already have
python -m src.check_extraction         # check that Gujarati text extracts correctly

# 2. Chunk + index (bge-m3 is ~2 GB; on a slow laptop use notebooks/colab_index.ipynb)
python -m src.ingest
python -m src.index

# 3. Evaluate
python -m eval.check_testset           # validates eval/testset.csv
python -m eval.run_eval --retrieval-only --limit 5   # quick test
python -m eval.run_eval                # long Ollama run; RESUMABLE
```

**Resumable runs:** `run_eval` appends every row to `results/answers.csv` as soon as it is done. If the
run stops (Ctrl+C, laptop sleep, Ollama crash), run the same command again: rows already in the file
are skipped. `results/judge_check.csv` is never overwritten, so hand labels are safe.

## Next steps

- Run the generator with a larger multilingual model (7B+) on a free Colab GPU. That is the single
  change most likely to fix the Gujarati answers.
- Use a stronger judge, or one that reads Gujarati well, and measure its agreement with hand labels
  before trusting it.
- A Gujarati-aware BM25 (stemming or subword tokens).

## Tech stack

Python · BAAI/bge-m3 embeddings · BAAI/bge-reranker-v2-m3 · BM25 (rank_bm25) · Reciprocal Rank Fusion · Ollama (qwen2.5:3b) · PyMuPDF · BeautifulSoup · pandas

## Project structure

```
gujarati-english-rag-eval/
├── src/                  download, extraction check, chunking, indexing, retrieval variants, generation
├── eval/                 50-question test set, evaluation run, error analysis, summaries
├── results/              retrieval and answer tables, human grades, judge check, charts
├── notebooks/            Colab notebook for building the index on a GPU
├── tests/                full-pipeline test with fake models (no downloads)
├── sources.csv           the 26 public documents used
└── config.yaml
```

## Data handling

- The source documents are public government press releases and scheme pages, listed in `sources.csv`. The raw HTML and the vector index are not committed; `python -m src.download` fetches the documents and `python -m src.index` rebuilds the index.
- The test set questions were drafted with an AI assistant and every gold answer was checked against the source text by hand.

## Author

**Drashti Padhiyar** · B.E. Computer Science Engineering, LJ University · [LinkedIn](https://linkedin.com/in/drashti-padhiyar) · [GitHub](https://github.com/dp12806)

Released under the [MIT License](LICENSE).
