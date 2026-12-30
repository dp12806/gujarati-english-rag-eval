# BUILD LOG: Gujarati–English RAG Eval

**Question:** How much worse is retrieval-augmented generation (RAG) when users ask in Gujarati
instead of English, and which fix closes the gap?

Follow the steps in order. Each step has a **check**: don't continue until it passes.

---

## 0. Requirements
- Python 3.10+ (the code uses `str | None` type hints)
- Ollama with `qwen2.5:7b` (or `gemma2:9b` for better Gujarati; set it in `config.yaml`)
- ~3 GB free disk for bge-m3 + reranker (downloaded automatically by sentence-transformers)
- Optional: Google Colab (free T4 GPU) for embedding, via `notebooks/colab_index.ipynb`

```
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Plumbing test (no models, no data, no network)
```
python -m tests.test_pipeline
```
**Check:** last line is `All plumbing checks passed.`
It tests: chunking + Gujarati detection, BM25 + vector index, all 4 retrieval variants, RRF,
end-to-end `evaluate()` with fake LLM/judge, resumable runs (no duplicate rows), summaries,
error analysis, and the downloader's filename logic.

## 2. Collect documents
1. Fill `sources.csv` (one row per document: doc_id, url, language, title, publisher, accessed_date, notes).
   Delete or keep the `example_` rows (the downloader skips them).
2. Download:
   ```
   python -m src.download
   ```
   **Check:** one `OK` line per document; files appear in `data/raw/<doc_id>.<ext>`.
   Government sites sometimes block scripts, return an HTML error page, or serve `.aspx`
   (saved as `.bin`). **Open every file.** Save failed ones manually from the browser.
   Fill `accessed_date` by hand.
3. Aim for 20–30 documents, ideally the same scheme in both English and Gujarati.

## 3. Check Gujarati text extraction (most important step)
```
python -m src.check_extraction
```
**Check:** Gujarati documents show **> 30% Gujarati characters** and the sample text is readable
Gujarati. If a file shows garbage Latin text or "PROBLEM: almost no text", it uses a legacy font or
is a scanned image: replace it (use the HTML page or another PDF).

## 4. Ingest and index
```
python -m src.ingest      # → data/processed/chunks.parquet
python -m src.index       # → data/index/vectors.npy + bm25.pkl (downloads bge-m3 ~2 GB)
```
**Check:** ingest prints the chunk count and documents per language; index prints `Indexed N chunks`.
Slow on a laptop? Use `notebooks/colab_index.ipynb` (upload `raw.zip`, run, download the zip of
`data/processed` + `data/index`). **Use the same numpy and rank_bm25 versions on Colab and laptop**:
`bm25.pkl` is a pickle and may not load across numpy 1.x / 2.x. If it fails, rebuild only BM25 locally.

## 5. Write the test set (the most valuable part)
Copy `eval/testset_template.csv` → `eval/testset.csv`. Write ~50 questions:
- each question in **English and Gujarati** with the same meaning
- `type`: factual / multihop / unanswerable (answer `NOT_FOUND`, no gold doc)
- `gold_doc_id` = file name without extension; `gold_snippet` = a short exact phrase from the document
**Never invent facts.** Every gold answer must come from the documents.

## 6. Run the evaluation
```
python -m eval.run_eval --retrieval-only --limit 5    # quick smoke test
python -m eval.run_eval --limit 2                     # try with Ollama
python -m eval.run_eval                               # full run
```
- **Resumable:** rows are appended to `results/answers.csv` as they finish; re-running skips
  rows already done (same id, lang, variant). Stop with Ctrl+C and continue later.
- **After changing model, prompt or chunking, delete `results/answers.csv`**, or old rows are kept.
**Check:** `results/retrieval_summary.csv` and `results/answer_summary.csv` exist.

## 7. Validate the LLM judge
Open `results/judge_check.csv` (created once, never overwritten). Fill `human_correct`
(yes / partial / no) for each row yourself. Then:
```
python -m eval.summarize
```
**Check:** prints `LLM judge agrees with your labels on X% of N answers` and saves the charts.
Rows where the judge returned `unparsed`: search `answers.csv` for them and check by hand.

## 8. Error analysis
```
python -m eval.error_analysis              # → results/error_sheet.csv (failures only)
# fill failure_category: retrieval_miss / wrong_chunk / translation_error /
#                        hallucination / should_have_refused / other
python -m eval.error_analysis --summarize  # → counts by language + results/failure_categories.png
```
Editing in Excel: keep or delete all the `#` header lines, and save as **CSV UTF-8**.
The sheet won't be overwritten once labelled unless you pass `--overwrite`.

## 9. README
Fill the TODO sections from the files in `results/`. Never type numbers that aren't in a results file.

---

## File map
| File | What it does |
|---|---|
| `config.yaml` | paths, chunk size, model names, top-k, variants |
| `sources.csv` | list of documents to download (template) |
| `src/download.py` | downloads sources.csv URLs (stdlib only, skips existing, safe file names) |
| `src/check_extraction.py` | % Gujarati Unicode per file → detects legacy-font PDFs |
| `src/ingest.py` | extract text (PDF/HTML/TXT) → clean → overlapping word chunks + language tag |
| `src/index.py` | bge-m3 embeddings (numpy) + BM25 index |
| `src/retrieve.py` | R1 vector, R2 hybrid (RRF), R3 translate-then-retrieve, R4 rerank |
| `src/generate.py` | prompts: answer with citations / NOT_FOUND, translate, judge (JSON) |
| `eval/run_eval.py` | `evaluate()` loop (resumable) + `summarize()`; `main()` wires real models |
| `eval/summarize.py` | charts + judge agreement |
| `eval/error_analysis.py` | failure sheet + category summary chart |
| `eval/testset_template.csv` | test set columns |
| `notebooks/colab_index.ipynb` | run ingest + index on a Colab GPU |
| `tests/test_pipeline.py` | plumbing tests with fake models |

## Change history
| Date | Version | Change | Verified by |
|---|---|---|---|
| 2026-12-09 | v0.1 | Starter: extraction check, ingest, numpy+BM25 index, 4 retrieval variants, answer/judge, eval, summarize, test set template, plumbing test | plumbing test passed |
| 2026-12-09 | v0.2 | `sources.csv` + `src/download.py`; `run_eval.py` refactored into resumable `evaluate()`; fixes: judge_check crash with < 20 answers, judge_check no longer overwrites labels, hit_doc read back from CSV correctly; `eval/error_analysis.py`; `notebooks/colab_index.ipynb`; tests extended (end-to-end, resume, summaries, error analysis, downloader helpers); README "How to run" updated | **`python -m tests.test_pipeline`: passed**; notebook validated as nbformat 4 (14 cells) |
| 2026-12-10 | laptop run 1 | **What:** first setup on a Windows laptop: `.venv` (Python 3.12), `pip install -r requirements.txt`, Step 1 plumbing test. No code changes. **Why:** Step 1 must pass before real documents/models. | `python -m tests.test_pipeline` → `All plumbing checks passed.` (18 s) |
| 2026-12-10 | laptop run 1 | **What:** filled `sources.csv` with 26 official documents (13 en, 13 gu): 11 central schemes as English/Gujarati PIB press-release pairs (PM-KISAN, Jan Suraksha, PMJDY, PMUY, PMAY-U 2.0, PM-JAY 70+, Sukanya Samriddhi, PM Surya Ghar, PM Vishwakarma, PMFBY, PMMVY) + 4 Gujarat-state docs (Manav Kalyan ×3, Kunvarbai nu Mameru). Removed the `example_` rows. **Why:** Step 2. Each URL was fetched and Gujarati Unicode was checked first. | `python -m src.download` → 26 OK, 0 failed |
| 2026-12-10 | laptop run 1 | **What:** Steps 3–4: extraction check, ingest, index. No code changes. **Why:** build the retrieval index. | `python -m src.check_extraction` → all 13 gu files 81–97% Gujarati; `python -m src.ingest` → 258 chunks from 26 documents (13 en / 13 gu); `python -m src.index` → `Indexed 258 chunks` (515 s on CPU) |
| 2026-12-10 | laptop run 1 | **What:** `eval/run_eval.py` `retrieval_metrics()` accepts alternatives separated by `\|` in `gold_doc_id` and `gold_snippet` (new helper `alternatives()`); a single id works as before. **Why:** the corpus has an English and a Gujarati version of each scheme, but a question had one gold doc, so a Gujarati question that correctly found the Gujarati document would have counted as a miss. That would make Gujarati look worse than it is. | Hand check: pair hit / single hit / no gold all correct; plumbing test passes |
| 2026-12-10 | laptop run 1 | **What:** `tests/test_pipeline.py` no longer asserts that the real `sources.csv` has only `example_` rows; it now checks every real row has a safe doc_id and a URL (skipping of `example_` rows is still tested on a temp file). **Why:** the template assertion broke once the real sources were filled in. | `python -m tests.test_pipeline` → `All plumbing checks passed.` |
| 2026-12-10 | laptop run 1 | **What:** new `eval/check_testset.py` (`python -m eval.check_testset`) + `eval/reading_pack/<doc_id>.txt` (clean text of each document, the same text that was indexed). **Why:** check the test set before spending model time: unique ids, valid types, Gujarati script in `question_gu`, gold docs exist, each gold snippet appears word for word inside one indexed chunk (as run_eval looks for it), unanswerable = NOT_FOUND. | Used to validate `eval/testset.csv` |
| 2026-12-11 | laptop run 1 | **What:** `eval/testset.csv` written: 50 questions (30 factual, 10 multihop, 10 unanswerable), English + Gujarati, covering all 11 paired schemes + Manav Kalyan + Kunvarbai; paired questions list both docs and an English\|Gujarati snippet. **Why:** Step 5. | `python -m eval.check_testset` → `Test set OK`; spot-checked q031 (Rs. 228 pro-rata), q033 (Rs 78,000; >300 units), q034 (5,000 + 6,000), q036 (Rs.300 × 9 refills) and 4 unanswerables (q041/q042/q044/q049: no matching text) against the reading pack |
| 2026-12-11 | laptop run 1 | **What:** `src/ingest.py` `clean()` now applies Unicode NFKC normalization. **Why:** `pmuy_en` has 32 typographic ligatures (ﬀ ﬁ ﬂ), e.g. "reﬁlls", so keyword search for "refills" fails. NFKC leaves the Gujarati files unchanged and no gold snippet contains a ligature. **Re-ingest + re-index still to do** (before Step 6). | `clean('re\ufb01lls')` → `refills`; plumbing test passes |

| 2026-12-11 | laptop run 1 | **What:** re-ingest + re-index with the NFKC `clean()`; `eval/reading_pack` refreshed. **Why:** apply the ligature fix before Step 6. Ran with `OMP_NUM_THREADS=4` to keep the laptop cool. | `python -m src.ingest` → 258 chunks from 26 documents (13 en / 13 gu); `python -m src.index` → `Indexed 258 chunks` (573 s total); 0 ligature characters left, "refills" now in 5 chunks; `python -m eval.check_testset` → `Test set OK` |
| 2026-12-11 | laptop run 1 | **What:** `config.yaml` llm/judge_llm `qwen2.5:7b` → `qwen2.5:3b`; new `num_threads: 4`; `src/generate.py` `llm_fn()` takes `num_threads` and always sets `num_predict: 512`; `eval/run_eval.py` passes `num_threads`. **Why:** 7b was not installed and is ~2× heavier; to keep laptop load low. `num_predict` stops a looping small model (seen in the MCP project). Limitation: 3b is weak in Gujarati. | `py_compile` OK |

| 2026-12-11 | laptop run 1 | **What:** Step 6a retrieval-only evaluation: `python -m eval.run_eval --retrieval-only --limit 5`, then the full 50 questions × en/gu × 4 variants = 400 rows (`OMP_NUM_THREADS=4`, Ollama `num_threads: 4`). Downloaded bge-reranker-v2-m3. **Why:** retrieval quality first; the answer + judge run takes hours, so it runs separately. | limit-5 run: all 1.0 (599 s); full run exit 0 (4459 s); `results/answers.csv` 400 rows, `results/retrieval_summary.csv` |
| 2026-12-11 | laptop run 1 | **What:** `summarize()` in `eval/run_eval.py` also reports `hit_snippet` (was the chunk holding the gold sentence retrieved?). **Why:** document-level hit is almost 1.0 for every variant (each question names its scheme), so it cannot separate the variants; the snippet level is stricter. | Summary regenerated from the saved rows (no re-run); `python -m tests.test_pipeline` → `All plumbing checks passed.` |
| 2026-12-11 | laptop run 1 | **What:** started the answer + judge run (all 4 variants): `--limit 5` took 5095 s (~2 min per row: answer + judge, long Gujarati prompts on CPU). The full run reached 55 answered rows, then the laptop slept 16:23–21:05 and the run paused. Stopped it. **Why:** at ~2.4 min/row the remaining 345 rows would need ~14 h. | `results/answers.csv` 55 rows with answers; resume keeps them |
| 2026-12-11 | laptop run 1 | **What:** `config.yaml` `eval.variants` → `[R1_vector, R4_rerank]` for the answer run. `summarize()` gets `answer_variants` so leftover R2/R3 answers (q001–q007 only) are not averaged, and `answer_summary.csv` now has an `n` column. **Why:** R1 and R4 were the best retrieval variants; R2/R3 changed few results, so answering them adds little for ~9 h of CPU. Their retrieval rows stay in the retrieval summary. | `python -m tests.test_pipeline` → `All plumbing checks passed.`; run restarted with resume |
| 2026-12-11 | laptop run 1 | **What:** `config.yaml` `num_threads` 4 → 6 at 23:10, then restarted the R1+R4 answer run (75/200 rows were done). **Why:** to finish sooner; at 4 threads CPU was ~27% on the 10-core i7-13620H and each row took ~2.3 min. Thread count changes only speed, not the answers (temperature 0). | Resume skipped the 75 finished rows; per-row time measured after restart |
| 2026-12-11 | laptop run 1 | **What:** `num_threads` 6 → back to 4 at 23:22; restarted the run (79/200 rows done). **Why:** 6 threads was slower (4 rows in ~13 min, ~3.2 min/row vs ~2.3 at 4 threads) and CPU rose to ~65% (from ~27%). Likely cause: extra threads land on the i7's slower E-cores, and llama.cpp waits for the slowest thread. | Timed rows q020 en/gu R1/R4 from the 6-thread log; CPU via `Get-Counter` |
| 2026-12-14 | laptop run 1 | **What:** answer + judge run (R1, R4) finished: 200 answered rows. The laptop slept twice (Dec 11 16:23–21:05, Dec 12 09:29–Dec 14 11:19); resume continued each time. Old unlabelled `judge_check.csv` (limit-5 sample, all 4 variants) renamed `judge_check_limit5_unused.csv` so a fresh sample was drawn. **Why:** the old sample covered only q001–q005. | last process exit 0 (220863 s wall-clock incl. sleep); `answer_summary.csv` n=50 per cell |
| 2026-12-14 | laptop run 1 | **What:** Step 7 judge check: `judge_check.csv` (20 rows) agreement 12/20, en 9/10, gu 3/10. Because of that, all 160 answerable answers graded separately from the judge (`en_human_grades.csv`, `gu_human_grades.csv`) and all 40 unanswerable refusals (`unanswerable_human_check.csv`). Summary → `answer_summary_human.csv`, `answer_by_type_human.csv`, chart `answer_quality.png`. **Why:** the qwen2.5:3b judge says 'yes' to almost any Gujarati answer (53 of 77 'yes' were wrong), so its Gujarati scores are not usable. | Agreement on answerable: en 62/80, gu 17/80. Unanswerable: no rule 'yes' was a 'no' in that check |
| 2026-12-14 | laptop run 1 | **What:** checked 'unanswerable' answers against the chunks (q042 18–50 is joining age, q045 ₹5,000 is over two instalments, q046 toolkit amount not given). **Why:** to make sure wrong answers are model errors, not test-set errors. | grep on `chunks.parquet`; test set unchanged |

**Results note (14 Dec, from `results/answer_summary_human.csv`):** separately graded answer score R1 en 0.68, R1 gu 0.30, R4 en 0.66, R4 gu 0.21 (judge said 0.77/0.79/0.80/0.78). Retrieval is not the problem: 48 of 55 wrong Gujarati answers had the gold chunk retrieved. Gujarati failures: rambling/garbled text, numbers from other schemes, 3 answers in Hindi script, 3 in English. Citations: only 14/200 answers cite a chunk (all English). Unanswerable: correct refusals 5/10 (R1 en), 4/10 (R1 gu), 4/10 (R4 en), 1/10 (R4 gu); the exact-word NOT_FOUND rule missed 7 real refusals.

## Not yet tested with real components
bge-m3, bge-reranker, Ollama models, real government documents, Colab notebook. Record the
first real run here (date, versions, what broke, fix).

### Real-run notes
**2026-12-10, laptop (Windows 11, Python 3.12 venv, i7-13620H, 15.7 GB RAM, no NVIDIA GPU)**
- Installed: sentence-transformers 6.3.0, torch 2.15.0 (CPU), transformers 5.27.0, numpy 2.5.5,
  **pandas 3.1.2** (not pinned; tested with 2.3.3), pyarrow 26.0.1, pymupdf 2.2, beautifulsoup4 4.15.0,
  rank-bm25 0.2.2, ollama 0.6.5. Install took ~10 min (torch is large).
- Step 1 passed in 18 s.
- `BAAI/bge-m3` is already in the Hugging Face cache on this laptop (`~/.cache/huggingface/hub`, 6.5 GB),
  so Step 4 won't need to download it again. The reranker is not cached yet.
- Steps 2–4 done on 2026-12-10 (see change history). Ingest already strips the PIB site menu (chunks start
  at the release title, end at the Release ID); only 2 of 258 chunks repeat across docs.
- **No clean English/Gujarati pair was found for any Gujarat-state scheme.** WCD Gujarat switches language
  with JavaScript (no URL of its own); myScheme / iKhedut / Vikaspedia are JS-only; Mari Yojana has no stable
  URLs; several PDFs are legacy-font, garbled or scanned; the MA/PMJAY-MA page is outdated with no Gujarati
  version. Central schemes have official parallel Gujarati text on PIB. This is a finding worth reporting.
- Caveats: PMUY facts are for FY 2025-26 only (date-sensitive); the PMFBY Gujarati page is longer than the
  English one; `manav_kalyan_en` covers only the training add-on (weak pair); `kunvarbai_mameru_en` has no
  Gujarati pair.
- Ollama 0.40.21 + `qwen2.5:3b` now installed. `config.yaml` still names `qwen2.5:7b` (not pulled).
- **Stopped at Step 5:** `eval/testset.csv` (questions + gold answers) still to be written from these documents.
- **Test set (10 Dec):**
  It is written from the reading-pack text only, checked by `eval/check_testset.py` and spot checks.
- Test set review notes: q015 (Sukanya 8.2%) is date-sensitive (Jan 2026 release); q036 doc also has older PMUY
  figures (12 refills) a model could mix up; q037 combines the central ₹1.50 lakh + state minimum ₹1.00 lakh;
  q042/q045 are deliberately tricky unanswerables (the docs give nearby facts but not the answer).
- Before Step 6 (after the MCP overnight run, to keep laptop load low): `python -m src.ingest` → `python -m src.index`
  (NFKC), refresh `eval/reading_pack`, re-run the checker, then `python -m eval.run_eval`.
- Retrieval result (40 answerable questions per cell): snippet hit R1 0.900/0.900 (en/gu), R2 0.925/0.825,
  R3 0.925/0.825, R4 0.950/0.925. Reranking (R4) is best in both languages. Hybrid (R2) and translate (R3) HURT
  Gujarati (0.825 vs 0.900). Likely reason: BM25 matches whole words, and Gujarati glues suffixes onto words
  (યોજનામાં = "in the scheme"), so keyword matches fail. Only 6 question/language pairs differ between R1 and R2, so
  differences of 1–3 questions are not significant at n=40.
