"""LLM calls (free, local via Ollama): answer, translate, judge."""
import json

ANSWER_PROMPT = """Answer the question using ONLY the context below.
- Answer in the same language as the question.
- Cite the chunk ids you used in square brackets, e.g. [doc::003].
- If the answer is not in the context, reply exactly: NOT_FOUND

Context:
{context}

Question: {question}
Answer:"""

TRANSLATE_PROMPT = ("Translate this question to English. Reply with only the translation, "
                    "nothing else.\n\n{q}")

JUDGE_PROMPT = """You are grading an answer to a question about government schemes.
Question: {question}
Gold answer: {gold}
Model answer: {answer}
Retrieved context: {context}

Reply with ONLY JSON:
{{"correct": "yes" | "partial" | "no",
  "faithful": "yes" | "no"   // is every claim in the model answer supported by the context?
}}"""


def llm_fn(model: str, temperature: float = 0.0, num_threads: int | None = None):
    import ollama
    # num_predict caps the reply length (a looping small model would never stop);
    # num_thread caps CPU use so the laptop stays cool (None = Ollama decides).
    options = {"temperature": temperature, "num_predict": 512}
    if num_threads:
        options["num_thread"] = num_threads

    def call(prompt: str) -> str:
        r = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}],
                        options=options)
        return r["message"]["content"].strip()
    return call


def format_context(hits) -> str:
    return "\n\n".join(f"[{r.chunk_id}] {r.text}" for r in hits.itertuples())


def answer(question: str, hits, llm) -> str:
    return llm(ANSWER_PROMPT.format(context=format_context(hits), question=question))


def make_translator(llm):
    return lambda q: llm(TRANSLATE_PROMPT.format(q=q))


def judge(question: str, gold: str, model_answer: str, hits, llm) -> dict:
    raw = llm(JUDGE_PROMPT.format(question=question, gold=gold, answer=model_answer,
                                  context=format_context(hits)[:4000]))
    try:
        return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except Exception:
        return {"correct": "unparsed", "faithful": "unparsed", "raw": raw[:200]}
