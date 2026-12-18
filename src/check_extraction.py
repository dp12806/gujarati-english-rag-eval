"""RUN THIS FIRST on your Gujarati PDFs.

Many older Gujarati government PDFs use legacy (non-Unicode) fonts. Their text
extracts as garbage Latin characters instead of Gujarati script. This script measures
how much real Gujarati Unicode (U+0A80-U+0AFF) each file contains.

    python -m src.check_extraction

If a Gujarati-language file shows < 30% Gujarati characters, don't use it:
pick another document, or use the HTML version of the page.
"""
from pathlib import Path

import yaml

from src.ingest import extract_text, gujarati_ratio


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    files = sorted(p for p in Path(cfg["data"]["raw_dir"]).glob("*") if p.suffix.lower() in
                   {".pdf", ".html", ".htm", ".txt"})
    if not files:
        print("No files in data/raw/. Add some PDFs/HTML first.")
    for p in files:
        text = extract_text(p)
        ratio = gujarati_ratio(text)
        letters = sum(c.isalpha() for c in text)
        flag = "OK (Gujarati)" if ratio > 0.3 else ("OK (English)" if ratio < 0.02 else "CHECK: mixed")
        if letters < 200:
            flag = "PROBLEM: almost no text (scanned image?)"
        print(f"{p.name:45} chars={len(text):7}  gujarati={ratio:5.0%}  {flag}")
        print("    sample:", text[:120].replace("\n", " "))


if __name__ == "__main__":
    main()
