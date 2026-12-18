"""Download every document listed in sources.csv into data/raw/.

    python -m src.download

Each row of sources.csv becomes data/raw/<doc_id>.<ext>, e.g. data/raw/pmjay_en.pdf.
- The extension comes from the URL (.pdf, .html, ...) or, if the URL has none,
  from the server's Content-Type header.
- Files that already exist are skipped, so you can re-run it after fixing a URL.
- Rows whose doc_id starts with "example_" are the template rows and are skipped.
- Uses only the Python standard library (urllib), no extra packages.

After downloading, run `python -m src.check_extraction` and write today's date in
the accessed_date column of sources.csv.
"""
import csv
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import yaml

TIMEOUT_SECONDS = 60
# A generic browser-like name. Some government sites reject Python's default one.
USER_AGENT = "Mozilla/5.0 (compatible; research-document-downloader/1.0)"

KNOWN_EXTENSIONS = {".pdf", ".html", ".htm", ".txt"}
CONTENT_TYPE_TO_EXT = {"application/pdf": ".pdf", "text/html": ".html",
                       "application/xhtml+xml": ".html", "text/plain": ".txt"}
SAFE_DOC_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


def extension_from_url(url: str) -> str | None:
    """'https://site.gov.in/docs/Guide.PDF?v=2' -> '.pdf'. None if the URL has no known extension."""
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix in KNOWN_EXTENSIONS else None


def extension_from_content_type(content_type: str | None) -> str | None:
    """'text/html; charset=utf-8' -> '.html'. None if unknown."""
    if not content_type:
        return None
    return CONTENT_TYPE_TO_EXT.get(content_type.split(";")[0].strip().lower())


def choose_extension(url: str, content_type: str | None) -> str:
    """URL extension first, then Content-Type, else '.bin' (you must rename it by hand)."""
    return extension_from_url(url) or extension_from_content_type(content_type) or ".bin"


def is_valid_doc_id(doc_id: str) -> bool:
    """doc_id is used as a file name, so only letters, digits, _ and - are allowed."""
    return bool(SAFE_DOC_ID.match(doc_id or ""))


def existing_file(raw_dir: Path, doc_id: str) -> Path | None:
    """Return data/raw/<doc_id>.<any ext> if it was already downloaded."""
    matches = sorted(p for p in raw_dir.glob(f"{doc_id}.*") if p.suffix != ".part")
    return matches[0] if matches else None


def read_sources(path: Path) -> list[dict]:
    """Rows of sources.csv, without the example template rows and empty lines."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows
            if (r.get("doc_id") or "").strip() and (r.get("url") or "").strip()
            and not r["doc_id"].strip().lower().startswith("example_")]


def download_one(url: str, raw_dir: Path, doc_id: str) -> Path:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        data = response.read()
        ext = choose_extension(url, response.headers.get("Content-Type"))
    if not data:
        raise ValueError("empty response")
    out = raw_dir / f"{doc_id}{ext}"
    tmp = out.with_suffix(out.suffix + ".part")  # write to a temp file first, so a
    tmp.write_bytes(data)                          # failed download never looks complete
    tmp.rename(out)
    return out


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    raw_dir = Path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources = read_sources(Path("sources.csv"))
    if not sources:
        print("No rows to download. Add your documents to sources.csv (example_ rows are skipped).")
    ok = failed = 0
    for row in sources:
        doc_id, url = row["doc_id"].strip(), row["url"].strip()
        if not is_valid_doc_id(doc_id):
            print(f"FAILED  {doc_id!r}: doc_id may only contain letters, digits, _ and -")
            failed += 1
            continue
        already = existing_file(raw_dir, doc_id)
        if already:
            print(f"SKIP    {doc_id}: already have {already}")
            continue
        try:
            out = download_one(url, raw_dir, doc_id)
            note = "  (unknown type: rename to .pdf/.html by hand)" if out.suffix == ".bin" else ""
            print(f"OK      {doc_id} -> {out} ({out.stat().st_size // 1024} KB){note}")
            ok += 1
        except Exception as e:  # network error, 404, timeout, ...
            print(f"FAILED  {doc_id} <- {url}\n        {type(e).__name__}: {e}")
            failed += 1
    print(f"\nDone: {ok} downloaded, {failed} failed. "
          "If a site blocks the script, save the file from your browser as data/raw/<doc_id>.<ext>.")


if __name__ == "__main__":
    main()
