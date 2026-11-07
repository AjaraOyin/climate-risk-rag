"""Download every PDF listed in sources.yaml into data/pdfs/.

    python -m ingest.download           # download whatever is missing
    python -m ingest.download --check   # only check that each url still serves a PDF

Files that are already on disk are skipped, so re-running is cheap.
"""

import sys
import time

import requests

from ingest.common import PDF_DIR, load_sources

# Say who I am. If a site still refuses a script (403 or a bot check), I
# respect that and pick another official host or another document instead.
HEADERS = {"User-Agent": "Mozilla/5.0 (climate-risk-rag research script)"}
TIMEOUT = 120  # seconds; some of these PDFs are 20+ MB on slow servers


def is_pdf(first_bytes: bytes) -> bool:
    """Every real PDF starts with "%PDF". HTML error pages and bot checks don't."""
    return first_bytes.startswith(b"%PDF")


def check(url: str) -> tuple[bool, str]:
    """Fetch only the first kilobyte and confirm it's a PDF."""
    try:
        r = requests.get(url, headers={**HEADERS, "Range": "bytes=0-1023"}, timeout=60, stream=True)
        head = next(r.iter_content(1024), b"")
        r.close()
    except requests.RequestException as err:
        return False, f"error: {err.__class__.__name__}"
    if r.status_code >= 400:
        return False, f"HTTP {r.status_code}"
    if not is_pdf(head):
        return False, f"not a PDF ({r.headers.get('content-type', '?')})"
    return True, "ok"


def download(url: str, dest) -> int:
    """Stream the file to disk and return its size in bytes.

    I write to a .part file first and only rename it when it's complete and
    really a PDF, so a dropped connection never leaves a broken file behind.
    """
    tmp = dest.with_suffix(".part")
    with requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk_size=1 << 16):
                f.write(block)

    with open(tmp, "rb") as f:
        if not is_pdf(f.read(5)):
            tmp.unlink()
            raise ValueError("downloaded file is not a PDF")
    tmp.replace(dest)
    return dest.stat().st_size


def main() -> None:
    sources = load_sources()
    only_check = "--check" in sys.argv
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    failed = []
    for s in sources:
        if only_check:
            ok, msg = check(s["url"])
            print(f"{'OK  ' if ok else 'FAIL'} {s['id']:40s} {msg}")
            if not ok:
                failed.append(s["id"])
            continue

        dest = PDF_DIR / f"{s['id']}.pdf"
        if dest.exists():
            print(f"skip {s['id']:40s} already downloaded")
            continue
        try:
            start = time.perf_counter()
            size = download(s["url"], dest)
            print(f"done {s['id']:40s} {size / 1e6:6.1f} MB in {time.perf_counter() - start:.0f}s")
        except Exception as err:  # keep going; one bad link shouldn't stop the rest
            print(f"FAIL {s['id']:40s} {err}")
            failed.append(s["id"])
        time.sleep(1)  # be polite to the servers

    print(f"\n{len(sources) - len(failed)}/{len(sources)} ok")
    if failed:
        print("Failed:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
