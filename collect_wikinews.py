"""Collect published French Wikinews articles through the MediaWiki API."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

import mwparserfromhell


API_URL = "https://fr.wikinews.org/w/api.php"
DEFAULT_OUTPUT = Path(__file__).parent / "data" / "corpus_articles.csv"
USER_AGENT = "Sujet4StudentResearch/1.0 (French Wikinews topic analysis)"
MONTHS = {
    "janvier": 1,
    "fevrier": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "aout": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12,
}
ARTICLE_CATEGORY = "catégorie:article publié"


def _fold(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def publication_date(wikitext: str, categories: list[str]) -> date | None:
    """Find a Wikinews publication date in its date template or date category."""
    date_patterns = (
        r"\{\{\s*date\s*\|\s*(\d{1,2})(?:er)?\s+([^\W\d_]+)\s+(\d{4})",
        r"\|\s*jour\s*=\s*(\d{1,2})\s*\|\s*mois\s*=\s*([^\W\d_]+)\s*\|\s*année\s*=\s*(\d{4})",
        r"\|\s*jour\s*=\s*(\d{1,2})\s*\|\s*mois\s*=\s*([^\W\d_]+)\s*\|\s*annee\s*=\s*(\d{4})",
        r"(?<!\d)(\d{1,2})(?:er)?\s+([^\W\d_]+)\s+(\d{4})",
    )
    candidates = [wikitext]
    candidates.extend(category.partition(":")[2] for category in categories)

    for candidate in candidates:
        for pattern in date_patterns:
            match = re.search(pattern, candidate, flags=re.IGNORECASE)
            if not match:
                continue
            day, month_name, year = match.groups()
            month = MONTHS.get(_fold(month_name))
            if month is None:
                continue
            try:
                return date(int(year), month, int(day))
            except ValueError:
                continue
    return None


# A table starts with "{|" or with a header template such as
# {{Entête tableau charte alignement style|...}}, and ends with "|}" or
# {{Fin de tableau}}. Both must stand at the start of a line.
_TABLE_START = r"^[ \t]*(?:\{\||\{\{\s*(?:Ent[êe]te|D[ée]but)(?: de)? tableau[^{}]*\}\})"
_TABLE_END = r"^[ \t]*(?:\|\}|\{\{\s*Fin(?: de)? tableau\s*\}\})"
TABLE_PATTERN = re.compile(
    _TABLE_START + r"(?:(?!" + _TABLE_START + r").)*?" + _TABLE_END,
    flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
)
HTML_TABLE_PATTERN = re.compile(r"<table\b.*?</table\s*>", flags=re.IGNORECASE | re.DOTALL)
FORMATTING_TAG_PATTERN = re.compile(
    r"</?(?:div|span|center|font|small|big|p|br|u|s|blockquote)\b[^>]*>",
    flags=re.IGNORECASE,
)


def remove_tables(wikitext: str) -> str:
    """Remove wiki tables, innermost first to handle nested tables.

    Tables hold scores, rankings and statistics rather than prose; their cell
    attributes (style, colspan...) would otherwise leak into the text.
    """
    previous = None
    while previous != wikitext:
        previous = wikitext
        wikitext = TABLE_PATTERN.sub(" ", wikitext)
    return wikitext


def clean_wikitext(wikitext: str) -> str:
    """Convert article wikitext into readable prose and omit reference sections."""
    wikitext = HTML_TABLE_PATTERN.sub(" ", wikitext)
    wikitext = FORMATTING_TAG_PATTERN.sub(" ", wikitext)
    wikitext = remove_tables(wikitext)
    wikitext = re.sub(
        r"\{\{\s*[Cc]itation\s*\|([^{}|]+)(?:\|[^{}]*)?\}\}",
        r"« \1 »",
        wikitext,
    )
    wikitext = re.sub(
        r"\{\{\s*[Ww]\s*\|[^|{}]+\|([^{}]+?)\s*\}\}",
        r"\1",
        wikitext,
    )
    wikitext = re.sub(
        r"\{\{\s*[Ww]\s*\|([^{}]+?)\s*\}\}",
        r"\1",
        wikitext,
    )
    wikitext = re.sub(
        r"\[\[(?:File|Image|Fichier|Catégorie|Category):[^\]]*\]\]",
        " ",
        wikitext,
        flags=re.IGNORECASE,
    )
    code = mwparserfromhell.parse(wikitext)
    sections = code.get_sections(
        include_lead=True,
        include_headings=True,
        flat=True,
    )
    excluded_headings = {
        "notes et références",
        "notes et references",
        "references",
        "références",
        "sources",
        "voir aussi",
        "liens externes",
    }
    prose: list[str] = []
    for section in sections:
        headings = section.filter_headings()
        excluded = {_fold(heading) for heading in excluded_headings}
        if headings and _fold(str(headings[0].title).strip()) in excluded:
            continue
        for heading in headings:
            section.remove(heading)

        for tag in list(section.filter_tags()):
            if str(tag.tag).strip().casefold() in {"ref", "gallery", "math", "timeline"}:
                section.remove(tag)
        prose.append(section.strip_code(normalize=True, collapse=True))
    return re.sub(r"\s+", " ", " ".join(prose)).strip()


def _api_get(params: dict[str, Any], retries: int = 4) -> dict[str, Any]:
    request_params = {
        **params,
        "format": "json",
        "formatversion": 2,
        "maxlag": 5,
    }
    url = API_URL + "?" + urllib.parse.urlencode(request_params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.load(response)
            if "error" in payload:
                error = payload["error"]
                if error.get("code") == "maxlag" and attempt < retries - 1:
                    time.sleep(max(30, 30 * (attempt + 1)))
                    continue
                raise RuntimeError(f"MediaWiki API error: {error.get('info', error)}")
            return payload
        except urllib.error.HTTPError as error:
            if error.code not in {429, 503} or attempt == retries - 1:
                raise RuntimeError(
                    f"MediaWiki API HTTP error {error.code}: {error.reason}"
                ) from error
            retry_after = error.headers.get("Retry-After")
            try:
                wait_seconds = int(retry_after) if retry_after else 60 * (attempt + 1)
            except ValueError:
                wait_seconds = 60 * (attempt + 1)
            time.sleep(max(30, wait_seconds))
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries - 1:
                raise RuntimeError(f"MediaWiki API request failed: {error}") from error
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("MediaWiki API request exhausted its retries.")


def list_article_pages(max_pages: int | None, delay: float) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    continuation: dict[str, Any] = {}

    while True:
        payload = _api_get(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": "Catégorie:Article publié",
                "cmnamespace": 0,
                "cmtype": "page",
                "cmlimit": "max",
                **continuation,
            }
        )
        current = payload.get("query", {}).get("categorymembers", [])
        pages.extend(current)
        if max_pages is not None and len(pages) >= max_pages:
            return pages[:max_pages]
        continuation = payload.get("continue", {})
        if not continuation:
            return pages
        time.sleep(delay)


def fetch_page_batch(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fetch content and categories for up to 50 pages.

    The category list is capped per request (500 categories for the whole
    batch), so the API may answer in several parts ("continue"). The parts are
    merged; otherwise a published article could lose its "Article publié"
    category and be dropped by mistake.
    """
    page_ids = "|".join(str(page["pageid"]) for page in pages)
    params = {
        "action": "query",
        "pageids": page_ids,
        "prop": "revisions|categories",
        "rvprop": "timestamp|content",
        "rvslots": "main",
        "cllimit": "max",
    }
    merged: dict[Any, dict[str, Any]] = {}
    continuation: dict[str, Any] = {}
    while True:
        payload = _api_get({**params, **continuation})
        for page in payload.get("query", {}).get("pages", []):
            key = page.get("pageid", page.get("title"))
            current = merged.get(key)
            if current is None:
                merged[key] = page
                continue
            current.setdefault("categories", []).extend(page.get("categories", []))
            if not current.get("revisions") and page.get("revisions"):
                current["revisions"] = page["revisions"]
        continuation = payload.get("continue", {})
        if not continuation:
            return list(merged.values())


def row_from_page(page: dict[str, Any]) -> dict[str, Any] | None:
    if page.get("missing") or page.get("invalid"):
        return None

    categories = [category["title"] for category in page.get("categories", [])]
    if _fold(ARTICLE_CATEGORY) not in {_fold(category) for category in categories}:
        return None

    revisions = page.get("revisions", [])
    if not revisions:
        return None
    revision = revisions[0]
    wikitext = revision.get("slots", {}).get("main", {}).get("content", "")
    if not wikitext:
        return None

    published = publication_date(wikitext, categories)
    if published is None:
        return None
    text = clean_wikitext(wikitext)
    if len(text) < 200:
        return None

    license_name = (
        "CC BY-SA 4.0"
        if published >= date(2025, 1, 2)
        else "CC BY 2.5"
    )
    return {
        "date": published.isoformat(),
        "title": page["title"],
        "text": text,
        "source": "Wikinews français",
        "url": "https://fr.wikinews.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_")),
        "license": license_name,
        "page_id": page["pageid"],
        "revision_timestamp": revision["timestamp"],
    }


FIELDNAMES = [
    "date",
    "title",
    "text",
    "source",
    "url",
    "license",
    "page_id",
    "revision_timestamp",
]


def collect(
    output: Path = DEFAULT_OUTPUT,
    max_pages: int | None = None,
    batch_size: int = 50,
    delay: float = 1.25,
    raw_output: Path | None = None,
) -> int:
    """Download published articles and write the cleaned corpus CSV.

    If ``raw_output`` is given, every page returned by the API is also saved
    as one JSON line so the corpus can be rebuilt offline (``rebuild_from_raw``).
    """
    if not 1 <= batch_size <= 50:
        raise ValueError("batch_size doit être compris entre 1 et 50.")
    if delay < 0:
        raise ValueError("delay ne peut pas être négatif.")

    output.parent.mkdir(parents=True, exist_ok=True)
    pages = list_article_pages(max_pages=max_pages, delay=delay)
    written = 0
    partial_output = output.with_suffix(output.suffix + ".partial")
    raw_file = None
    if raw_output is not None:
        raw_output.parent.mkdir(parents=True, exist_ok=True)
        raw_file = raw_output.open("w", encoding="utf-8")
    try:
        with partial_output.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            writer.writeheader()
            for offset in range(0, len(pages), batch_size):
                batch = pages[offset:offset + batch_size]
                for page in fetch_page_batch(batch):
                    if raw_file is not None:
                        raw_file.write(json.dumps(page, ensure_ascii=False) + "\n")
                    row = row_from_page(page)
                    if row is not None:
                        writer.writerow(row)
                        written += 1
                file.flush()
                if raw_file is not None:
                    raw_file.flush()
                print(
                    f"Pages traitées : {min(offset + batch_size, len(pages))}/{len(pages)}; "
                    f"articles publiés conservés : {written}",
                    file=sys.stderr,
                )
                time.sleep(delay)
    finally:
        if raw_file is not None:
            raw_file.close()
    partial_output.replace(output)
    return written


def rebuild_from_raw(raw_path: Path, output: Path = DEFAULT_OUTPUT) -> int:
    """Rebuild the corpus CSV from a raw JSONL cache, without any network access."""
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with raw_path.open(encoding="utf-8") as raw_file, output.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        for line in raw_file:
            if not line.strip():
                continue
            row = row_from_page(json.loads(line))
            if row is not None:
                writer.writerow(row)
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collecter les articles publiés de Wikinews français."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Limiter le nombre de pages à parcourir (utile pour un test).",
    )
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--delay", type=float, default=1.25)
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=None,
        help="Sauvegarder aussi les pages brutes (JSONL) pour reconstruire hors ligne.",
    )
    parser.add_argument(
        "--from-raw",
        type=Path,
        default=None,
        help="Reconstruire le CSV depuis un cache JSONL, sans télécharger.",
    )
    arguments = parser.parse_args()

    if arguments.from_raw is not None:
        count = rebuild_from_raw(arguments.from_raw, arguments.output)
        print(f"Corpus reconstruit dans {arguments.output} : {count} articles.")
        return
    if arguments.max_pages is not None and arguments.max_pages < 1:
        parser.error("--max-pages doit être supérieur à zéro.")
    count = collect(
        output=arguments.output,
        max_pages=arguments.max_pages,
        batch_size=arguments.batch_size,
        delay=arguments.delay,
        raw_output=arguments.raw_output,
    )
    print(f"Corpus écrit dans {arguments.output} : {count} articles.")


if __name__ == "__main__":
    main()
