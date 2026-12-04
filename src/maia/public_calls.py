"""Timed public earnings-call text when no configured transcript API returns a result."""

import re
from datetime import timedelta, timezone

import httpx

from .attribution import financial_topics
from .commentary import Article, SEARCH_URL, _site_url
from .earnings import quarter_markers
from .models import Evidence


_CALL_REFERENCE = re.compile(r"\b(?:earnings call|conference call|CEO|CFO|chief (?:financial|executive) officer)\b", re.I)
_FORWARD_REMARK = re.compile(r"\b(?:expect\w*|guidance|guided|forecast\w*|project\w*|will|plan\w*|outlook)\b", re.I)
_CAUTIONARY = re.compile(r"(?:uncertaint\w* that could|actual results may differ|risks associated with|"
                         r"forward-looking statements are|risk factors include)", re.I)


def missing_call_observation(evidence, new_ids):
    """Locate a new, attributed forward claim without equivalent issuer context."""
    documented = set()
    for item in evidence:
        if item.kind not in {"filing", "transcript"}:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", item.text):
            if not _CAUTIONARY.search(sentence):
                for match in _FORWARD_REMARK.finditer(sentence):
                    documented.update(financial_topics(sentence[max(0, match.start() - 80):match.end() + 120]))
    recent = set(new_ids)
    attributed_urls = {item.url for item in evidence if item.kind == "news" and item.url
                       and _CALL_REFERENCE.search(f"{item.title} {item.text}")}
    for item in evidence:
        if item.id not in recent or item.kind != "news" or not _FORWARD_REMARK.search(item.text):
            continue
        if item.url not in attributed_urls and not _CALL_REFERENCE.search(f"{item.title} {item.text}"):
            continue
        missing = financial_topics(item.text) - documented
        if missing:
            return item, sorted(missing)
    return None


class TranscriptArticle(Article):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self._heading = None
        self._transcript = False

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        if tag in {"h2", "h3", "h4"}:
            self._heading = []

    def handle_data(self, data):
        super().handle_data(data)
        if self._heading is not None:
            self._heading.append(data)

    def handle_endtag(self, tag):
        if tag in {"h2", "h3", "h4"} and self._heading is not None:
            heading = " ".join("".join(self._heading).casefold().split()).rstrip(":")
            self._heading = None
            if heading in {"prepared remarks", "full conference call transcript", "questions & answers"}:
                self._transcript = True
            elif any(term in heading for term in ("disclos", "stocks mentioned", "related articles", "call participants")):
                self._transcript = False
        if tag == "p" and self._transcript and self._paragraph:
            paragraph = " ".join("".join(self._paragraph).split())
            if paragraph:
                self.blocks.append(paragraph)
        super().handle_endtag(tag)


def fetch_public_call(client, search_key, case, period):
    """Discover one transcript and validate the issuer, period and publisher metadata."""
    after = (case.event_at.astimezone(timezone.utc) - timedelta(days=1)).date()
    before = (case.cutoff_at.astimezone(timezone.utc) + timedelta(days=2)).date()
    query = f"{case.ticker} {period} earnings call transcript after:{after} before:{before} site:fool.com"
    try:
        payload = client.post(SEARCH_URL, headers={"Authorization": f"Bearer {search_key}"},
                              json={"query": query, "count": 5}).raise_for_status().json()
    except (httpx.HTTPError, ValueError):
        return "public_transcript_search_failed"
    hits = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(hits, list):
        return "public_transcript_search_failed"
    for hit in hits[:5]:
        site = _site_url(hit.get("url"), ("fool.com",)) if isinstance(hit, dict) else None
        if site is None or "/earnings/call-transcripts/" not in site[0]:
            continue
        url, _ = site
        try:
            page = client.get(url, headers={"User-Agent": "MAIA/0.1 (academic research)"},
                              follow_redirects=False).raise_for_status()
        except httpx.HTTPError:
            continue
        article = TranscriptArticle()
        article.feed(page.text[:2_000_000])
        title = article.title or ""
        if (not re.search(rf"\({re.escape(case.ticker)}\)", title, re.I)
                or period not in {marker.upper() for marker in quarter_markers(title)}
                or "call transcript" not in title.casefold() or len(article.blocks) < 3):
            continue
        valid_dates = {value for value in article.published if value is not None}
        if len(valid_dates) != 1:
            continue
        published = valid_dates.pop()
        updated = max((value for value in article.modified if value is not None and value > published), default=None)
        if not case.event_at <= published <= case.cutoff_at or updated and updated > case.cutoff_at:
            continue
        return Evidence(id=f"PUBLIC-{case.ticker}-{period.replace(' ', '-')}", title=title[:300],
                        text="\n".join(article.blocks), kind="transcript", source="The Motley Fool transcript",
                        url=url, published_at=published, updated_at=updated, period_context=[period])
    return "no_verified_public_transcript"
