"""Historical market commentary search with publisher-side time checks."""

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from urllib.parse import urlsplit

import httpx

from .attribution import explicitly_other_ticker, financial_topics, has_reaction_language
from .earnings import fiscal_markers
from .models import Case, Evidence, SearchRequest


CHANNELS = {
    "wire_services": ("reuters.com", "apnews.com"),
    "financial_media": ("cnbc.com", "investopedia.com"),
    "market_news_portals": ("investing.com", "finance.yahoo.com"),
    "business_press": ("fortune.com", "marketwatch.com"),
}
SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
SEARCH_RESULTS = 5
MAX_ARTICLES_PER_CHANNEL = 2
HISTORICAL_EXPECTATIONS_DAYS = 7
EARNINGS_PREVIEW_CHANNELS = {
    "consensus_research": ("spglobal.com", "zacks.com"),
    "financial_media": CHANNELS["financial_media"],
    "market_news_portals": CHANNELS["market_news_portals"],
    "industry_media": ("electrek.co",),
}


def _timestamp(value):
    if not isinstance(value, str) or "T" not in value:
        return None
    try:
        iso = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", value.replace("Z", "+00:00"))
        time = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return time if time.utcoffset() is not None else None


def _words(value):
    return re.findall(r"[^\W_]+", value.casefold())


_GENERAL_NEWS_TERMS = {"analyst", "commentary", "earnings", "reaction", "report", "result", "stock", "share"}
_REACTION_COMPARATOR = re.compile(r"\b(?:consensus|analysts?'? (?:estimate\w*|expectation\w*)|"
                                  r"below|above|compared|versus)\b", re.I)


def _reaction_excerpt(paragraphs, terms, ticker=None):
    def tokens(words):
        return {word.removesuffix("s") for word in words}

    wanted = tokens(word for word in terms if len(word) >= 3 and not word.isdecimal())
    specific = wanted - _GENERAL_NEWS_TERMS
    requested_topics = financial_topics(" ".join(terms))
    best, best_score = "", None
    for paragraph in paragraphs:
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            if (ticker and explicitly_other_ticker(sentence, ticker)) or " originally appeared on " in sentence.lower():
                continue
            words = sentence.split()
            for start in range(max(1, len(words) - 24)):
                excerpt = " ".join(words[start:start + 25])
                matched = wanted & tokens(_words(excerpt))
                if not matched:
                    continue
                has_cue = has_reaction_language(excerpt)
                has_quantity = bool(re.search(r"\$\s*\d|\d\s*%|\d\s+basis points", excerpt, re.I))
                topics = financial_topics(excerpt)
                score = (bool(topics) and has_cue, bool(topics & requested_topics), has_cue,
                         has_quantity and bool(_REACTION_COMPARATOR.search(excerpt)),
                         len(matched & specific), len(matched), start == 0)
                if best_score is None or score > best_score:
                    best, best_score = excerpt, score
    return best


def _site_url(url, domains):
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.scheme != "https" or parts.username or parts.password or parts.port not in (None, 443):
            return None
    except ValueError:
        return None
    domain = next((d for d in domains if host in {d, f"www.{d}"}), None)
    if not domain or not parts.path or parts.path == "/":
        return None
    return f"https://{host}{parts.path}", domain


class Article(HTMLParser):
    def __init__(self):
        super().__init__()
        self.published = []
        self.modified = []
        self.author = None
        self.title = None
        self.description = None
        self.paragraphs = []
        self._paragraph = None
        self._structured = None
        self._excluded = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"nav", "aside", "footer"}:
            self._excluded += 1
        if tag == "meta":
            name = (attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or "").lower()
            value = attrs.get("content")
            if name in {"article:published_time", "datepublished"}:
                self.published.append(_timestamp(value))
            elif name in {"article:modified_time", "datemodified"}:
                self.modified.append(_timestamp(value))
            elif name == "author" and value:
                self.author = value
            elif name == "og:title" and value:
                self.title = value
            elif name == "og:description" and value:
                self.description = value
        elif tag == "p" and not self._excluded:
            self._paragraph = []
        elif tag == "script" and attrs.get("type") == "application/ld+json":
            self._structured = []

    def handle_data(self, data):
        if self._structured is not None:
            self._structured.append(data)
        elif self._paragraph is not None:
            self._paragraph.append(data)

    def handle_endtag(self, tag):
        if tag in {"nav", "aside", "footer"} and self._excluded:
            self._excluded -= 1
        if tag == "p" and self._paragraph is not None:
            paragraph = " ".join("".join(self._paragraph).split())
            if len(paragraph.split()) >= 12:
                self.paragraphs.append(paragraph)
            self._paragraph = None
        elif tag == "script" and self._structured is not None:
            try:
                self._read_metadata(json.loads("".join(self._structured)))
            except ValueError:
                pass
            self._structured = None

    def _read_metadata(self, value):
        if isinstance(value, list):
            for item in value:
                self._read_metadata(item)
        if isinstance(value, dict):
            self._read_metadata(value.get("@graph"))
            types = value.get("@type", [])
            if isinstance(types, str):
                types = [types]
            if not isinstance(types, list) or not any(
                isinstance(t, str) and (t.endswith("Article") or t == "BlogPosting") for t in types
            ):
                return
            self.published.append(_timestamp(value.get("datePublished")))
            self.modified.append(_timestamp(value.get("dateModified")))
            author = value.get("author")
            authors = author if isinstance(author, list) else [author]
            names = [a["name"] for a in authors if isinstance(a, dict) and isinstance(a.get("name"), str)]
            if names:
                self.author = ", ".join(names)
            elif isinstance(author, str):
                self.author = author


class MarketCommentarySearch:
    def __init__(self, client: httpx.Client, api_key: str):
        self.client = client
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self._seen = {}
        self._articles = {}
        self._stories = []

    def search(self, case: Case, request: SearchRequest):
        return self._search(case, request, CHANNELS, HISTORICAL_EXPECTATIONS_DAYS)

    def earnings_previews(self, case: Case, query: str):
        request = SearchRequest(query=query, reason="Find pre-release earnings estimates",
                                time_window="pre_event_expectations")
        return self._search(case, request, EARNINGS_PREVIEW_CHANNELS, 14, earnings=True)

    def _search(self, case, request, channels, lookback_days, *, earnings=False):
        before_event = request.time_window == "pre_event_expectations"
        start = case.event_at - timedelta(days=lookback_days) if before_event else case.event_at
        end = case.event_at if before_event else case.cutoff_at
        # Search-index dates can be rounded. Widen discovery and enforce exact publisher times below.
        after = (start.astimezone(timezone.utc) - timedelta(days=1)).date()
        before = (end.astimezone(timezone.utc) + timedelta(days=2)).date()
        query_words = _words(request.query)
        evidence = []
        audit = []
        for channel, domains in channels.items():
            sites = " OR ".join(f"site:{host}" for host in domains)
            bounds = f"after:{after} before:{before} {sites}"
            terms = f"{case.ticker} {' '.join(query_words)}"[:127 - len(bounds)].strip()
            counts = Counter()
            error = None
            try:
                response = self.client.post(
                    SEARCH_URL, headers=self.headers,
                    json={"query": f"{terms} {bounds}", "count": SEARCH_RESULTS},
                ).raise_for_status().json()
                hits = response["results"]
                if not isinstance(hits, list):
                    raise ValueError("Invalid results")
            except httpx.HTTPStatusError as exc:
                error = f"HTTP {exc.response.status_code}"
            except (httpx.RequestError, ValueError, TypeError, KeyError):
                error = "Network error or invalid search response"
            ids = []
            if error is None:
                for hit in hits[:SEARCH_RESULTS]:
                    item, status = self._article(hit, domains, channel, query_words, start, end,
                                                 before_event, ticker=case.ticker, earnings=earnings)
                    counts[status] += 1
                    if item:
                        evidence.append(item)
                        ids.append(item.id)
                        if len(ids) == MAX_ARTICLES_PER_CHANNEL:
                            break
            audit.append({"channel": channel, "time_window": request.time_window,
                          "status": "error" if error else "accepted" if ids else "no_eligible_results",
                          "evidence_ids": ids, "counts": dict(counts), "error": error})
        return evidence, audit

    def _article(self, hit, domains, channel, query_words, start, end, before_event, *, ticker=None, earnings=False):
        site = _site_url(hit.get("url"), domains) if isinstance(hit, dict) else None
        if site is None:
            return None, "unlisted_source"
        url, domain = site
        seen = self._seen.get(url, [])
        if seen and (before_event or earnings or len(seen) >= 2):
            return None, "duplicate"
        article = self._articles.get(url)
        if article is None:
            try:
                page = self.client.get(url, headers={"User-Agent": "MAIA/0.1 (academic research)"},
                                       follow_redirects=False).raise_for_status()
            except httpx.HTTPError:
                return None, "publisher_unavailable"
            article = Article()
            article.feed(page.text[:2_000_000])
            self._articles[url] = article
        times = {ts for ts in article.published if ts is not None}
        if len(times) != 1:
            return None, "unverified_publication"
        published = times.pop()
        if not start <= published <= end or (before_event and published == end):
            return None, "outside_window"
        updated = max((ts for ts in article.modified if ts is not None and ts > published), default=None)
        if updated and (updated > end or (before_event and updated == end)):
            return None, "updated_after_window"
        paragraphs = article.paragraphs
        if article.description:
            paragraphs = [article.description, *paragraphs]
        if not paragraphs and (earnings or before_event or not article.title):
            return None, "no_publisher_excerpt"
        title = str(article.title or hit.get("title") or domain).strip()[:300]
        title_key = " ".join(_words(title))
        body = _words(" ".join(paragraphs))[:400]
        shingles = set(zip(body, body[1:], body[2:], body[3:], body[4:]))
        if not seen and any((title_key and title_key == previous_title) or (shingles and shingles == previous) or
               len(shingles & previous) >= max(12, 0.75 * min(len(shingles), len(previous)))
               for previous_title, previous in self._stories):
            return None, "duplicate"
        terms = {w for w in query_words if len(w) >= 3 and not w.isdecimal()}
        # Keep the exact excerpt short. Its source remains available for context and attribution.
        if earnings:
            excerpts = (" ".join(words[i:i + 25]) for p in paragraphs for words in [p.split()]
                        for i in range(0, max(1, len(words) - 24)))

            def score(p):
                has_money = bool(re.search(r"\$\s*\d|\d+(?:\.\d+)?(?:%|\s+cents\b)", p, re.I))
                has_metric = bool(re.search(
                    r"\b(?:revenue\w*|eps|earnings per (?:\w+ )?share|capex|capital spending"
                    r"|capital expenditure\w*|gross margin\w*|expenses)\b", p, re.I))
                has_estimate = bool(re.search(r"\b(?:consensus|expect\w*|estimat\w*|forecast\w*|project\w*)\b", p, re.I))
                past_result = bool(re.search(r"\b(?:reported|posted|came in|beat|exceeded|missed)\b", p, re.I))
                non_quarterly = not {"capex", "margin", "expenses"} & set(query_words) and bool(
                    re.search(r"\b(?:full[- ](?:fiscal )?year|annual|twelve months)\b", p, re.I))
                return (
                    has_money and has_estimate and has_metric and not (past_result or non_quarterly),
                    has_money and has_estimate and has_metric,
                    has_money and has_estimate,
                    len(terms.intersection(_words(p))),
                )

            excerpt = max(excerpts, key=score)
        elif not before_event:
            excerpt = _reaction_excerpt([article.title, *paragraphs] if article.title else paragraphs,
                                        query_words, ticker)
        else:
            excerpt = max((" ".join(p.split()[:25]) for p in paragraphs),
                          key=lambda p: len(terms.intersection(_words(p))))
        if not excerpt or (earnings or before_event) and not terms.intersection(_words(excerpt)):
            return None, "no_relevant_excerpt"
        new_topics = financial_topics(excerpt)
        if seen and (excerpt in seen or not new_topics - set().union(*(financial_topics(text) for text in seen))):
            return None, "duplicate"
        self._seen.setdefault(url, []).append(excerpt)
        if not seen:
            self._stories.append((title_key, shingles))
        source = domain
        credit = (article.author or "") + " " + " ".join(article.paragraphs[:2])
        if domain == "reuters.com" or "reuters" in (article.author or "").casefold() or "(reuters)" in credit.casefold()[:200]:
            source = "Reuters"
        elif domain == "apnews.com" or "associated press" in (article.author or "").casefold() or "(ap)" in credit.casefold()[:200]:
            source = "Associated Press"
        identity = f"{url}\n{excerpt}" if earnings or seen else url
        id_ = ("PREVIEW-" if earnings else "NEWS-") + hashlib.sha256(identity.encode()).hexdigest()[:12]
        period_context = list(dict.fromkeys(
            marker for text in [title, *paragraphs, urlsplit(url).path] for marker in fiscal_markers(text)
        ))[:8] if earnings else []
        return Evidence(id=id_, title=title, text=excerpt, source=source, url=url,
                        published_at=published, kind="news", channel=channel,
                        author=article.author, period_context=period_context, updated_at=updated), "accepted"
