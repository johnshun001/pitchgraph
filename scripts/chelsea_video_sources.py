"""Build a Chelsea official video-source manifest.

The manifest intentionally stores official page URLs and metadata, not protected
stream downloads. Chelsea's current full-match pages commonly expose
`requiresLogin=true`; use those pages to sign in/download through allowed means,
then put the resulting videos in `data/chelsea/videos` for `video_batch.py`.

Run:
    python -m pitchgraph.scripts.chelsea_video_sources
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup


CHELSEA_BASE = "https://www.chelseafc.com"
SEARCH_API = f"{CHELSEA_BASE}/en/api/search"
OFFICIAL_WATCH_PAGE = f"{CHELSEA_BASE}/en/video/watch/highlights-and-full-matches"
DEFAULT_MATCHES_CSV = "data/chelsea/chelsea_2025_26_epl_matches.csv"
DEFAULT_OUT = "data/chelsea/video_sources"
TEAM_SLUGS = {
    "Aston Villa": ["aston-villa"],
    "Bournemouth": ["bournemouth"],
    "Brentford": ["brentford"],
    "Brighton": ["brighton"],
    "Burnley": ["burnley"],
    "Chelsea": ["chelsea"],
    "Crystal Palace": ["crystal-palace"],
    "Everton": ["everton"],
    "Fulham": ["fulham"],
    "Leeds": ["leeds", "leeds-united"],
    "Liverpool": ["liverpool"],
    "Man City": ["man-city", "manchester-city"],
    "Man United": ["man-united", "manchester-united"],
    "Newcastle": ["newcastle"],
    "Nott'm Forest": ["nottingham-forest", "nottm-forest"],
    "Sunderland": ["sunderland"],
    "Tottenham": ["tottenham", "spurs"],
    "West Ham": ["west-ham"],
    "Wolves": ["wolves"],
}


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
    })
    return s


def _search_videos(session: requests.Session, term: str) -> list[dict]:
    r = session.get(SEARCH_API, params={"searchTerm": term}, timeout=20)
    r.raise_for_status()
    data = r.json()
    return data.get("videos", {}).get("items", []) or []


def _parse_bool(text: str, key: str) -> bool | None:
    m = re.search(rf'"{re.escape(key)}"\s*:\s*(true|false)', text, re.I)
    if not m:
        return None
    return m.group(1).lower() == "true"


def _parse_str(text: str, key: str) -> str:
    m = re.search(rf'"{re.escape(key)}"\s*:\s*"([^"]*)"', text)
    if not m:
        return ""
    value = m.group(1)
    try:
        return json.loads(f'"{value}"')
    except json.JSONDecodeError:
        return value


def _parse_int(text: str, key: str) -> int | None:
    m = re.search(rf'"{re.escape(key)}"\s*:\s*(\d+)', text)
    return int(m.group(1)) if m else None


def _page_metadata_from_text(text: str) -> dict:
    decoded = html.unescape(text)
    soup = BeautifulSoup(text, "html.parser")

    def meta(name: str) -> str:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        return tag.get("content", "") if tag else ""

    signed = _parse_str(decoded, "signedUrl")
    requires_login = _parse_bool(decoded, "requiresLogin")
    login_wall_match = re.search(r'"loginWall"\s*:\s*\{[^{}]*"requiresLogin"\s*:\s*(true|false)', decoded, re.I)
    login_wall = None
    if login_wall_match:
        login_wall = login_wall_match.group(1).lower() == "true"
        requires_login = login_wall
    return {
        "page_title": soup.title.string.strip() if soup.title and soup.title.string else "",
        "og_title": meta("og:title"),
        "og_description": meta("og:description"),
        "thumbnail_url": meta("og:image"),
        "media_id": _parse_str(decoded, "mediaId"),
        "video_id_from_page": _parse_str(decoded, "videoId"),
        "duration_s_from_page": _parse_int(decoded, "duration"),
        "requires_login_from_page": requires_login,
        "login_wall_detected": bool(login_wall),
        "hls_manifest_present": bool(signed),
        "hls_manifest_saved": False,
    }


def _page_metadata(session: requests.Session, url: str) -> dict:
    r = session.get(url, timeout=20, headers={"Accept": "text/html"})
    r.raise_for_status()
    return _page_metadata_from_text(r.text)


def _team_slugs(name: str) -> list[str]:
    if name in TEAM_SLUGS:
        return TEAM_SLUGS[name]
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return [slug]


def _generated_urls(row: pd.Series) -> list[str]:
    date = pd.to_datetime(row["date"])
    long_date = date.strftime("%d-%m-%Y")
    short_date = date.strftime("%d-%m-%y")
    compact = date.strftime("%d%m%y")
    home_goals = int(row["gf"]) if row["venue"] == "H" else int(row["ga"])
    away_goals = int(row["ga"]) if row["venue"] == "H" else int(row["gf"])
    score = f"{home_goals}-{away_goals}"
    urls: list[str] = []
    for home_slug in _team_slugs(row["home_team"]):
        for away_slug in _team_slugs(row["away_team"]):
            for d in [long_date, short_date]:
                urls.extend([
                    f"/en/video/full-match-{home_slug}-{score}-{away_slug}-{d}",
                    f"/en/video/full-match-{home_slug}-vs-{away_slug}-{d}",
                    f"/en/video/pl-full-match-{home_slug}-vs-{away_slug}-{d}",
                    f"/en/video/{compact}_{home_slug.replace('-', '_')}_v_{away_slug.replace('-', '_')}_full-match.mp4-{short_date}",
                ])
            urls.extend([
                f"/en/video/full-match-{home_slug}-{score}-{away_slug}",
                f"/en/video/full-match-{home_slug}-vs-{away_slug}",
                f"/en/video/full-match-{home_slug}-{score}-{away_slug}-or-2025-26",
                f"/en/video/full-match-{home_slug}-vs-{away_slug}-or-2025-26",
                f"/en/video/pl-full-match-{home_slug}-{score}-{away_slug}-epl-2025-26",
                f"/en/video/pl-full-match-{home_slug}-vs-{away_slug}-epl-2025-26",
            ])
    return list(dict.fromkeys(urljoin(CHELSEA_BASE, u) for u in urls))


def _probe_generated_pages(session: requests.Session, row: pd.Series) -> list[dict]:
    found = []
    for url in _generated_urls(row):
        try:
            r = session.get(url, timeout=4, headers={"Accept": "text/html"})
        except requests.RequestException:
            continue
        if r.status_code != 200 or "Page Not Found | Official Site" in r.text:
            continue
        meta = _page_metadata_from_text(r.text)
        title = meta.get("og_title") or meta.get("page_title", "")
        item = {
            "id": meta.get("media_id", ""),
            "title": title,
            "url": url.replace(CHELSEA_BASE, ""),
            "page_url": url,
            "type": "Video",
            "duration": meta.get("duration_s_from_page"),
            "requiresLogin": meta.get("requires_login_from_page"),
            "videoId": meta.get("video_id_from_page"),
            "query_term": "generated official slug",
            "_page_meta": meta,
            "_generated": True,
        }
        item["candidate_score"] = _score_video(item, row) + 5
        found.append(item)
        if item["candidate_score"] >= 30:
            break
    return found


def _tokens(*parts: object) -> set[str]:
    text = " ".join(str(p) for p in parts).lower()
    text = text.replace("nott'm", "nottingham")
    return set(re.findall(r"[a-z0-9]+", text))


def _score_video(item: dict, row: pd.Series) -> int:
    title = item.get("title") or ""
    url = item.get("url") or ""
    text = f"{title} {url}".lower().replace("nott'm", "nottingham")
    hay = _tokens(title, url)
    home = _tokens(row["home_team"])
    away = _tokens(row["away_team"])
    opponent = _tokens(row["opponent"])
    date = pd.to_datetime(row["date"])
    date_patterns = {
        date.strftime("%d-%m-%Y").lower(),
        date.strftime("%d-%m-%y").lower(),
        date.strftime("%d-%m").lower(),
    }
    home_goals = int(row["gf"]) if row["venue"] == "H" else int(row["ga"])
    away_goals = int(row["ga"]) if row["venue"] == "H" else int(row["gf"])
    actual_score = f"{home_goals}-{away_goals}"
    score = 0
    if "full" in hay and "match" in hay:
        score += 5
    if "chelsea" in hay:
        score += 3
    if home & hay:
        score += 2
    if away & hay:
        score += 2
    if opponent & hay:
        score += 3
    if "2025" in hay or "26" in hay or "2026" in hay:
        score += 1
    if any(p in text for p in date_patterns):
        score += 9
    if actual_score in text:
        score += 6
    if any(marker in text for marker in [" epl", "epl-", "premier-league", "/pl-"]):
        score += 5
    if any(marker in text for marker in ["women", "wsl", "wfac", "wlc", "uwcl", "under-21", "under-19", "under-18"]):
        score -= 12
    if "fa-cup" in text or "fac" in hay or "carabao" in text:
        score -= 8
    if (item.get("duration") or 0) < 1800:
        score -= 8
    elif (item.get("duration") or 0) >= 5400:
        score += 2

    found_dates = re.findall(r"\d{2}-\d{2}-(?:\d{2}|\d{4})", text)
    if found_dates and not any(d in date_patterns for d in found_dates):
        score -= 10
    return score


def _query_terms(row: pd.Series) -> list[str]:
    date = str(row["date"])
    date_obj = pd.to_datetime(date)
    date_dash = date_obj.strftime("%d-%m-%Y")
    date_short = date_obj.strftime("%d-%m-%y")
    home = row["home_team"]
    away = row["away_team"]
    opponent = row["opponent"]
    home_goals = int(row["gf"]) if row["venue"] == "H" else int(row["ga"])
    away_goals = int(row["ga"]) if row["venue"] == "H" else int(row["gf"])
    score_a = f"{home} {home_goals}-{away_goals} {away}"
    score_b = f"{home} {away} {date}"
    return [
        f"Full Match {score_a} {date_dash}",
        f"Full Match {score_a} {date_short}",
        f"Full Match {home} {away} 2025 26",
        f"Full Match {opponent} Chelsea 2025 26",
        f"FULL {score_a} EPL 2025 26",
        f"Full Match {score_b}",
    ]


def build_manifest(matches_csv: Path, out_dir: Path, probe_generated: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    session = _session()
    matches = pd.read_csv(matches_csv)
    rows: list[dict] = []
    candidates: list[dict] = []

    for _, match in matches.iterrows():
        seen = {}
        if probe_generated:
            for item in _probe_generated_pages(session, match):
                key = item["page_url"].rstrip("/")
                seen[key] = item

        for term in _query_terms(match):
            for item in _search_videos(session, term):
                url = item.get("url") or ""
                if not url:
                    continue
                page_url = urljoin(CHELSEA_BASE, url)
                key = page_url.rstrip("/")
                item = dict(item)
                item["query_term"] = term
                item["page_url"] = page_url
                item["candidate_score"] = _score_video(item, match)
                if key not in seen or item["candidate_score"] > seen[key]["candidate_score"]:
                    seen[key] = item

        ranked = sorted(seen.values(), key=lambda x: x["candidate_score"], reverse=True)
        for cand in ranked[:5]:
            candidates.append({
                "date": match["date"],
                "venue": match["venue"],
                "opponent": match["opponent"],
                "home_team": match["home_team"],
                "away_team": match["away_team"],
                "match_result": f"{int(match['gf'])}-{int(match['ga'])}",
                "candidate_score": cand["candidate_score"],
                "candidate_title": cand.get("title", ""),
                "candidate_url": cand["page_url"],
                "candidate_requires_login": cand.get("requiresLogin"),
                "candidate_duration_s": cand.get("duration"),
                "candidate_video_id": cand.get("videoId", ""),
                "query_term": cand["query_term"],
                "generated": bool(cand.get("_generated")),
            })

        chosen = ranked[0] if ranked else {}
        page_url = chosen.get("page_url", "")
        page_meta = {}
        if page_url:
            try:
                page_meta = chosen.get("_page_meta") or _page_metadata(session, page_url)
            except Exception as exc:
                page_meta = {"page_error": str(exc)}

        requires_login = chosen.get("requiresLogin")
        if page_meta.get("requires_login_from_page") is not None:
            requires_login = page_meta.get("requires_login_from_page")

        rows.append({
            "season": match.get("season", "2025-26"),
            "competition": match.get("competition", "Premier League"),
            "date": match["date"],
            "venue": match["venue"],
            "opponent": match["opponent"],
            "home_team": match["home_team"],
            "away_team": match["away_team"],
            "chelsea_score": f"{int(match['gf'])}-{int(match['ga'])}",
            "result": match["result"],
            "official_source": "Chelsea FC",
            "source_page": OFFICIAL_WATCH_PAGE,
            "video_page_url": page_url,
            "video_title": chosen.get("title", page_meta.get("og_title", "")),
            "video_id": chosen.get("videoId", page_meta.get("video_id_from_page", "")),
            "media_id": page_meta.get("media_id", ""),
            "duration_s": chosen.get("duration", page_meta.get("duration_s_from_page")),
            "requires_login": requires_login,
            "hls_manifest_present": page_meta.get("hls_manifest_present", False),
            "hls_manifest_saved": page_meta.get("hls_manifest_saved", False),
            "thumbnail_url": page_meta.get("thumbnail_url", ""),
            "description": page_meta.get("og_description", ""),
            "candidate_score": chosen.get("candidate_score", 0),
            "status": "found_official_page" if page_url and chosen.get("candidate_score", 0) >= 20 else "needs_review",
        })

    manifest = pd.DataFrame(rows)
    candidate_df = pd.DataFrame(candidates)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_dir / "chelsea_2025_26_epl_video_sources.csv", index=False)
    candidate_df.to_csv(out_dir / "chelsea_2025_26_epl_video_candidates.csv", index=False)
    manifest.to_json(out_dir / "chelsea_2025_26_epl_video_sources.json", orient="records", indent=2)
    candidate_df.to_json(out_dir / "chelsea_2025_26_epl_video_candidates.json", orient="records", indent=2)
    return manifest, candidate_df


def write_readme(manifest: pd.DataFrame, out_dir: Path) -> None:
    found = int((manifest["status"] == "found_official_page").sum())
    login = int(manifest["requires_login"].fillna(False).sum())
    body = f"""# Chelsea 2025-26 EPL Video Sources

Source: Chelsea FC official video search/API and watch pages.

This manifest stores official page URLs and metadata. It does not download or
save login-required streams. Place legally obtained videos in
`data/chelsea/videos`, then run:

```bash
python -m pitchgraph.scripts.video_batch data/chelsea/videos data/chelsea/video_measurements --stride 10 --device mps
```

Summary:
- Fixture rows checked: {len(manifest)}
- Official video pages found: {found}
- Marked login-required: {login}

Files:
- `chelsea_2025_26_epl_video_sources.csv`
- `chelsea_2025_26_epl_video_sources.json`
- `chelsea_2025_26_epl_video_candidates.csv`
- `chelsea_2025_26_epl_video_candidates.json`
"""
    (out_dir / "README.md").write_text(body)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches-csv", type=Path, default=Path(DEFAULT_MATCHES_CSV))
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument("--probe-generated", action="store_true",
                        help="Also probe likely official full-match URL slugs. Slower.")
    args = parser.parse_args(argv)

    manifest, _ = build_manifest(args.matches_csv, args.out, probe_generated=args.probe_generated)
    write_readme(manifest, args.out)
    found = int((manifest["status"] == "found_official_page").sum())
    login = int(manifest["requires_login"].fillna(False).sum())
    print(f"wrote {len(manifest)} fixture video-source rows -> {args.out}")
    print(f"official pages found: {found} | login-required: {login}")
    missing = manifest[manifest["status"] != "found_official_page"]
    if len(missing):
        print("missing official pages for:")
        for row in missing.itertuples(index=False):
            print(f"  {row.date} {row.home_team} vs {row.away_team}")


if __name__ == "__main__":
    main()
