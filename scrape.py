import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import os

BASE_URL = "https://www.srmist.edu.in"

# Priority: staff/faculty pages first, then general pages
START_URLS = [
    "https://www.srmist.edu.in/staff-finder/",
    "https://www.srmist.edu.in/engineering/departments",
    "https://www.srmist.edu.in/faculty/",
    "https://www.srmist.edu.in/about",
    "https://www.srmist.edu.in/facilities",
    "https://www.srmist.edu.in/campus",
    "https://www.srmist.edu.in/academics",
    "https://www.srmist.edu.in/research",
    "https://www.srmist.edu.in/admissions",
]

# Browser-like headers to avoid 403 blocks
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Referer": "https://www.srmist.edu.in/",
}

# Keywords that suggest faculty/staff pages (crawl these deeper)
PRIORITY_KEYWORDS = [
    "faculty", "staff", "department", "professor", "dean",
    "hod", "head", "academic", "school", "college"
]

visited = set()
to_visit = list(START_URLS)   # use list for ordered (priority first)

OUTPUT_FILE = "data/website_data.txt"
os.makedirs("data", exist_ok=True)

session = requests.Session()
session.headers.update(HEADERS)


def is_valid(url):
    parsed = urlparse(url)
    return (
        parsed.netloc == urlparse(BASE_URL).netloc
        and not url.endswith((".pdf", ".jpg", ".png", ".zip", ".docx"))
    )


def is_priority(url):
    url_lower = url.lower()
    return any(kw in url_lower for kw in PRIORITY_KEYWORDS)


def clean_soup(soup):
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
        tag.decompose()
    return soup


def extract_staff_names(soup):
    """Specifically extract staff/faculty names from common patterns."""
    names = []

    # Pattern 1: Elements with class hints for faculty
    for el in soup.find_all(class_=lambda c: c and any(
        kw in c.lower() for kw in ["faculty", "staff", "member", "person", "name", "profile"]
    )):
        text = el.get_text(strip=True)
        if 5 < len(text) < 100:
            names.append(text)

    # Pattern 2: Strong/bold tags inside list items or divs (common for name display)
    for tag in soup.find_all(["strong", "b"]):
        text = tag.get_text(strip=True)
        if 5 < len(text) < 80 and any(
            word in text.lower() for word in ["dr.", "prof.", "mr.", "ms.", "mrs."]
        ):
            names.append(f"Faculty: {text}")

    return names


def extract_structured_text(soup, url):
    content = []

    # Page title as context
    title = soup.find("title")
    if title:
        content.append(f"## Page: {title.get_text(strip=True)}\n")

    # Headings
    for tag in soup.find_all(["h1", "h2", "h3", "h4"]):
        text = tag.get_text(strip=True)
        if text:
            content.append(f"\n### {text}")

    # Paragraphs
    for p in soup.find_all("p"):
        text = p.get_text(strip=True)
        if len(text) > 40:
            content.append(text)

    # Lists
    for li in soup.find_all("li"):
        text = li.get_text(strip=True)
        if len(text) > 20:
            content.append(f"- {text}")

    # Tables (important for staff directories)
    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
            cols = [c for c in cols if c]
            if cols:
                content.append(" | ".join(cols))

    # Staff name patterns
    staff = extract_staff_names(soup)
    if staff:
        content.append("\n--- Staff/Faculty Detected ---")
        content.extend(staff)

    return "\n".join(content)


def get_links(soup, current_url):
    links = []
    priority = []
    normal = []

    for a in soup.find_all("a", href=True):
        href = urljoin(current_url, a["href"]).split("#")[0]
        if is_valid(href) and href not in visited:
            if is_priority(href):
                priority.append(href)
            else:
                normal.append(href)

    # Priority links go first
    return priority + normal


all_text = []
max_pages = 200   # Reasonable limit

while to_visit and len(visited) < max_pages:
    url = to_visit.pop(0)   # FIFO — respects priority order

    if url in visited:
        continue

    print(f"[{len(visited)+1}/{max_pages}] Scraping: {url}")
    visited.add(url)

    try:
        res = session.get(url, timeout=15)

        if res.status_code == 403:
            print(f"  -> 403 blocked: {url}")
            continue
        if res.status_code != 200:
            print(f"  -> Status {res.status_code}: {url}")
            continue

        soup = BeautifulSoup(res.text, "html.parser")
        soup = clean_soup(soup)

        structured_text = extract_structured_text(soup, url)
        if structured_text.strip():
            all_text.append(f"\n\n===== PAGE: {url} =====\n")
            all_text.append(structured_text)

        # Discover new links — priority ones inserted at front
        new_links = get_links(soup, url)
        for link in reversed(new_links):
            if link not in visited and link not in to_visit:
                to_visit.insert(0 if is_priority(link) else len(to_visit), link)

        time.sleep(0.5)   # Polite delay

    except Exception as e:
        print(f"  -> Failed: {url} — {e}")

# Save everything
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(all_text))

print(f"\nDone. {len(visited)} pages scraped.")
print(f"Data saved to {OUTPUT_FILE}")
