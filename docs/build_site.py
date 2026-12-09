"""Build the documentation website from the Markdown pages in this folder.

    pip install -e ".[docs]"
    python docs/build_site.py              # writes site/
    python -m http.server -d site          # preview at http://localhost:8000

The pages stay plain Markdown, so they also read well on GitHub. The site is
static HTML (one folder per page), deployable on Vercel or any static host.
"""

import html
import json
import random
import re
import shutil
import sys
from pathlib import Path

import markdown

DOCS = Path(__file__).parent
ROOT = DOCS.parent
SITE = ROOT / "site"
REPO = "https://github.com/MutfoJ/simlearn"
sys.path.insert(0, str(ROOT))
from simlearn._version import __version__  # noqa: E402

# (group, [(file, title in the sidebar)]) in reading order.
NAV = [
    ("Get started", [("index.md", "Overview"), ("install.md", "Install"), ("quickstart.md", "Quickstart")]),
    ("Guide", [("models.md", "Models and moments"), ("learners.md", "Learners"),
               ("uncertainty.md", "Standard errors"), ("refinement.md", "Local refinement"),
               ("evaluation.md", "Evaluation"), ("performance.md", "Speed, saving and caching")]),
    ("Reference", [("api.md", "API reference"), ("faq.md", "Questions")]),
]
PAGES = [page for _, pages in NAV for page in pages]
DESCRIPTION = "simlearn estimates the parameters of any model you can simulate, by training a learner on simulations."


def url(file):
    return "/" if file == "index.md" else f"/{file[:-3]}/"


def render(text):
    md = markdown.Markdown(extensions=[
        "fenced_code", "tables", "attr_list", "admonition", "sane_lists",
        "codehilite", "toc"],
        extension_configs={
            "codehilite": {"css_class": "highlight", "guess_lang": False},
            "toc": {"permalink": "#", "permalink_title": "Link to this section", "toc_depth": "2-3"},
        })
    body = md.convert(text)
    return body, md.toc_tokens


def fix_links(body):
    """Markdown links between pages (install.md#x) become site paths (/install/#x);
    links to the repository's own files go to GitHub."""
    def page(match):
        name, anchor = match.group(1), match.group(2) or ""
        return f'href="{url(name + ".md")}{anchor}"'
    body = re.sub(r'href="([a-z_]+)\.md(#[^"]*)?"', page, body)
    body = re.sub(r'href="\.\./([^"]+)"', lambda m: f'href="{REPO}/blob/main/{m.group(1)}"', body)
    body = re.sub(r'<a href="(https?://[^"]+)"', r'<a href="\1" rel="noopener"', body)
    return body


def draw_hats(body):
    """θ̂ written with a combining circumflex: fonts place that hat poorly on Greek letters,
    so outside code blocks the hat is drawn by CSS (.hat) instead."""
    parts = re.split(r"(<pre.*?</pre>)", body, flags=re.S)
    return "".join(part if part.startswith("<pre") else
                   re.sub("([θΘ])̂", r'<span class="hat">\1</span>', part) for part in parts)


def wrap_tables(body):
    return re.sub(r"<table>(.*?)</table>",
                  r'<div class="table-wrap" tabindex="0" role="region" aria-label="Table, scrolls sideways">'
                  r"<table>\1</table></div>", body, flags=re.S)


def plain(fragment):
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", fragment))).strip()


def search_entries(file, title, body):
    """One entry per section (split at h2), for the search box."""
    entries = []
    parts = re.split(r'(<h2 id="[^"]+">.*?</h2>)', body, flags=re.S)
    entries.append({"page": title, "section": title, "url": url(file), "text": plain(parts[0])[:400]})
    for i in range(1, len(parts) - 1, 2):
        anchor = re.search(r'id="([^"]+)"', parts[i]).group(1)
        heading = plain(re.sub(r'<a class="headerlink".*?</a>', "", parts[i]))
        entries.append({"page": title, "section": heading, "url": f"{url(file)}#{anchor}",
                        "text": plain(parts[i + 1])[:400]})
    return entries


def hero_figure():
    """The prior box Θ filled with simulated draws, the small refinement box around the
    estimate, and the estimate itself: what the package does, in one picture."""
    rng = random.Random(7)
    x0, y0, w, h = 40, 34, 420, 280
    ex, ey = x0 + 0.70 * w, y0 + 0.40 * h          # the estimate θ̂
    bw, bh = 116, 84                                # the refinement box
    bx, by = ex - bw / 2, ey - bh / 2
    wide = "".join(f'<circle cx="{x0 + 4 + rng.random() * (w - 8):.1f}" cy="{y0 + 4 + rng.random() * (h - 8):.1f}" '
                   f'r="2.5"/>' for _ in range(240))
    near = "".join(f'<circle cx="{bx + 3 + rng.random() * (bw - 6):.1f}" cy="{by + 3 + rng.random() * (bh - 6):.1f}" '
                   f'r="2"/>' for _ in range(130))
    return f"""<svg class="hero-figure" viewBox="0 0 480 350" role="img" aria-labelledby="fig-title fig-desc">
  <title id="fig-title">Simulations in the prior box, and a refinement box around the estimate</title>
  <desc id="fig-desc">A large rectangle, the prior box Θ, is filled with scattered dots: parameter values that were
  simulated. A small rectangle around the estimate θ̂ holds a dense cloud of dots: the second round of
  simulations used by local refinement.</desc>
  <rect class="fig-box" x="{x0}" y="{y0}" width="{w}" height="{h}"/>
  <g class="fig-draws">{wide}</g>
  <g class="fig-round2">
    <rect class="fig-small" x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh}"/>
    <g class="fig-near">{near}</g>
  </g>
  <circle class="fig-est-ring" cx="{ex:.1f}" cy="{ey:.1f}" r="9"/>
  <circle class="fig-est" cx="{ex:.1f}" cy="{ey:.1f}" r="4.6"/>
  <text class="fig-label fig-est-label" x="{ex + 14:.1f}" y="{ey + 7:.1f}">θ</text>
  <path class="fig-hat" d="M{ex + 15.5:.1f} {ey - 12:.1f} l4.6 -5.2 l4.6 5.2"/>
  <text class="fig-note" x="{bx + bw:.1f}" y="{by - 8:.1f}" text-anchor="end">refinement box</text>
  <text class="fig-label" x="{x0}" y="{y0 - 10}">Θ, the prior box</text>
  <text class="fig-axis" x="{x0 + w / 2}" y="{y0 + h + 28}" text-anchor="middle">θ₁</text>
  <text class="fig-axis" x="{x0 - 18}" y="{y0 + h / 2 + 5}" text-anchor="middle">θ₂</text>
</svg>"""


def sidebar(current):
    groups = []
    for group, pages in NAV:
        current_mark = ' aria-current="page"'
        items = "".join(f'<li><a href="{url(f)}"{current_mark if f == current else ""}>{t}</a></li>'
                        for f, t in pages)
        groups.append(f'<h2 class="nav-group">{group}</h2><ul>{items}</ul>')
    return "".join(groups)


def on_this_page(toc):
    sections = toc                                   # the h2 headings (toc_depth starts at 2)
    if len(sections) < 2:
        return ""
    items = "".join(f'<li><a href="#{t["id"]}">{html.escape(plain(t["name"]))}</a></li>' for t in sections)
    return f'<nav class="toc" aria-labelledby="toc-title"><h2 id="toc-title">On this page</h2><ul>{items}</ul></nav>'


def pager(index):
    links = []
    if index > 0:
        f, t = PAGES[index - 1]
        links.append(f'<a class="prev" href="{url(f)}"><span>Previous</span>{t}</a>')
    if index < len(PAGES) - 1:
        f, t = PAGES[index + 1]
        links.append(f'<a class="next" href="{url(f)}"><span>Next</span>{t}</a>')
    return f'<nav class="pager" aria-label="Previous and next page">{"".join(links)}</nav>'


THEME_BOOT = ("<script>(function(){var t=localStorage.getItem('theme');"
              "if(t)document.documentElement.dataset.theme=t;})();</script>")


def layout(title, content, current, toc_html, home=False):
    page_title = "simlearn: estimate any model you can simulate" if home else f"{title} | simlearn"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(page_title)}</title>
<meta name="description" content="{html.escape(DESCRIPTION)}">
<meta name="color-scheme" content="light dark">
<link rel="icon" href="/assets/favicon.svg" type="image/svg+xml">
<link rel="preload" href="/assets/fonts/SourceSerif4-Roman.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="/assets/style.css">
{THEME_BOOT}
</head>
<body class="{'home' if home else 'doc'}">
<a class="skip" href="#main">Skip to content</a>
<header class="topbar">
  <button class="menu-button" type="button" aria-expanded="false" aria-controls="sidebar">Menu</button>
  <a class="wordmark" href="/">simlearn <span class="version">{__version__}</span></a>
  <div class="search" role="search">
    <label class="visually-hidden" for="search-input">Search the documentation</label>
    <input id="search-input" type="search" placeholder="Search" autocomplete="off"
           aria-describedby="search-hint" aria-controls="search-results">
    <span id="search-hint" class="visually-hidden">Type to search; results appear below. Press slash to focus.</span>
    <ul id="search-results" class="search-results" hidden></ul>
    <p id="search-status" class="visually-hidden" aria-live="polite"></p>
  </div>
  <a class="repo" href="{REPO}" rel="noopener">GitHub</a>
  <button class="theme-button" type="button" aria-label="Switch to dark theme">
    <svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="M10 3a7 7 0 0 0 0 14z"/></svg>
  </button>
</header>
<div class="frame">
  <nav id="sidebar" class="sidebar" aria-label="Documentation">{sidebar(current)}</nav>
  <main id="main" tabindex="-1">
{content}
  </main>
  <aside class="aside">{toc_html}</aside>
</div>
<footer class="footer">
  <p>simlearn {__version__}. The method is Wei and Jiang (2025), <cite>Marketing Science</cite> 44(1).
  Source and issues on <a href="{REPO}" rel="noopener">GitHub</a>.</p>
</footer>
<script src="/assets/app.js" defer></script>
</body>
</html>
"""


def build():
    SITE.mkdir(exist_ok=True)
    for old in SITE.iterdir():                 # empty it, but keep the folder and its Vercel link
        if old.name != ".vercel":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    (SITE / "assets").mkdir()
    shutil.copytree(DOCS / "assets", SITE / "assets", dirs_exist_ok=True)
    index = []
    for i, (file, title) in enumerate(PAGES):
        text = (DOCS / file).read_text(encoding="utf-8")
        home = file == "index.md"
        if home:  # the first heading and tagline become the hero
            lines = text.splitlines()
            tagline = next(line for line in lines if line.startswith("**")).strip("*")
            text = "\n".join(line for line in lines if not line.startswith(("# ", "**")))
        body, toc = render(text)
        body = draw_hats(wrap_tables(fix_links(body)))
        index += search_entries(file, title, body)
        if home:
            body = re.sub(r"<p>", '<p class="lead">', body, count=1)
            lead_end = body.index("</p>") + 4
            hero = (f'<section class="hero" aria-labelledby="hero-title"><div class="hero-text">'
                    f'<h1 id="hero-title">{html.escape(tagline)}</h1>{body[:lead_end]}'
                    f'<p class="hero-actions"><a class="button primary" href="/quickstart/">Read the quickstart</a>'
                    f'<a class="button" href="/install/">Install</a></p></div>{hero_figure()}</section>')
            content = f'<article class="prose">{hero}{body[lead_end:]}{pager(i)}</article>'
        else:
            content = f'<article class="prose">{body}{pager(i)}</article>'
        out = SITE / url(file).strip("/") / "index.html" if not home else SITE / "index.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(layout(title, content, file, "" if home else on_this_page(toc), home), encoding="utf-8")
    (SITE / "assets" / "search.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    missing = ('<article class="prose"><h1>Page not found</h1><p>This page does not exist. '
               'Go to the <a href="/">overview</a> or search above.</p></article>')
    (SITE / "404.html").write_text(layout("Page not found", missing, "", ""), encoding="utf-8")
    (SITE / "vercel.json").write_text(json.dumps({"trailingSlash": True}, indent=2), encoding="utf-8")
    print(f"built {len(PAGES)} pages into {SITE}")


if __name__ == "__main__":
    build()
