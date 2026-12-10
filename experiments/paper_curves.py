"""Read the plotted curves out of the paper's Figure 4 and compare with our runs.

The paper's plots are vector graphics, so the points of each curve can be read
from the PDF. Figure 4 labels its horizontal axis from 0 to 4 x 10^3 with 21
points per curve. This script prints each point next to our separate-run
values from results/01_replication.json, reading the axis as five times
larger (one point per 1000 steps), and next to the end of our 20000-step run.

Needs PyMuPDF, which is not a project dependency:

    uv run --with pymupdf python experiments/paper_curves.py

The paper's PDF is downloaded from arXiv to data/ on first use.
"""

import json
import urllib.request

from common import ROOT

URL = "https://arxiv.org/pdf/2105.08869"
PDF = ROOT / "data" / "zhou2021.pdf"
PAGE = 8  # the page holding Figures 4 to 7
RED, BLUE = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)


def curves(page):
    """Return the Figure 4 curves as {(panel, color): [(x, y), ...]} in page coordinates."""
    out = {}
    for dr in page.get_drawings():
        r = dr["rect"]
        if dr.get("color") not in (RED, BLUE) or r.y0 > 150 or r.x0 > 300 or len(dr["items"]) != 20:
            continue
        pts = [dr["items"][0][1]] + [it[2] for it in dr["items"]]
        panel = "regret" if r.x0 < 180 else "payment"
        out[(panel, dr["color"])] = [(p.x, p.y) for p in pts]
    return out


def tick_scale(page, panel):
    """Page units per plotted unit on the vertical axis, from the lowest and highest tick labels."""
    lo, hi = (60, 80) if panel == "regret" else (180, 200)
    ticks = [(int(w[4]), (w[1] + w[3]) / 2) for w in page.get_text("words") if lo < w[0] < hi and 60 < w[1] < 150 and w[4].isdigit()]
    (v0, y0), (v1, y1) = min(ticks), max(ticks)
    return (y0 - y1) / (v1 - v0)


def main():
    """Print the extracted points against our values."""
    import pymupdf

    if not PDF.exists():
        PDF.parent.mkdir(exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        PDF.write_bytes(urllib.request.urlopen(req).read())
    page = pymupdf.open(PDF)[PAGE]
    cs = curves(page)
    res = json.load(open(ROOT / "results" / "01_replication.json"))
    for pname, color in (("ALnETC", BLUE), ("UCB-List", RED)):
        ours = {row["T"]: row for row in res["fig4"][pname]}
        end = res["fixed_horizon_20000"]["fig4"][pname]
        for panel in ("regret", "payment"):
            pts = cs[(panel, color)]
            scale = tick_scale(page, panel)
            vals = [(pts[0][1] - y) / scale for _, y in pts]
            print(f"Fig. 4 {pname} {panel}: axis mark, paper value, ours with T = 5 x mark")
            for k in range(1, 5):
                print(f"   mark {200 * k:5d}  paper {vals[k]:6.0f}  ours at T = {1000 * k}: {ours[1000 * k][panel]:6.0f}")
            print(f"   mark  4000  paper {vals[-1]:6.0f}  ours at T = 20000: {end[panel][-1]:6.0f}")


if __name__ == "__main__":
    main()
