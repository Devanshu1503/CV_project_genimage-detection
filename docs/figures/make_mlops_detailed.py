"""Draws docs/figures/mlops_detailed.svg (+ .png for slides). Run: python docs/figures/make_mlops_detailed.py"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

W, H = 1920, 1080
MAROON, DARK, INK, MUTED, LINE = "#800000", "#4d0b0b", "#1f1a17", "#6f6660", "#9a8f8a"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
out: list[str] = []


def text(x, y, s, size=16, color=INK, weight="normal", anchor="middle", italic=False):
    st = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
               f'text-anchor="{anchor}"{st}>{escape(s)}</text>')


def box(x, y, w, h, title, lines=(), style="solid", tsize=21, lsize=16):
    fill, stroke, tc, lc, dash = {
        "solid": (MAROON, MAROON, "#fff", "#f6e4e0", ""),
        "dark": (DARK, DARK, "#fff", "#eed8d3", ""),
        "outline": ("#fff", MAROON, MAROON, "#3a3330", ""),
        "dashed": ("#fff", MAROON, MAROON, "#3a3330", ' stroke-dasharray="8 6"'),
    }[style]
    shadow = ' filter="url(#sh)"' if style in ("solid", "dark") else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="2.5"{dash}{shadow}/>')
    n = len(lines)
    block = tsize + 10 + n * (lsize + 9)
    ty = y + (h - block) / 2 + tsize
    text(x + w / 2, ty, title, tsize, tc, "bold")
    for i, ln in enumerate(lines):
        text(x + w / 2, ty + 12 + (i + 1) * (lsize + 9) - 4, ln, lsize, lc)


def arrow(pts, color=LINE, dash=False, width=3, label=None, lpos=None, lanchor="middle"):
    d = "M" + " L".join(f"{px} {py}" for px, py in pts)
    da = ' stroke-dasharray="9 7"' if dash else ""
    mk = "ahm" if color == MAROON else "ah"
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} '
               f'stroke-linejoin="round" marker-end="url(#{mk})"/>')
    if label:
        lx, ly = lpos
        text(lx, ly, label, 14, MAROON if color == MAROON else MUTED, "bold", lanchor)


def band(y, h, title, sub):
    out.append(f'<rect x="40" y="{y}" width="1840" height="{h}" rx="20" fill="#faf5f3" stroke="#ead9d4" stroke-width="2"/>')
    out.append(f'<rect x="40" y="{y}" width="58" height="{h}" rx="20" fill="{MAROON}"/>')
    out.append(f'<rect x="78" y="{y}" width="20" height="{h}" fill="{MAROON}"/>')
    cx, cy = 69, y + h / 2
    out.append(f'<text transform="translate({cx - 2} {cy}) rotate(-90)" font-size="17" fill="#fff" '
               f'font-weight="bold" text-anchor="middle" letter-spacing="2">{escape(title)}</text>')
    out.append(f'<text transform="translate({cx + 17} {cy}) rotate(-90)" font-size="13" fill="#f2d9d4" '
               f'text-anchor="middle">{escape(sub)}</text>')


# header
text(40, 62, "MLOps architecture: serving, monitoring and retraining", 34, INK, "bold", "start")
text(40, 96, "Real vs AI-generated image detector (GenImage). Solid = built (src/, app/), dashed = planned.", 18, MUTED,
     anchor="start")
out.append(f'<rect x="1640" y="38" width="240" height="40" rx="20" fill="{MAROON}"/>')
text(1760, 64, "UChicago MSADS · ADSP 31023", 15, "#fff", "bold")

# 1 serving
band(120, 320, "ONLINE SERVING", "real time, per upload")
box(115, 205, 160, 150, "Users", ["moderators,", "platform", "any format"], "outline")
box(310, 175, 240, 210, "Entry points", ["Forensics Lab UI  ( / )", "REST  POST /predict", "Gradio demo (Colab)", "FastAPI · app/api.py"], "outline")
box(585, 195, 240, 170, "Preprocess", ["RGB, center crop", "224 px, JPEG q96", "identical to training"])
out.append(f'<rect x="860" y="140" width="540" height="285" rx="16" fill="#f3e4e0" stroke="#d9bcb5" stroke-width="2"/>')
text(880, 166, "Model service · src/inference.py · GPU / Apple MPS", 15, MAROON, "bold", "start")
box(880, 180, 500, 100, "Deployed: CLIP ViT-L/14 + LR + aug", ["frozen backbone + logistic-regression probe"], tsize=22)
box(880, 296, 242, 114, "Explainer", ["ResNet-50 + aug", "Grad-CAM on request"], "dark", tsize=19, lsize=15)
box(1138, 296, 242, 114, "Shadow challengers", ["CLIP · DINOv2 · ResNet-50", "logged, never returned"], "dashed", tsize=19, lsize=15)
box(1435, 195, 230, 170, "Verdict", ["P(fake) vs threshold 0.5", "uncertain band ±0.1", "real · uncertain · AI"])
box(1700, 205, 160, 150, "Response", ["score, verdict", "model version", "heatmap"], "outline")
arrow([(275, 280), (306, 280)])
arrow([(550, 280), (581, 280)])
arrow([(825, 280), (856, 280)])
arrow([(1400, 280), (1431, 280)])
arrow([(1665, 280), (1696, 280)])

# 2 monitoring
band(470, 245, "MONITORING", "daily job")
box(110, 505, 260, 188, "Retrain trigger", ["drift alert 2 days running", "canary AUROC < 0.75", "labelled fake acc 0.10 below", "its baseline for 2 weeks", "or quarterly"], "dashed", tsize=19, lsize=15)
box(420, 505, 330, 88, "Canary sets · monthly", ["~500 newest-generator fakes + 500 real"], "dashed", tsize=18, lsize=15)
box(420, 605, 330, 88, "Labelled sample", ["~1% moderator labels, uncertain first"], "dashed", tsize=18, lsize=15)
box(795, 500, 580, 198, "Monitoring job · src/monitoring.py", [
    "Score drift: PSI / KS vs clean reference (warn 0.10, alert 0.25)",
    "Share called AI: alert if it moves by more than 0.10",
    "Format mix: warn at TV distance ≥ 0.2 (size, JPEG q logged)",
    "Service health: p95 latency, error rate (errors logged)"], tsize=21, lsize=16)
box(1420, 520, 260, 155, "Prediction log", ["jsonl per day, no pixels", "hashes + scores", "config sha + git commit", "failed requests too"], "outline", tsize=20, lsize=15)
arrow([(1550, 365), (1550, 516)], label="every request", lpos=(1562, 507), lanchor="start")
arrow([(1420, 598), (1379, 598)])
arrow([(750, 549), (791, 549)])
arrow([(750, 649), (791, 649)])
arrow([(1000, 500), (1000, 486), (240, 486), (240, 501)], color=MAROON, dash=True, label="alert (planned)", lpos=(620, 479))

# 3 retraining
band(735, 315, "RETRAINING & RELEASE", "on trigger")
box(115, 800, 230, 180, "Data refresh", ["new fakes + real photos", "same preprocessing", "md5 + pHash leakage check"], "outline", tsize=20, lsize=15)
box(375, 800, 240, 180, "Retrain + augmentation", ["random JPEG / resize / blur", "ResNet-50 fine-tune", "CLIP / DINOv2 probe refit"], tsize=18, lsize=15)
box(645, 800, 240, 180, "Fixed benchmark", ["8 generators × 14 conditions", "+ canary sets", "bootstrap 95% CIs"], tsize=20, lsize=15)
box(915, 778, 420, 224, "Promotion rule: path A or B", ["A · accuracy: unseen AUROC +0.01, CI low > 0", "B · robustness: clean unseen drop ≤ 0.01", "and re-upload unseen AUROC +0.02", "both: SD1.4 drop ≤ 0.01, worst condition ≤ 0.02", "p95 latency ≤ 500 ms"], "dark", tsize=20, lsize=15)
box(1365, 800, 190, 180, "Shadow week", ["scores live traffic", "answers only logged"], "dashed", tsize=19, lsize=15)
box(1585, 800, 275, 180, "Model registry", ["checkpoints + sha256 version", "config.yaml, manifests", "Drive: genimage_project", "Docker image (planned)"], tsize=20, lsize=15)
arrow([(230, 693), (230, 796)])
for a, b in [(345, 375), (615, 645), (885, 915), (1335, 1365), (1555, 1585)]:
    arrow([(a, 890), (b - 4, 890)])
text(1125, 1024, "CLIP + aug passes path B, so it is the deployed model · if no path passes, the current model stays", 14, MUTED, italic=True)
arrow([(1730, 800), (1730, 452), (1300, 452), (1300, 429)], color=MAROON, dash=True,
      label="deploy / rollback", lpos=(1740, 760), lanchor="start")

text(1880, 1072, "Code: src/inference.py · src/monitoring.py · app/ · notebooks 03, 06, 08, 09", 13, MUTED, anchor="end")

defs = f'''<defs>
<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
<path d="M0 0 L10 5 L0 10 z" fill="{LINE}"/></marker>
<marker id="ahm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
<path d="M0 0 L10 5 L0 10 z" fill="{MAROON}"/></marker>
<filter id="sh" x="-5%" y="-5%" width="110%" height="120%"><feDropShadow dx="0" dy="3" stdDeviation="3" flood-opacity="0.18"/></filter>
</defs>'''
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="{FONT}">{defs}<rect width="{W}" height="{H}" fill="#fff"/>' + "".join(out) + "</svg>")

here = Path(__file__).parent
(here / "mlops_detailed.svg").write_text(svg, encoding="utf-8")
try:
    import cairosvg
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(here / "mlops_detailed.png"), output_width=W * 2)
    print("wrote svg + png")
except ImportError:
    print("wrote svg (pip install cairosvg for the png)")
