#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "final_figures" / "main"
SVG_OVERLAY_START = "<!-- AMF response label overlay: start -->"
SVG_OVERLAY_END = "<!-- AMF response label overlay: end -->"
FIGURE3_TITLES = [
    ["#1 Local richness  |SHAP|=1.20", "#3 Dark diversity  |SHAP|=0.94", "#2 Plant pathogens  |SHAP|=1.17", "#4 Soil pH  |SHAP|=0.72"],
    ["#1 Local richness  |SHAP|=2.47", "#3 Dark diversity  |SHAP|=0.92", "#2 Plant pathogens  |SHAP|=0.99", "#4 Soil pH  |SHAP|=0.65"],
    ["#5 Local richness  |SHAP|=0.23", "#2 Dark diversity  |SHAP|=0.54", "#1 Soil C  |SHAP|=1.10", "#3 Precipitation  |SHAP|=0.47"],
]
FIGURE3_TITLE_CENTERS = [174, 444, 710, 978]
FIGURE3_TITLE_BASELINES = [16, 310, 604]
ALPHA_DARK_MODEL_KEY = "Richness + dark"
FIGURE3_DESCRIPTIONS = [
    ("AM fungal diversity", "80/20 held-out SHAP; Mean test R²=0.21"),
    ("Biomass (NLFA)", "80/20 held-out SHAP; Mean test R²=-0.02"),
    ("Biomass (PLFA)", "80/20 held-out SHAP; Mean test R²=0.22"),
]


def _replace_svg_label(path: Path, overlay: str) -> None:
    content = path.read_text(encoding="utf-8")
    if SVG_OVERLAY_START in content:
        start = content.index(SVG_OVERLAY_START)
        end = content.index(SVG_OVERLAY_END, start) + len(SVG_OVERLAY_END)
        content = content[:start] + overlay + content[end:]
    else:
        content = content.replace("</svg>", f"{overlay}\n</svg>")
    path.write_text(content, encoding="utf-8")


def _replace_figure3_png_labels(path: Path) -> None:
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    scale = image.width / 1138.398557
    title_font = ImageFont.truetype("DejaVuSans.ttf", round(11 * scale))
    description_font = ImageFont.truetype("DejaVuSans.ttf", round(12 * scale))

    for baseline_y, titles in zip(FIGURE3_TITLE_BASELINES, FIGURE3_TITLES, strict=True):
        draw.rectangle((0, round((baseline_y - 15) * scale), image.width, round((baseline_y + 4) * scale)), fill="white")
        for center_x, title in zip(FIGURE3_TITLE_CENTERS, titles, strict=True):
            draw.text((round(center_x * scale), round(baseline_y * scale)), title, fill="black", font=title_font, anchor="ms")

    for row_index, baseline_y in enumerate([38, 332, 626]):
        response, performance = FIGURE3_DESCRIPTIONS[row_index]
        draw.rectangle((round(53 * scale), round((baseline_y - 13) * scale), round(340 * scale), round((baseline_y + 34) * scale)), fill="white")
        for offset_y, description in zip([0, 15, 30], [response, ALPHA_DARK_MODEL_KEY, performance], strict=True):
            draw.text((round(54 * scale), round((baseline_y + offset_y) * scale)), description, fill="black", font=description_font, anchor="ls")
    image.save(path)


def main() -> None:
    figure3_svg = FIGURE_DIR / "Figure3_shap_dependence_panels.svg"
    _replace_svg_label(
        figure3_svg,
        f'''{SVG_OVERLAY_START}
  <g id="amf_response_label_overlay">
   <g font-family="DejaVu Sans" font-size="11" fill="#000000" text-anchor="middle">
    <rect x="0" y="0" width="1138.398557" height="20" fill="#ffffff"/>
    <rect x="0" y="294" width="1138.398557" height="20" fill="#ffffff"/>
    <rect x="0" y="588" width="1138.398557" height="20" fill="#ffffff"/>
    <text x="174" y="16">#1 Local richness  |SHAP|=1.20</text><text x="444" y="16">#3 Dark diversity  |SHAP|=0.94</text><text x="710" y="16">#2 Plant pathogens  |SHAP|=1.17</text><text x="978" y="16">#4 Soil pH  |SHAP|=0.72</text>
    <text x="174" y="310">#1 Local richness  |SHAP|=2.47</text><text x="444" y="310">#3 Dark diversity  |SHAP|=0.92</text><text x="710" y="310">#2 Plant pathogens  |SHAP|=0.99</text><text x="978" y="310">#4 Soil pH  |SHAP|=0.65</text>
    <text x="174" y="604">#5 Local richness  |SHAP|=0.23</text><text x="444" y="604">#2 Dark diversity  |SHAP|=0.54</text><text x="710" y="604">#1 Soil C  |SHAP|=1.10</text><text x="978" y="604">#3 Precipitation  |SHAP|=0.47</text>
   </g>
    <g font-family="DejaVu Sans" font-size="12" fill="#000000">
     <rect x="53" y="25" width="287" height="47" fill="#ffffff"/><text x="54" y="38">{FIGURE3_DESCRIPTIONS[0][0]}</text><text x="54" y="53">{ALPHA_DARK_MODEL_KEY}</text><text x="54" y="68">{FIGURE3_DESCRIPTIONS[0][1]}</text>
     <rect x="53" y="319" width="287" height="47" fill="#ffffff"/><text x="54" y="332">{FIGURE3_DESCRIPTIONS[1][0]}</text><text x="54" y="347">{ALPHA_DARK_MODEL_KEY}</text><text x="54" y="362">{FIGURE3_DESCRIPTIONS[1][1]}</text>
     <rect x="53" y="613" width="287" height="47" fill="#ffffff"/><text x="54" y="626">{FIGURE3_DESCRIPTIONS[2][0]}</text><text x="54" y="641">{ALPHA_DARK_MODEL_KEY}</text><text x="54" y="656">{FIGURE3_DESCRIPTIONS[2][1]}</text>
   </g>
  </g>
  {SVG_OVERLAY_END}''',
    )
    _replace_figure3_png_labels(FIGURE_DIR / "Figure3_shap_dependence_panels.png")


if __name__ == "__main__":
    main()
