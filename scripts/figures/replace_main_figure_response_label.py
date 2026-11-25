#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "final_figures" / "main"
LABEL = "AM fungal diversity"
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
    label_font = ImageFont.truetype("DejaVuSans.ttf", round(9 * scale))

    for baseline_y, titles in zip(FIGURE3_TITLE_BASELINES, FIGURE3_TITLES, strict=True):
        draw.rectangle((0, round((baseline_y - 15) * scale), image.width, round((baseline_y + 4) * scale)), fill="white")
        for center_x, title in zip(FIGURE3_TITLE_CENTERS, titles, strict=True):
            draw.text((round(center_x * scale), round(baseline_y * scale)), title, fill="black", font=title_font, anchor="ms")

    for baseline_y in [47, 341, 635]:
        draw.rectangle((round(53 * scale), round((baseline_y - 9) * scale), round(205 * scale), round((baseline_y + 4) * scale)), fill="white")
        draw.text((round(54 * scale), round(baseline_y * scale)), ALPHA_DARK_MODEL_KEY, fill="black", font=label_font, anchor="ls")
    image.save(path)


def main() -> None:
    figure3_svg = FIGURE_DIR / "Figure3_shap_dependence_panels.svg"
    _replace_svg_label(
        figure3_svg,
        f'''{SVG_OVERLAY_START}
  <g id="amf_response_label_overlay">
   <rect x="53" y="26" width="120" height="14" fill="#ffffff"/>
   <text x="54.995816" y="36.070891" font-family="DejaVu Sans" font-size="9" fill="#000000">{LABEL}</text>
   <g font-family="DejaVu Sans" font-size="11" fill="#000000" text-anchor="middle">
    <rect x="0" y="0" width="1138.398557" height="20" fill="#ffffff"/>
    <rect x="0" y="294" width="1138.398557" height="20" fill="#ffffff"/>
    <rect x="0" y="588" width="1138.398557" height="20" fill="#ffffff"/>
    <text x="174" y="16">#1 Local richness  |SHAP|=1.20</text><text x="444" y="16">#3 Dark diversity  |SHAP|=0.94</text><text x="710" y="16">#2 Plant pathogens  |SHAP|=1.17</text><text x="978" y="16">#4 Soil pH  |SHAP|=0.72</text>
    <text x="174" y="310">#1 Local richness  |SHAP|=2.47</text><text x="444" y="310">#3 Dark diversity  |SHAP|=0.92</text><text x="710" y="310">#2 Plant pathogens  |SHAP|=0.99</text><text x="978" y="310">#4 Soil pH  |SHAP|=0.65</text>
    <text x="174" y="604">#5 Local richness  |SHAP|=0.23</text><text x="444" y="604">#2 Dark diversity  |SHAP|=0.54</text><text x="710" y="604">#1 Soil C  |SHAP|=1.10</text><text x="978" y="604">#3 Precipitation  |SHAP|=0.47</text>
   </g>
   <g font-family="DejaVu Sans" font-size="9" fill="#000000">
    <rect x="53" y="38" width="152" height="13" fill="#ffffff"/><text x="54" y="47">{ALPHA_DARK_MODEL_KEY}</text>
    <rect x="53" y="332" width="152" height="13" fill="#ffffff"/><text x="54" y="341">{ALPHA_DARK_MODEL_KEY}</text>
    <rect x="53" y="626" width="152" height="13" fill="#ffffff"/><text x="54" y="635">{ALPHA_DARK_MODEL_KEY}</text>
   </g>
  </g>
  {SVG_OVERLAY_END}''',
    )
    _replace_figure3_png_labels(FIGURE_DIR / "Figure3_shap_dependence_panels.png")


if __name__ == "__main__":
    main()
