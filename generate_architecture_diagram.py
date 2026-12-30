"""Generate the high-resolution VisionGuard AI architecture slide."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "assets" / "slide3_architecture.png"
WIDTH, HEIGHT = 1920, 1080
BACKGROUND = "#0F172A"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int
) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and draw.textbbox((0, 0), candidate, font=font)[2] > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.ImageFont,
    center_x: int,
    top: int,
    fill: str,
    spacing: int = 14,
) -> None:
    y = top
    for line in lines:
        bounds = draw.textbbox((0, 0), line, font=font)
        width = bounds[2] - bounds[0]
        height = bounds[3] - bounds[1]
        draw.text((center_x - width / 2, y), line, font=font, fill=fill)
        y += height + spacing


def draw_stage(
    draw: ImageDraw.ImageDraw,
    x: int,
    label: str,
    title: str,
    description: str,
    accent: str,
    tag: str,
    fonts: dict[str, ImageFont.ImageFont],
) -> None:
    y, width, height = 330, 450, 470
    center_x = x + width // 2
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=30,
        fill="#111F34",
        outline="#334155",
        width=3,
    )
    draw.rounded_rectangle(
        (x + 28, y + 28, x + width - 28, y + 38),
        radius=5,
        fill=accent,
    )
    label_width = draw.textbbox((0, 0), label, font=fonts["label"])[2]
    draw.text(
        (center_x - label_width / 2, y + 68),
        label,
        font=fonts["label"],
        fill=accent,
    )
    title_lines = wrap_text(draw, title, fonts["title"], width - 62)
    draw_centered_lines(
        draw, title_lines, fonts["title"], center_x, y + 112, "#F8FAFC", spacing=5
    )
    draw.line(
        (x + 45, y + 242, x + width - 45, y + 242),
        fill="#26384F",
        width=2,
    )
    description_lines = wrap_text(draw, description, fonts["body"], width - 78)
    draw_centered_lines(
        draw,
        description_lines,
        fonts["body"],
        center_x,
        y + 270,
        "#CBD5E1",
        spacing=13,
    )
    tag_bounds = draw.textbbox((0, 0), tag, font=fonts["tag"])
    tag_width = tag_bounds[2] - tag_bounds[0] + 42
    tag_x = center_x - tag_width // 2
    draw.rounded_rectangle(
        (tag_x, y + height - 76, tag_x + tag_width, y + height - 38),
        radius=19,
        fill="#1E293B",
        outline=accent,
        width=1,
    )
    draw.text(
        (center_x, y + height - 57),
        tag,
        font=fonts["tag"],
        fill=accent,
        anchor="mm",
    )


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start_x: int,
    end_x: int,
    center_y: int,
    accent: str,
    label: str,
    font: ImageFont.ImageFont,
) -> None:
    arrowhead_width = 28
    draw.line(
        (start_x, center_y, end_x - arrowhead_width, center_y),
        fill=accent,
        width=8,
    )
    draw.polygon(
        [
            (end_x - arrowhead_width, center_y - 19),
            (end_x, center_y),
            (end_x - arrowhead_width, center_y + 19),
        ],
        fill=accent,
    )
    bounds = draw.textbbox((0, 0), label, font=font)
    text_width = bounds[2] - bounds[0]
    draw.text(
        ((start_x + end_x) / 2 - text_width / 2, center_y - 57),
        label,
        font=font,
        fill="#94A3B8",
    )


def generate_diagram() -> Path:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    fonts = {
        "title": load_font(58, bold=True),
        "subtitle": load_font(26),
        "label": load_font(20, bold=True),
        "title_card": load_font(34, bold=True),
        "body": load_font(27),
        "tag": load_font(16, bold=True),
        "arrow": load_font(17, bold=True),
        "footer": load_font(17),
    }

    heading = "VISIONGUARD AI | SYSTEM ARCHITECTURE"
    heading_bounds = draw.textbbox((0, 0), heading, font=fonts["title"])
    draw.text(
        ((WIDTH - (heading_bounds[2] - heading_bounds[0])) / 2, 112),
        heading,
        font=fonts["title"],
        fill="#F8FAFC",
    )
    subtitle = "From factory signals to actionable quality and maintenance decisions"
    subtitle_bounds = draw.textbbox((0, 0), subtitle, font=fonts["subtitle"])
    draw.text(
        ((WIDTH - (subtitle_bounds[2] - subtitle_bounds[0])) / 2, 198),
        subtitle,
        font=fonts["subtitle"],
        fill="#94A3B8",
    )

    stages = [
        (
            85,
            "STAGE 1 · INPUTS",
            "Inputs",
            "Factory Camera Feed & Machine Telemetry (Temp, Vibration, RPM)",
            "#38BDF8",
            "LIVE FACTORY SIGNALS",
        ),
        (
            735,
            "STAGE 2 · INTELLIGENCE",
            "VisionGuard AI Engine",
            "OpenCV Defect Detection + Sensor Anomaly Scoring + LLM Diagnostic Engine",
            "#A78BFA",
            "MULTI-SIGNAL ANALYSIS",
        ),
        (
            1385,
            "STAGE 3 · OUTPUT",
            "Output",
            "Real-Time Defect Alerts & 3-Step Operator Action Plan",
            "#34D399",
            "OPERATOR READY",
        ),
    ]
    for x, label, title, description, accent, tag in stages:
        draw_stage(draw, x, label, title, description, accent, tag, fonts)

    draw_arrow(draw, 552, 706, 565, "#38BDF8", "ANALYZE", fonts["arrow"])
    draw_arrow(draw, 1202, 1356, 565, "#A78BFA", "RESPOND", fonts["arrow"])
    footer = "HEXAGON HEXART.IN COHORT  ·  TEAM HX-551  ·  PHASE 2 DEMO"
    footer_bounds = draw.textbbox((0, 0), footer, font=fonts["footer"])
    draw.text(
        ((WIDTH - (footer_bounds[2] - footer_bounds[0])) / 2, 916),
        footer,
        font=fonts["footer"],
        fill="#64748B",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT, format="PNG", optimize=True, dpi=(150, 150))
    return OUTPUT


if __name__ == "__main__":
    print(f"Generated architecture diagram: {generate_diagram()}")
