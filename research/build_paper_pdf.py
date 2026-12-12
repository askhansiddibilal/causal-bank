from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape
import re

import markdown
from bs4 import BeautifulSoup, NavigableString, Tag
from matplotlib.mathtext import math_to_image
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    ListFlowable,
    ListItem,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "CAUSAL_BANK_RESEARCH_PAPER.md"
OUTPUT = ROOT / "CAUSAL_BANK_RESEARCH_PAPER.pdf"

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="PaperTitle",
    parent=styles["Title"],
    fontName="Helvetica-Bold",
    fontSize=23,
    leading=29,
    alignment=TA_CENTER,
    spaceAfter=22,
    textColor=colors.HexColor("#17243A"),
))

styles.add(ParagraphStyle(
    name="PaperH1",
    parent=styles["Heading1"],
    fontSize=16,
    leading=20,
    spaceBefore=18,
    spaceAfter=9,
    textColor=colors.HexColor("#17243A"),
    keepWithNext=True,
))

styles.add(ParagraphStyle(
    name="PaperH2",
    parent=styles["Heading2"],
    fontSize=12,
    leading=16,
    spaceBefore=13,
    spaceAfter=6,
    textColor=colors.HexColor("#263B59"),
    keepWithNext=True,
))

styles.add(ParagraphStyle(
    name="PaperH3",
    parent=styles["Heading3"],
    fontSize=10,
    leading=13,
    spaceBefore=10,
    spaceAfter=5,
    keepWithNext=True,
))

styles.add(ParagraphStyle(
    name="PaperBody",
    parent=styles["BodyText"],
    fontName="Times-Roman",
    fontSize=9.5,
    leading=14,
    alignment=TA_JUSTIFY,
    spaceAfter=8,
))

styles.add(ParagraphStyle(
    name="PaperBullet",
    parent=styles["BodyText"],
    fontName="Times-Roman",
    fontSize=9.5,
    leading=13,
    spaceAfter=3,
))

styles.add(ParagraphStyle(
    name="PaperCaption",
    parent=styles["BodyText"],
    fontSize=8,
    leading=10,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#555555"),
    spaceAfter=10,
))

styles.add(ParagraphStyle(
    name="PaperCode",
    parent=styles["Code"],
    fontName="Courier",
    fontSize=7,
    leading=9,
    leftIndent=8,
    rightIndent=8,
    backColor=colors.HexColor("#F1F3F5"),
    borderPadding=6,
    spaceBefore=5,
    spaceAfter=8,
))


def normalize_math(formula):
    """Normalize supported multiline LaTeX for Matplotlib mathtext."""
    formula = formula.strip()

    formula = formula.replace(r"\begin{aligned}", "")
    formula = formula.replace(r"\end{aligned}", "")
    formula = formula.replace(r"\begin{cases}", "")
    formula = formula.replace(r"\end{cases}", "")

    formula = formula.replace("&", "")
    formula = formula.replace(r"\\", " ")

    return re.sub(r"\s+", " ", formula).strip()


def render_equations(source_text, temporary_directory):
    """Replace display equations with image placeholders."""
    equations = {}

    def replace_equation(match):
        number = len(equations)
        formula = normalize_math(match.group(1))

        image_path = Path(temporary_directory) / f"equation_{number}.png"

        math_to_image(
            f"${formula}$",
            str(image_path),
            dpi=300,
            format="png",
            color="#17243A",
        )

        equations[str(number)] = image_path

        return (
            f'<div class="math-block" '
            f'data-math-id="{number}"></div>'
        )

    processed = re.sub(
        r"\\\[(.*?)\\\]",
        replace_equation,
        source_text,
        flags=re.DOTALL,
    )

    return processed, equations


def inline_html(node):
    if isinstance(node, NavigableString):
        return escape(str(node))

    if not isinstance(node, Tag):
        return ""

    content = "".join(inline_html(child) for child in node.children)
    tag = node.name

    if tag in ("strong", "b"):
        return f"<b>{content}</b>"

    if tag in ("em", "i"):
        return f"<i>{content}</i>"

    if tag == "code":
        return f'<font name="Courier" size="8">{content}</font>'

    if tag == "br":
        return "<br/>"

    if tag == "a":
        href = escape(node.get("href", ""), {'"': "&quot;"})
        return f'<link href="{href}" color="blue">{content}</link>'

    return content


def convert_list(element, ordered=False):
    items = []

    for child in element.find_all("li", recursive=False):
        content = "".join(
            inline_html(part)
            if isinstance(part, (NavigableString, Tag))
            and getattr(part, "name", None) not in ("ul", "ol")
            else ""
            for part in child.contents
        )

        items.append(ListItem(
            Paragraph(content, styles["PaperBullet"]),
            leftIndent=14,
        ))

    return ListFlowable(
        items,
        bulletType="1" if ordered else "bullet",
        start="1",
        leftIndent=20,
        bulletFontSize=8,
    )


def convert_table(element):
    rows = []

    for tr in element.find_all("tr"):
        cells = []

        for cell in tr.find_all(["th", "td"], recursive=False):
            cells.append(Paragraph(
                inline_html(cell),
                styles["PaperBullet"],
            ))

        rows.append(cells)

    if not rows:
        return None

    column_count = max(len(row) for row in rows)

    for row in rows:
        row.extend([""] * (column_count - len(row)))

    table = Table(
        rows,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17243A")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D1DC")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

    return table


def convert_image(element):
    src = element.get("src", "")
    path = (ROOT / src).resolve()

    if not path.is_file():
        print(f"WARNING: Image not found: {path}")
        return None

    img = Image(str(path))
    max_width = 6.2 * inch
    max_height = 7.0 * inch

    scale = min(
        max_width / img.imageWidth,
        max_height / img.imageHeight,
        1,
    )

    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    img.hAlign = "CENTER"

    return img


def convert_math(element, equations):
    equation_id = element.get("data-math-id")
    image_path = equations.get(equation_id)

    if image_path is None:
        return None

    with PILImage.open(image_path) as rendered:
        pixel_width, pixel_height = rendered.size

    # Convert 300-DPI image dimensions into PDF points.
    scale = 72 / 300
    draw_width = pixel_width * scale
    draw_height = pixel_height * scale

    max_width = 6.2 * inch
    max_height = 2.5 * inch

    fit_scale = min(
        max_width / draw_width,
        max_height / draw_height,
        1,
    )

    img = Image(
        str(image_path),
        width=draw_width * fit_scale,
        height=draw_height * fit_scale,
    )

    img.hAlign = "CENTER"

    return img


def build_story(equations, source_path=SOURCE):
    source_text = source_path.read_text(encoding="utf-8")

    html = markdown.markdown(
        source_text,
        extensions=["tables", "fenced_code", "sane_lists"],
    )

    soup = BeautifulSoup(html, "html.parser")
    story = []

    for element in soup.contents:
        if isinstance(element, NavigableString):
            continue

        if not isinstance(element, Tag):
            continue

        tag = element.name

        if tag == "div" and "math-block" in element.get("class", []):
            equation = convert_math(element, equations)

            if equation:
                story.extend([
                    Spacer(1, 5),
                    equation,
                    Spacer(1, 8),
                ])

        elif tag == "h1":
            story.append(
                Paragraph(inline_html(element), styles["PaperTitle"])
            )

        elif tag == "h2":
            story.append(
                Paragraph(inline_html(element), styles["PaperH1"])
            )

        elif tag == "h3":
            story.append(
                Paragraph(inline_html(element), styles["PaperH2"])
            )

        elif tag in ("h4", "h5", "h6"):
            story.append(
                Paragraph(inline_html(element), styles["PaperH3"])
            )

        elif tag == "p":
            image_tag = element.find("img")

            if image_tag:
                img = convert_image(image_tag)

                if img:
                    story.extend([
                        Spacer(1, 5),
                        img,
                        Spacer(1, 5),
                    ])

                caption = element.get_text(" ", strip=True)

                if caption:
                    story.append(
                        Paragraph(escape(caption), styles["PaperCaption"])
                    )
            else:
                story.append(
                    Paragraph(inline_html(element), styles["PaperBody"])
                )

        elif tag in ("ul", "ol"):
            story.append(
                convert_list(element, ordered=(tag == "ol"))
            )
            story.append(Spacer(1, 5))

        elif tag == "table":
            table = convert_table(element)

            if table:
                story.extend([table, Spacer(1, 10)])

        elif tag == "pre":
            code = element.get_text()
            story.append(
                Preformatted(code, styles["PaperCode"])
            )

        elif tag == "blockquote":
            story.append(
                Paragraph(inline_html(element), styles["PaperBody"])
            )

        elif tag == "hr":
            story.extend([
                Spacer(1, 5),
                HRFlowable(
                    width="100%",
                    color=colors.HexColor("#C9D1DC"),
                ),
                Spacer(1, 8),
            ])

    return story


def add_page_number(canvas, document):
    canvas.saveState()

    width, height = A4

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#687386"))

    canvas.drawString(
        0.75 * inch,
        0.45 * inch,
        "CAUSAL-BANK | Research Manuscript",
    )

    canvas.drawRightString(
        width - 0.75 * inch,
        0.45 * inch,
        str(document.page),
    )

    canvas.restoreState()


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Manuscript not found: {SOURCE}")

    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="CAUSAL-BANK Research Paper",
        author="CAUSAL-BANK Contributors",
    )

    # Keep temporary equation images available until PDF generation ends.
    with TemporaryDirectory(prefix="causalbank_math_") as temp_dir:
        processed_text, equations = render_equations(
            SOURCE.read_text(encoding="utf-8"),
            temp_dir,
        )

        temporary_source = Path(temp_dir) / "processed_manuscript.md"
        temporary_source.write_text(
            processed_text,
            encoding="utf-8",
        )

        document.build(
            build_story(equations, temporary_source),
            onFirstPage=add_page_number,
            onLaterPages=add_page_number,
        )

    print(f"PDF created: {OUTPUT}")
    print(f"File size: {OUTPUT.stat().st_size:,} bytes")
    print(f"Display equations rendered: {len(equations)}")


if __name__ == "__main__":
    main()
