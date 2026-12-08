"""PDF report for a recommendation request."""

from datetime import datetime, timedelta, timezone
from html import escape
from io import BytesIO
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


FONT = "DejaVuSans"
pdfmetrics.registerFont(TTFont(FONT, str(Path(__file__).parent / "fonts" / "DejaVuSans.ttf")))
INK = colors.HexColor("#25233a")
PURPLE = colors.HexColor("#47375c")
PALE = colors.HexColor("#f5f1f8")
MUTED = colors.HexColor("#67667a")


def build_pdf(choices: list[dict], recommendations: list[dict]) -> bytes:
    """Return a self-contained, Cyrillic-capable A4 PDF."""
    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, leftMargin=38, rightMargin=38,
        topMargin=46, bottomMargin=48, title="Кино на вечер - рекомендации",
        author="Кино на вечер",
    )
    title = ParagraphStyle("title", fontName=FONT, fontSize=24, leading=31, textColor=INK, spaceAfter=11)
    lead = ParagraphStyle("lead", fontName=FONT, fontSize=10.5, leading=16, textColor=MUTED, spaceAfter=10)
    heading = ParagraphStyle("heading", fontName=FONT, fontSize=14, leading=20, textColor=PURPLE, spaceBefore=16, spaceAfter=9)
    cell = ParagraphStyle("cell", fontName=FONT, fontSize=9, leading=13, textColor=INK)
    header = ParagraphStyle("header", fontName=FONT, fontSize=9, leading=13, textColor=colors.white)
    centered = ParagraphStyle("centered", parent=cell, alignment=TA_CENTER)
    note = ParagraphStyle("note", fontName=FONT, fontSize=9, leading=14, textColor=MUTED, spaceBefore=16)
    story = [
        Paragraph("Кино на вечер", title),
        Paragraph("Персональная подборка фильмов по вашим оценкам", lead),
        Paragraph("Сформировано: " + datetime.now(timezone(timedelta(hours=3))).strftime("%d.%m.%Y %H:%M") + " (Москва)", lead),
        Paragraph("Вы оценили", heading),
    ]

    def make_table(rows, widths):
        table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LINEBELOW", (0, 0), (-1, 0), .5, PURPLE),
        ]))
        return table

    selected_rows = [[Paragraph("№", header), Paragraph("Фильм", header), Paragraph("Оценка", header)]]
    for index, choice in enumerate(choices, 1):
        selected_rows.append([
            Paragraph(str(index), centered),
            Paragraph(escape(choice["title"]), cell),
            Paragraph(f'{choice["rating"]:g}/5', centered),
        ])
    story.extend([make_table(selected_rows, [36, 410, 73]), Paragraph("Рекомендуем посмотреть", heading)])
    if recommendations:
        result_rows = [[Paragraph("№", header), Paragraph("Фильм и жанры", header), Paragraph("Балл", header)]]
        for index, movie in enumerate(recommendations, 1):
            genres = ", ".join(movie["genres"]) or "Жанры не указаны"
            result_rows.append([
                Paragraph(str(index), centered),
                Paragraph(escape(movie["title"]) + "<br/><font color='#67667a'>" + escape(genres) + "</font>", cell),
                Paragraph(f'{movie["score"]:g}', centered),
            ])
        story.append(make_table(result_rows, [36, 410, 73]))
    else:
        story.append(Paragraph("Для этих оценок подходящие фильмы не найдены.", lead))
    story.extend([
        Spacer(1, 8),
        Paragraph("Балл используется только для порядка рекомендаций. Это не оценка фильма из пяти и не вероятность того, что он вам понравится.", note),
    ])

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#ded8e5"))
        canvas.line(38, 37, A4[0] - 38, 37)
        canvas.setFont(FONT, 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(38, 24, "Кино на вечер · данные MovieLens Small")
        canvas.drawRightString(A4[0] - 38, 24, f"Страница {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
