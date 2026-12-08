"""Typesetting helpers for the three-page report."""

from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, Paragraph, Table, TableStyle

INK = colors.HexColor('#192333')
BLUE = colors.HexColor('#183b55')
MUTED = colors.HexColor('#4c5965')

body = ParagraphStyle('body', fontName='Times-Roman', fontSize=11.5, leading=14.7,
                      spaceAfter=7, textColor=INK)
heading = ParagraphStyle('heading', parent=body, fontName='Helvetica-Bold', fontSize=12,
                         leading=15, textColor=BLUE, spaceBefore=11, spaceAfter=6,
                         keepWithNext=True)
title = ParagraphStyle('title', parent=heading, fontSize=22, leading=26,
                       spaceBefore=4, spaceAfter=12)
small = ParagraphStyle('small', parent=body, fontName='Helvetica', fontSize=9,
                       leading=12.5, textColor=MUTED)
label = ParagraphStyle('label', parent=small, fontName='Helvetica-Bold',
                       textColor=BLUE, keepWithNext=True, spaceBefore=6)
cell = ParagraphStyle('cell', parent=small, fontSize=8.5, leading=10, spaceAfter=0,
                      alignment=TA_CENTER, textColor=INK)

def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor('#cbd4dc'))
    canvas.line(54, 45, 558, 45)
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(54, 32, 'CSDS 375/475  |  Final Project Report')
    canvas.drawRightString(558, 32, str(doc.page))


def table(head, rows, widths):
    data = [[Paragraph(f'<b>{value}</b>', cell) for value in head],
            *[[Paragraph(str(value), cell) for value in row] for row in rows]]
    block = Table(data, colWidths=widths, hAlign='LEFT', repeatRows=1)
    block.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e4edf4')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f4f7f9')]),
        ('LINEBELOW', (0, 0), (-1, 0), 0.6, colors.HexColor('#afbdc9')),
        ('LINEBELOW', (0, -1), (-1, -1), 0.6, colors.HexColor('#afbdc9')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    return block


def sample_excerpt(image_path):
    with PILImage.open(image_path) as image:
        excerpt = image.crop((29, 26, 643, 570))
        buffer = BytesIO()
        excerpt.save(buffer, format='PNG')
    buffer.seek(0)
    return Image(buffer, width=229, height=203)
