"""Shared fixtures and synthetic corporate Annual Report PDF generator (using ReportLab)."""

from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def create_sample_annual_report_pdf(target_path: Path, extra_filler_pages: int = 0) -> Path:
    """Create a realistic multi-page Annual Report PDF with bordered & borderless financial tables."""
    doc = SimpleDocTemplate(str(target_path), pagesize=LETTER)
    styles = getSampleStyleSheet()
    story = []

    # Page 1: Board's Report (Narrative)
    story.append(Paragraph("Board's Report", styles["Heading1"]))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Apex Industrial Corporation delivered resilient performance in FY 2023-24 despite global supply "
            "chain headwinds. Total consolidated revenue increased by 18.4% year-over-year driven by strong "
            "demand in renewable energy equipment and precision engineering exports.",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "The Board has recommended a final dividend of INR 12.50 per equity share of face value INR 10 each "
            "for the financial year ended March 31, 2024.",
            styles["Normal"],
        )
    )
    story.append(PageBreak())

    # Page 2: Consolidated Balance Sheet (Borderless financial table - classic whitespace/horizontal-rule style)
    story.append(Paragraph("Consolidated Balance Sheet", styles["Heading1"]))
    story.append(Paragraph("(Amount in INR Crores)", styles["Normal"]))
    story.append(Spacer(1, 8))

    bs_data = [
        ["Particulars", "Note", "As at March 31, 2024", "As at March 31, 2023"],
        ["ASSETS", "", "", ""],
        ["Property, Plant and Equipment", "3", "2,450.80", "2,110.40"],
        ["Intangible Assets", "4", "312.15", "295.00"],
        ["Trade Receivables", "8", "1,180.25", "990.10"],
        ["Cash and Cash Equivalents", "9", "645.50", "412.30"],
        ["Total Assets", "", "4,588.70", "3,807.80"],
        ["EQUITY AND LIABILITIES", "", "", ""],
        ["Equity Share Capital", "11", "250.00", "250.00"],
        ["Other Equity", "12", "2,610.40", "2,085.10"],
        ["Long-Term Borrowings", "14", "920.00", "810.50"],
        ["Trade Payables", "16", "808.30", "662.20"],
        ["Total Equity and Liabilities", "", "4,588.70", "3,807.80"],
    ]
    bs_table = Table(bs_data, colWidths=[230, 50, 120, 120])
    # Only horizontal line under header and total rows (borderless vertical columns!)
    bs_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 1, colors.black),
                ("LINEABOVE", (0, 6), (-1, 6), 0.75, colors.black),
                ("LINEBELOW", (0, 6), (-1, 6), 0.75, colors.black),
                ("LINEABOVE", (0, -1), (-1, -1), 0.75, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1.2, colors.black),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(bs_table)
    story.append(PageBreak())

    # Page 3: Consolidated Statement of Profit and Loss (Bordered grid table)
    story.append(Paragraph("Consolidated Statement of Profit and Loss", styles["Heading1"]))
    story.append(Paragraph("(Amount in INR Crores, except EPS)", styles["Normal"]))
    story.append(Spacer(1, 8))

    pl_data = [
        ["Particulars", "Note", "FY 2023-24", "FY 2022-23"],
        ["Revenue from Operations", "18", "5,420.60", "4,578.20"],
        ["Other Income", "19", "142.30", "110.40"],
        ["Total Income", "", "5,562.90", "4,688.60"],
        ["Cost of Materials Consumed", "20", "2,890.15", "2,495.00"],
        ["Employee Benefits Expense", "21", "680.50", "610.20"],
        ["Finance Costs", "22", "84.20", "92.10"],
        ["Depreciation and Amortization", "23", "195.40", "178.90"],
        ["Profit Before Tax", "", "985.40", "764.80"],
        ["Tax Expense", "24", "246.35", "191.20"],
        ["Profit After Tax (PAT)", "", "739.05", "573.60"],
        ["Basic Earnings Per Share (INR)", "25", "29.56", "22.94"],
    ]
    pl_table = Table(pl_data, colWidths=[230, 50, 120, 120])
    pl_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(pl_table)
    story.append(PageBreak())

    # Page 4: Pure whitespace-aligned Cash Flow Summary (zero lines/borders -> tests layout_grid)
    story.append(Paragraph("Consolidated Cash Flow Summary", styles["Heading1"]))
    story.append(Paragraph("(Amount in INR Crores)", styles["Normal"]))
    story.append(Spacer(1, 8))

    cf_data = [
        ["Cash Flow Component", "FY 2023-24", "FY 2022-23"],
        ["Net Cash from Operating Activities", "892.40", "705.10"],
        ["Net Cash used in Investing Activities", "(410.20)", "(365.80)"],
        ["Net Cash used in Financing Activities", "(249.00)", "(212.50)"],
        ["Net Increase in Cash and Equivalents", "233.20", "126.80"],
    ]
    cf_table = Table(cf_data, colWidths=[260, 120, 120])
    cf_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(cf_table)

    # Optional filler pages to verify scaling on large 100+ page reports
    for i in range(extra_filler_pages):
        story.append(PageBreak())
        story.append(Paragraph(f"Note {30 + i}: Operational Segment Disclosure {i + 1}", styles["Heading2"]))
        story.append(
            Paragraph(
                f"Segment disclosure narrative for facility {i + 1}. Capital expenditure during the period "
                f"remained disciplined with capacity utilization averaging {75 + (i % 15)}%.",
                styles["Normal"],
            )
        )

    doc.build(story)
    return target_path
