"""Dựng báo cáo Word từ kết quả thực nghiệm (mọi số liệu đọc từ report/results), cập nhật mục lục bằng Word, xuất PDF.

Chạy (từ backend/): python -m experiments.build_report [--no-word]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from .common import FIG_DIR, REPORT_DIR, log
from .docx_helpers import (Report, add_page_number_footer, clear_footer, new_document, new_section, page_border,
                           set_update_fields_on_open)
from .report_ch3 import chapter3
from .report_ch4 import chapter4
from .report_ch12 import abbreviations, acknowledgement, chapter1, chapter2, comments_page, cover, toc_pages
from .report_ch56 import chapter5, chapter6, references
from .report_fmt import load_all

DOCX_NAME = "BaoCao_DoAn_TTNT_De7_FinancialFraudDetection.docx"

META = {
    "school": "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN",
    "faculty": "",
    "advisor": "[Họ tên giảng viên]",
    "student": "Đỗ Thành Nhựt",
    "student_id": "[MSSV]",
    "class": "[Mã lớp]",
    "place_date": "TP. Hồ Chí Minh, tháng 12 năm 2026",
}


def build(out_path: Path) -> Path:
    D = load_all()
    import json
    api = REPORT_DIR / "results" / "api_demo.json"
    D["api_demo"] = json.loads(api.read_text(encoding="utf-8")) if api.exists() else None

    doc = new_document()
    R = Report(doc, FIG_DIR)

    # Phần 1: bìa (không số trang, có khung viền)
    cover(R, META)
    page_border(doc.sections[0])
    clear_footer(doc.sections[0])

    # Phần 2: phần đầu, đánh số La Mã
    sec2 = new_section(doc)
    add_page_number_footer(sec2, fmt="lowerRoman", start=1)
    _remove_border(sec2)
    comments_page(R)
    acknowledgement(R)
    toc_pages(R)
    abbreviations(R)

    # Phần 3: nội dung chính, đánh số từ 1
    sec3 = new_section(doc)
    add_page_number_footer(sec3, fmt="decimal", start=1)
    chapter1(R, D)
    chapter2(R, D)
    chapter3(R, D)
    chapter4(R, D)
    chapter5(R, D)
    chapter6(R, D)
    references(R)

    set_update_fields_on_open(doc, False)
    doc.core_properties.title = "Hệ thống phát hiện giao dịch tài chính bất thường và nghi vấn gian lận"
    doc.core_properties.subject = "Báo cáo đồ án môn Trí tuệ nhân tạo – Đề tài 7"
    doc.core_properties.author = META["student"]
    doc.save(out_path)
    log(f"Đã dựng {out_path.name}: {R.chapter} chương")
    return out_path


def _remove_border(section):
    from docx.oxml.ns import qn
    pb = section._sectPr.find(qn("w:pgBorders"))
    if pb is not None:
        section._sectPr.remove(pb)


def finalize_with_word(docx: Path) -> Path | None:
    """Mở bằng Microsoft Word để cập nhật mục lục/danh mục và xuất PDF (chỉ trên Windows có Word)."""
    if shutil.which("powershell") is None:
        return None
    pdf = docx.with_suffix(".pdf")
    script = Path(__file__).with_name("finalize_docx.ps1")
    r = subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Docx", str(docx), "-Pdf",
                        str(pdf)], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        log(f"Không cập nhật được bằng Word: {r.stderr.strip()[:300]}")
        return None
    log(f"Word: cập nhật mục lục, {r.stdout.strip()} → {pdf.name}")
    return pdf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-word", action="store_true")
    args, _ = ap.parse_known_args()
    out = build(REPORT_DIR / DOCX_NAME)
    if not args.no_word:
        finalize_with_word(out)


if __name__ == "__main__":
    main()
