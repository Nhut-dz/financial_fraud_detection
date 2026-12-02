"""Tiện ích dựng báo cáo Word bằng python-docx: định dạng đồ án, công thức OMML, hình/bảng có chú thích, mục lục."""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
BODY_PT = 13
TEXT_WIDTH_CM = 16.0  # A4 21cm - lề trái 3cm - lề phải 2cm
FIG_STYLE, TAB_STYLE = "FigCaption", "TabCaption"


# ======================================================================= tài liệu & style
def _set_font(style_or_run, name=FONT, size=None, bold=None, italic=None, color=None):
    f = style_or_run.font
    f.name = name
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = RGBColor.from_string(color)
    el = style_or_run.element if hasattr(style_or_run, "element") else style_or_run._element
    rpr = el.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]


def new_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(2), Cm(2)
    sec.left_margin, sec.right_margin = Cm(3), Cm(2)
    sec.header_distance, sec.footer_distance = Cm(1.2), Cm(1.2)

    st = doc.styles
    normal = st["Normal"]
    _set_font(normal, size=BODY_PT)
    pf = normal.paragraph_format
    pf.line_spacing = 1.3
    pf.space_after = Pt(6)
    pf.space_before = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size, align, before, after, italic in [("Heading 1", 16, WD_ALIGN_PARAGRAPH.CENTER, 0, 18, False),
                                                    ("Heading 2", 14, WD_ALIGN_PARAGRAPH.LEFT, 12, 6, False),
                                                    ("Heading 3", 13, WD_ALIGN_PARAGRAPH.LEFT, 8, 4, True)]:
        h = st[name]
        _set_font(h, size=size, bold=True, italic=italic, color="000000")
        h.paragraph_format.alignment = align
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.line_spacing = 1.2
        h.paragraph_format.first_line_indent = Cm(0)
    st["Heading 1"].paragraph_format.page_break_before = True
    fh = st.add_style("FrontHeading", WD_STYLE_TYPE.PARAGRAPH)
    fh.base_style = normal
    _set_font(fh, size=16, bold=True)
    fh.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fh.paragraph_format.page_break_before = True
    fh.paragraph_format.space_after = Pt(18)
    fh.paragraph_format.first_line_indent = Cm(0)
    fh.paragraph_format.keep_with_next = True

    for name, keep_next in ((FIG_STYLE, False), (TAB_STYLE, True)):
        s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        s.base_style = normal
        _set_font(s, size=12, italic=True)
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        s.paragraph_format.space_before = Pt(3)
        s.paragraph_format.space_after = Pt(9)
        s.paragraph_format.keep_with_next = keep_next
        s.paragraph_format.first_line_indent = Cm(0)

    code = st.add_style("CodeBlock", WD_STYLE_TYPE.PARAGRAPH)
    code.base_style = normal
    _set_font(code, name="Consolas", size=8)
    code.paragraph_format.line_spacing = 1.0
    code.paragraph_format.space_after = Pt(0)
    code.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    code.paragraph_format.first_line_indent = Cm(0)

    for name in ("List Bullet", "List Number", "List Bullet 2"):
        s = st[name]
        _set_font(s, size=BODY_PT)
        s.paragraph_format.space_after = Pt(3)
        s.paragraph_format.line_spacing = 1.3

    for i in (1, 2, 3):
        try:
            t = st[f"TOC {i}"]
        except KeyError:
            t = st.add_style(f"TOC {i}", WD_STYLE_TYPE.PARAGRAPH)
        t.base_style = normal
        _set_font(t, size=13, bold=(i == 1))
        t.paragraph_format.left_indent = Cm(0.6 * (i - 1))
        t.paragraph_format.space_after = Pt(2)
        t.paragraph_format.first_line_indent = Cm(0)
    try:
        tof = st["Table of Figures"]
    except KeyError:
        tof = st.add_style("Table of Figures", WD_STYLE_TYPE.PARAGRAPH)
    tof.base_style = normal
    _set_font(tof, size=12)
    tof.paragraph_format.space_after = Pt(2)
    return doc


# ======================================================================= đoạn văn
class Report:
    def __init__(self, doc: Document, fig_dir: Path):
        self.doc = doc
        self.fig_dir = fig_dir
        self.chapter = 0
        self.fig_n = self.tab_n = self.eq_n = 0
        self.fig_labels: dict[str, str] = {}
        self.tab_labels: dict[str, str] = {}
        self.eq_labels: dict[str, str] = {}

    # ---------------------------------------------------------------- tiêu đề
    def chapter_heading(self, title: str):
        self.chapter += 1
        self.fig_n = self.tab_n = self.eq_n = 0
        p = self.doc.add_heading(f"CHƯƠNG {self.chapter}. {title.upper()}", level=1)
        return p

    def unnumbered_heading(self, title: str, toc: bool = True):
        """Tiêu đề không đánh số chương. toc=False: dùng style FrontHeading (không vào mục lục)."""
        if toc:
            return self.doc.add_heading(title.upper(), level=1)
        p = self.doc.add_paragraph(title.upper(), style="FrontHeading")
        return p

    def h2(self, title: str):
        return self.doc.add_heading(title, level=2)

    def h3(self, title: str):
        return self.doc.add_heading(title, level=3)

    # ---------------------------------------------------------------- văn bản
    def para(self, text: str = "", indent: bool = True, align=None, bold=False, italic=False, size=None,
             space_after=None, keep_next=False):
        p = self.doc.add_paragraph()
        if indent:
            p.paragraph_format.first_line_indent = Cm(1)
        if align is not None:
            p.alignment = align
        if space_after is not None:
            p.paragraph_format.space_after = Pt(space_after)
        if keep_next:
            p.paragraph_format.keep_with_next = True
        self.rich(p, text, bold=bold, italic=italic, size=size)
        return p

    @staticmethod
    def rich(p, text: str, bold=False, italic=False, size=None):
        """Định dạng nội tuyến đơn giản: **đậm**, *nghiêng*, `mã`."""
        import re

        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                r = p.add_run(tok[2:-2])
                r.bold = True
            elif tok.startswith("*") and len(tok) > 1:
                r = p.add_run(tok[1:-1])
                r.italic = True
            elif tok.startswith("`"):
                r = p.add_run(tok[1:-1])
                _set_font(r, name="Consolas", size=(size or BODY_PT) - 2)
                continue
            else:
                r = p.add_run(tok)
            if bold:
                r.bold = True
            if italic:
                r.italic = True
            if size:
                r.font.size = Pt(size)
        return p

    def bullets(self, items: list[str], style="List Bullet"):
        for it in items:
            p = self.doc.add_paragraph(style=style)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            self.rich(p, it)

    def numbered(self, items: list[str]):
        for i, it in enumerate(items, 1):
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            p.paragraph_format.space_after = Pt(3)
            self.rich(p, f"{i}. {it}" if not it.startswith("(") else it)

    def code(self, text: str):
        lines = text.strip("\n").split("\n")
        for i, line in enumerate(lines):
            p = self.doc.add_paragraph(style="CodeBlock")
            p.add_run(line if line else " ")
            ppr = p._p.get_or_add_pPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), "F2F2F2")
            ppr.append(shd)
            p.paragraph_format.left_indent = Cm(0.3)
            if i == len(lines) - 1:
                p.paragraph_format.space_after = Pt(8)
            else:
                p.paragraph_format.keep_with_next = len(lines) < 25

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------------------------------------------------------- hình
    def figure(self, filename: str, caption: str, width_cm: float = TEXT_WIDTH_CM, key: str | None = None,
               source: str | None = None) -> str:
        self.fig_n += 1
        label = f"{self.chapter}.{self.fig_n}"
        path = self.fig_dir / filename if not Path(filename).is_absolute() else Path(filename)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        c = self.doc.add_paragraph(style=FIG_STYLE)
        r = c.add_run(f"Hình {label}. ")
        r.bold = True
        r.italic = False
        c.add_run(caption)
        if source:
            c.add_run(f" (Nguồn: {source})").italic = True
        if key:
            self.fig_labels[key] = label
        return label

    # ---------------------------------------------------------------- bảng
    def table(self, headers: list[str], rows: list[list], caption: str, widths_cm: list[float] | None = None,
              key: str | None = None, font_size: float = 11, align: list[str] | None = None,
              header_fill="D9E2F3", bold_first_col=False, highlight_rows: set[int] | None = None) -> str:
        self.tab_n += 1
        label = f"{self.chapter}.{self.tab_n}"
        c = self.doc.add_paragraph(style=TAB_STYLE)
        r = c.add_run(f"Bảng {label}. ")
        r.bold = True
        r.italic = False
        c.add_run(caption)
        n = len(headers)
        widths_cm = widths_cm or [TEXT_WIDTH_CM / n] * n
        align = align or ["l"] * n
        t = self.doc.add_table(rows=1 + len(rows), cols=n)
        t.style = self.doc.styles["Table Grid"]
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        amap = {"l": WD_ALIGN_PARAGRAPH.LEFT, "c": WD_ALIGN_PARAGRAPH.CENTER, "r": WD_ALIGN_PARAGRAPH.RIGHT}
        for ri, values in enumerate([headers] + rows):
            row = t.rows[ri]
            if ri == 0:
                trpr = row._tr.get_or_add_trPr()
                th = OxmlElement("w:tblHeader")
                th.set(qn("w:val"), "true")
                trpr.append(th)
            cant = OxmlElement("w:cantSplit")
            row._tr.get_or_add_trPr().append(cant)
            for ci, v in enumerate(values):
                cell = row.cells[ci]
                cell.width = Cm(widths_cm[ci])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p = cell.paragraphs[0]
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.line_spacing = 1.1
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ri == 0 else amap[align[ci]]
                self.rich(p, str(v), bold=(ri == 0 or (bold_first_col and ci == 0)), size=font_size)
                fill = header_fill if ri == 0 else ("FFF2CC" if highlight_rows and (ri - 1) in highlight_rows else None)
                if fill:
                    tcpr = cell._tc.get_or_add_tcPr()
                    shd = OxmlElement("w:shd")
                    shd.set(qn("w:val"), "clear")
                    shd.set(qn("w:color"), "auto")
                    shd.set(qn("w:fill"), fill)
                    tcpr.append(shd)
        # độ rộng cột ở cấp bảng (Word & LibreOffice đọc tblGrid)
        grid = t._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(w / 2.54 * 1440)))
        after = self.doc.add_paragraph()
        after.paragraph_format.space_after = Pt(4)
        after.paragraph_format.line_spacing = 0.8
        if key:
            self.tab_labels[key] = label
        return label

    # ---------------------------------------------------------------- công thức
    def equation(self, omml: str, numbered: bool = True, key: str | None = None) -> str:
        """Công thức dạng display, căn giữa; số thứ tự (chương.n) căn phải. Dùng bảng 3 cột không viền."""
        label = ""
        if numbered:
            self.eq_n += 1
            label = f"{self.chapter}.{self.eq_n}"
            if key:
                self.eq_labels[key] = label
        widths = [1.6, TEXT_WIDTH_CM - 3.2, 1.6]
        tb = self.doc.add_table(rows=1, cols=3)
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb.autofit = False
        for gc, w in zip(tb._tbl.tblGrid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w / 2.54 * 1440)))
        cells = tb.rows[0].cells
        for c, w in zip(cells, widths):
            c.width = Cm(w)
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pp = c.paragraphs[0]
            pp.paragraph_format.first_line_indent = Cm(0)
            pp.paragraph_format.space_after = Pt(2)
            pp.paragraph_format.space_before = Pt(2)
        mid = cells[1].paragraphs[0]
        mid.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mid._p.append(parse_xml(f'<m:oMathPara {nsdecls("m", "w")}><m:oMathParaPr><m:jc m:val="center"/>'
                                f'</m:oMathParaPr><m:oMath>{omml}</m:oMath></m:oMathPara>'))
        if numbered:
            rp = cells[2].paragraphs[0]
            rp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            rp.add_run(f"({label})")
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.line_spacing = 0.6
        return label

    # ---------------------------------------------------------------- trường (field)
    def field(self, instr: str, placeholder: str = "Nhấn chuột phải → Update Field (F9) để cập nhật."):
        p = self.doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        _add_field(p, instr, placeholder)
        return p


def _add_field(p, instr: str, placeholder: str = ""):
    def fld(t):
        r = OxmlElement("w:r")
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), t)
        r.append(fc)
        return r

    p._p.append(fld("begin"))
    r = OxmlElement("w:r")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r.append(it)
    p._p.append(r)
    p._p.append(fld("separate"))
    run = p.add_run(placeholder)
    run.italic = True
    p._p.append(fld("end"))


def add_page_number_footer(section, fmt: str = "decimal", start: int | None = 1):
    section.footer.is_linked_to_previous = False
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    _add_field(p, "PAGE", "1")
    for r in p.runs:
        _set_font(r, size=12)
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))


def clear_footer(section):
    section.footer.is_linked_to_previous = False
    for p in section.footer.paragraphs:
        for r in list(p.runs):
            r._r.getparent().remove(r._r)


def new_section(doc):
    return doc.add_section(WD_SECTION.NEW_PAGE)


def set_update_fields_on_open(doc, value=True):
    settings = doc.settings.element
    el = settings.find(qn("w:updateFields"))
    if el is None:
        el = OxmlElement("w:updateFields")
        settings.append(el)
    el.set(qn("w:val"), "true" if value else "false")


def page_border(section):
    """Khung viền trang bìa (đôi)."""
    sectPr = section._sectPr
    pb = OxmlElement("w:pgBorders")
    pb.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "thinThickSmallGap")
        b.set(qn("w:sz"), "24")
        b.set(qn("w:space"), "24")
        b.set(qn("w:color"), "1F3864")
        pb.append(b)
    sectPr.append(pb)


# ======================================================================= OMML (công thức Word)
def _x(s: str) -> str:
    return escape(s)


def r(text: str, plain: bool = False) -> str:
    """Một đoạn ký hiệu; plain=True cho chữ thường (không nghiêng) như tên hàm, chữ tiếng Việt."""
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return (f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
            f'<m:t xml:space="preserve">{_x(text)}</m:t></m:r>')


def t(text: str) -> str:
    """Chữ thường trong công thức (không nghiêng)."""
    return r(text, plain=True)


def f(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def sub(base: str, s: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{s}</m:sub></m:sSub>"


def sup(base: str, s: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{s}</m:sup></m:sSup>"


def subsup(base: str, lo: str, hi: str) -> str:
    return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{lo}</m:sub><m:sup>{hi}</m:sup></m:sSubSup>"


def nary(lo: str, hi: str, body: str, ch: str = "∑") -> str:
    hide = '<m:supHide m:val="1"/>' if not hi else ""
    return (f'<m:nary><m:naryPr><m:chr m:val="{ch}"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
            f"<m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>")


def d(content: str, left: str = "(", right: str = ")") -> str:
    return (f'<m:d><m:dPr><m:begChr m:val="{_x(left)}"/><m:endChr m:val="{_x(right)}"/></m:dPr>'
            f"<m:e>{content}</m:e></m:d>")


def rad(content: str) -> str:
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{content}</m:e></m:rad>'


def hat(content: str) -> str:
    return f'<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>{content}</m:e></m:acc>'


def func(name: str, arg: str) -> str:
    return f"<m:func><m:fName>{t(name)}</m:fName><m:e>{arg}</m:e></m:func>"
