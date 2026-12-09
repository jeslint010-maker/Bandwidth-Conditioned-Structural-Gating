"""Minimal Markdown -> DOCX converter (headings, paragraphs, bullets, numbered items, blockquotes, pipe tables, images, **bold**/*italic*/`code`)."""
import re, sys, os
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX

def add_runs(p, text, hl=False, strike=False):
    """Inline markup: **bold**, *italic*, `code`, ==yellow highlight== (new/changed text), ~~red strikethrough~~ (removed text).
    Highlight and strike may contain the other inline markup."""
    for part in re.split(r'(==.+?==|~~.+?~~|\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)', text):
        if not part: continue
        if part.startswith('=='): add_runs(p, part[2:-2], True, strike); continue
        if part.startswith('~~'): add_runs(p, part[2:-2], hl, True); continue
        if part.startswith('**'): r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith('`'): r = p.add_run(part[1:-1]); r.font.name = 'Consolas'; r.font.size = Pt(9)
        elif part.startswith('*') and len(part) > 2: r = p.add_run(part[1:-1]); r.italic = True
        else: r = p.add_run(part)
        if hl: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if strike: r.font.strike = True; r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)

def convert(md_path, out_path):
    d = docx.Document()
    st = d.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(11)
    lines = open(md_path, encoding='utf-8').read().split('\n'); i = 0
    base = os.path.dirname(md_path)
    while i < len(lines):
        l = lines[i]
        if l.startswith('|') and i + 1 < len(lines) and re.match(r'^\|[\s:\-|]+\|$', lines[i + 1].strip()):
            rows = [l]; i += 2
            while i < len(lines) and lines[i].startswith('|'): rows.append(lines[i]); i += 1
            cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows]
            n = max(len(c) for c in cells)
            t = d.add_table(rows=len(cells), cols=n); t.style = 'Table Grid'
            for ri, row in enumerate(cells):
                for ci in range(n):
                    p = t.cell(ri, ci).paragraphs[0]; add_runs(p, row[ci] if ci < len(row) else '')
                    for r in p.runs:
                        r.font.size = Pt(8.5)
                        if ri == 0: r.bold = True
            d.add_paragraph(); continue
        m = re.match(r'^(#{1,4})\s+(.*)', l)
        if m: d.add_heading(m.group(2), level=len(m.group(1))); i += 1; continue
        m = re.match(r'^!\[(.*?)\]\((.*?)\)', l)
        if m:
            pth = os.path.join(base, m.group(2))
            if os.path.exists(pth):
                d.add_picture(pth, width=Inches(6.0)); c = d.add_paragraph(); add_runs(c, m.group(1)); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1; continue
        if l.startswith('> '):
            p = d.add_paragraph(); add_runs(p, l[2:]); p.paragraph_format.left_indent = Inches(0.4)
            for r in p.runs: r.italic = True; r.font.color.rgb = RGBColor(0x33, 0x33, 0x66)
            i += 1; continue
        if re.match(r'^\s*[-*] ', l):
            p = d.add_paragraph(style='List Bullet'); add_runs(p, re.sub(r'^\s*[-*] ', '', l)); i += 1; continue
        if l.strip() == '---': i += 1; continue
        if l.strip():
            p = d.add_paragraph(); add_runs(p, l.strip())
        i += 1
    d.save(out_path)

if __name__ == '__main__':
    convert(sys.argv[1], sys.argv[2])
