#!/usr/bin/env python3
"""Build رساله_نهایی.docx from markdown and patch it for RTL.

pandoc (this version) has no +rtl markdown extension, so we build the
docx normally and then add:
  - <w:bidi/>        to every paragraph  (right-to-left paragraph direction)
  - <w:bidiVisual/> to every table       (reversed column order in Word)
Run with: uv run --no-project --with pypandoc-binary python tools/build_docx.py
"""
import re
import shutil
import sys
import zipfile

import pypandoc

MD = "رساله_نهایی.md"
DOCX = "رساله_نهایی.docx"


def patch_rtl(xml: str) -> str:
    def fix_para(m):
        p = m.group(0)
        if "<w:bidi/>" in p or "<w:bidi " in p:
            return p
        if "<w:pPr>" not in p:
            return re.sub(r"(<w:p(?: [^>]*)?>)", r"\1<w:pPr><w:bidi/></w:pPr>", p, count=1)
        style = re.search(r"<w:pStyle [^>]*/>", p)
        if style:
            return p.replace(style.group(0), style.group(0) + "<w:bidi/>", 1)
        return p.replace("<w:pPr>", "<w:pPr><w:bidi/>", 1)

    xml = re.sub(r"<w:p(?: [^>]*)?>.*?</w:p>", fix_para, xml, flags=re.S)

    def fix_tbl(m):
        t = m.group(0)
        if "bidiVisual" in t:
            return t
        style = re.search(r"<w:tblStyle [^>]*/>", t)
        if style:
            return t.replace(style.group(0), style.group(0) + "<w:bidiVisual/>", 1)
        return t.replace("<w:tblPr>", "<w:tblPr><w:bidiVisual/>", 1)

    return re.sub(r"<w:tbl>.*?</w:tbl>", fix_tbl, xml, flags=re.S)


def main() -> int:
    pypandoc.convert_file(MD, "docx", outputfile=DOCX)
    with zipfile.ZipFile(DOCX) as z:
        doc = z.read("word/document.xml").decode("utf8")
    patched = patch_rtl(doc)
    tmp = DOCX + ".tmp"
    with zipfile.ZipFile(DOCX) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                data = patched.encode("utf8")
            zout.writestr(item, data)
    shutil.move(tmp, DOCX)
    # validate
    with zipfile.ZipFile(DOCX) as z:
        assert z.testzip() is None
        from xml.etree import ElementTree
        ElementTree.fromstring(z.read("word/document.xml"))
    print(
        f"ok: bidi paragraphs={patched.count('<w:bidi/>')} "
        f"bidiVisual tables={patched.count('<w:bidiVisual/>')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
