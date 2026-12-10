"""Build a Word copy of the paper: justified text, bordered tables, Times New Roman.

    python paper/build_docx.py            (writes docs/SafeNIDS-paper-draft.docx)

Uses the pandoc binary bundled with the pypandoc_binary package. main.tex stays the
source of truth; this only produces a readable .docx draft from it.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "docs" / "SafeNIDS-paper-draft.docx"
JUSTIFY = ["BodyText", "FirstParagraph", "Abstract", "BlockText", "Bibliography"]
BORDER = ('<w:tblBorders>' + "".join(
    f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
    for s in ("top", "left", "bottom", "right", "insideH", "insideV")) + '</w:tblBorders>')


def _style_block(xml: str, style_id: str) -> tuple[int, int] | None:
    m = re.search(rf'<w:style [^>]*w:styleId="{style_id}"[^>]*>.*?</w:style>', xml, re.S)
    return (m.start(), m.end()) if m else None


def _justify(xml: str, style_id: str) -> str:
    span = _style_block(xml, style_id)
    if not span:
        return xml
    block = xml[span[0]:span[1]]
    block = re.sub(r'<w:jc w:val="[^"]*"/>', "", block)
    if "<w:pPr>" in block:
        block = block.replace("<w:pPr>", '<w:pPr><w:jc w:val="both"/>', 1)
    elif "<w:pPr/>" in block:
        block = block.replace("<w:pPr/>", '<w:pPr><w:jc w:val="both"/></w:pPr>', 1)
    else:
        block = re.sub(r"(<w:name [^>]*/>)", r'\1<w:pPr><w:jc w:val="both"/></w:pPr>', block, 1)
    return xml[:span[0]] + block + xml[span[1]:]


def _table_borders(xml: str) -> str:
    span = _style_block(xml, "Table")
    if not span:
        return xml
    block = xml[span[0]:span[1]]
    block = re.sub(r"<w:tblBorders>.*?</w:tblBorders>", "", block, flags=re.S)
    if "<w:tblPr>" in block:
        block = block.replace("<w:tblPr>", "<w:tblPr>" + BORDER, 1)
    else:
        block = block.replace("</w:style>", f"<w:tblPr>{BORDER}</w:tblPr></w:style>", 1)
    return xml[:span[0]] + block + xml[span[1]:]


def _fonts(xml: str) -> str:
    """Times New Roman everywhere except code (theme fonts would override the default)."""
    times = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
    xml = re.sub(r'<w:rFonts [^>]*Theme[^>]*/>', times, xml)
    default = re.search(r"<w:rPrDefault>\s*<w:rPr>(.*?)</w:rPr>", xml, re.S)
    if default and "w:rFonts" not in default.group(1):
        xml = re.sub(r"<w:rPrDefault>\s*<w:rPr>", "<w:rPrDefault><w:rPr>" + times, xml, count=1)
    return xml


def reference_doc(pandoc: str, dest: Path) -> Path:
    raw = subprocess.run([pandoc, "--print-default-data-file", "reference.docx"], check=True,
                         capture_output=True).stdout
    src = dest.with_suffix(".orig.docx")
    src.write_bytes(raw)
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                xml = data.decode("utf-8")
                for sid in JUSTIFY:
                    xml = _justify(xml, sid)
                xml = _table_borders(_fonts(xml))
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    return dest


def main() -> None:
    pandoc = pypandoc.get_pandoc_path()
    tex = (HERE / "main.tex").read_text(encoding="utf-8")
    title = re.search(r"\\title\{(.+?)\}\n", tex).group(1)
    names = re.search(r"\\IEEEauthorblockN\{(.+?)\}\n", tex).group(1).replace("\\ ", " ")
    affil = re.search(r"\\IEEEauthorblockA\{(.+?)\}\}", tex, re.S).group(1)
    affil = ", ".join(x.strip() for x in affil.split("\\\\"))
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ref = reference_doc(pandoc, Path(tmp) / "reference.docx")
        # pandoc drops captions and labels of page-wide table*; a normal table is the same in Word.
        body = tex.replace(r"\begin{table*}", r"\begin{table}").replace(r"\end{table*}", r"\end{table}")
        # pandoc prints \cmidrule(lr){2-4} as text; drop it (the rule is decoration only).
        body = re.sub(r"\\cmidrule(\([a-z]*\))?\{[^}]*\}", "", body)
        # IEEEkeywords is unknown to pandoc; give the line its IEEE label.
        body = body.replace("\\begin{IEEEkeywords}\n", "\\begin{IEEEkeywords}\n\\textit{Index Terms}---")
        subprocess.run([
            pandoc, "-f", "latex", "-t", "docx", "--citeproc", "--bibliography=refs.bib",
            "--csl=ieee-numeric.csl", "-M", "reference-section-title=References",
            "--resource-path=.;figures", f"--reference-doc={ref}", "--lua-filter=captions.lua",
            "-M", f"title={title}", "-M", f"author={names}", "-M", f"author={affil}",
            "-o", str(OUT)], check=True, cwd=HERE, input=body.encode("utf-8"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
