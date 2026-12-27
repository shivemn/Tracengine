"""Read bounded PDF renders, DOCX body text and UTF-8 drafts. No active content."""

import hashlib
import re
from difflib import SequenceMatcher
from pathlib import PurePosixPath

import pypdfium2 as pdf
from defusedxml import ElementTree

from .core import MIB, archive, clean, report, require, utf8
from .pdf_checks import OCR, signature_checks

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_TEXT = 500_000


def pdf_pages(blob, ocr_preview=None):
    require(blob.startswith(b"%PDF-"), "Missing PDF header.")
    doc = pdf.PdfDocument(blob)
    pages = []
    ocr = OCR()
    count = 0
    try:
        require(0 < len(doc) <= 50, "Use a PDF with 1–50 pages.")
        meta = doc.get_metadata_dict()
        signatures = pdf.raw.FPDF_GetSignatureCount(doc)
        for page in doc:
            w, h = page.get_size()
            require(1 <= min(w, h) <= max(w, h) <= 20000, "Unsupported page dimensions.")
            layer = page.get_textpage()
            count += layer.count_chars()
            require(count <= MAX_TEXT, "PDF has too much text.")
            text = layer.get_text_bounded()
            layer.close()
            if not text.strip():
                text = ocr.read(page, len(pages) + 1)
                count += len(text)
                require(count <= MAX_TEXT, "PDF has too much text.")
            bitmap = page.render(scale=min(2, 960 / max(w, h)), draw_annots=True)
            digest = hashlib.sha256(bitmap.to_numpy().tobytes()).hexdigest()
            pages.append((text, (w, h, digest)))
            bitmap.close()
            page.close()
        facts = [
            ["PDF producer", clean(meta.get("Producer", "")) or "Not recorded"],
            ["Text coverage", ocr.summary()],
            *signature_checks(blob, signatures),
        ]
        if ocr_preview is not None:
            for index in ocr.recovered:
                ocr_preview.append([f"Page {index}", pages[index - 1][0][:6000]])
        return pages, facts
    finally:
        doc.close()


def docx_body(blob):
    with archive(blob) as z:
        require(
            "[Content_Types].xml" in z.namelist()
            and "word/document.xml" in z.namelist()
            and not any(k.lower().endswith("vbaproject.bin") for k in z.namelist()),
            "Expected a macro-free DOCX.",
        )
        require(z.getinfo("word/document.xml").file_size <= 6 * MIB, "DOCX body too large.")
        node = ElementTree.fromstring(z.read("word/document.xml"), forbid_dtd=True)
        require(node.tag == W + "document", "Unsupported DOCX body.")
        added = sum(1 for _ in node.iter(W + "ins"))
        removed = sum(1 for _ in node.iter(W + "del"))
        text = "\n".join(
            "".join(t.text or "" for t in para.iter(W + "t")) for para in node.iter(W + "p")
        )
        return [(text, None)], [
            [
                "Tracked revisions",
                f"{added} insertion and {removed} deletion elements in the main document. Accepted or untracked changes may be absent.",
            ]
        ]


def parse(name, data, ocr_preview=None):
    ext = PurePosixPath(name).suffix.lower()
    require(ext in (".pdf", ".docx", ".md", ".txt"), "Use PDF, DOCX, TXT or MD.")
    if ext == ".pdf":
        return pdf_pages(data, ocr_preview)
    if ext == ".docx":
        return docx_body(data)
    return [(utf8(data), None)], []


def textof(pages):
    text = "\n".join(s for s, _ in pages)
    require(len(text) <= MAX_TEXT, "Document exceeds the text limit.")
    return text


def analyze(name, data, reference=None):
    preview = []
    pages, facts = parse(name, data, preview)
    text = textof(pages)
    words = text.split()
    ispdf = bool(pages[0][1])
    r = report(
        "document",
        "Document inspected",
        "Review available revision clues and compare a second draft for changes.",
    )
    r["metrics"] = [
        ["Format", PurePosixPath(name).suffix[1:].upper()],
        ["Words", f"{len(words):,}"],
        ["Pages" if ispdf else "Characters", str(len(pages) if ispdf else len(text))],
    ]
    r["findings"] = facts
    r["ocr_preview"] = preview
    r["limits"] = [
        "Writing style cannot establish AI authorship. Text comparison ignores whitespace and excludes embedded files, DOCX headers, comments and formatting."
    ]
    if not text.strip():
        r["findings"].append(
            [
                "No text extracted",
                "Text assessment unavailable. PDF page rendering may still be compared.",
            ]
        )
    if reference:
        old, old_facts = parse(*reference)
        for label, message in old_facts:
            if label.startswith(("Text coverage", "Signature", "PDF signatures")):
                r["findings"].append(["Reference · " + label, message])
        before = textof(old).split()
        require(len(words) + len(before) <= 100000, "Comparison exceeds 100,000 words.")
        if ispdf and old[0][1]:
            diff = SequenceMatcher(None, [d for _, d in old], [d for _, d in pages], autojunk=False)
            for tag, i, j, k, last in diff.get_opcodes():
                if tag != "equal":

                    def span(start, end):
                        return (
                            "—"
                            if start == end
                            else str(end)
                            if start + 1 == end
                            else f"{start + 1}–{end}"
                        )

                    r["rows"].append(
                        [
                            "Page "
                            + {"replace": "change", "insert": "addition", "delete": "removal"}[tag],
                            f"Reference {span(i, j)} → submitted {span(k, last)}",
                        ]
                    )
            r["findings"].append(
                [
                    "PDF page comparison",
                    f"{len(r['rows'])} changed page groups by rendered appearance and size. Previews up to 960 px can miss fine detail.",
                ]
            )
        added = removed = 0
        if words and before and all(t.strip() for t, _ in pages + old):
            for tag, i, j, k, last in SequenceMatcher(None, before, words).get_opcodes():
                if tag == "equal":
                    continue
                removed += j - i
                added += last - k
                if len(r["rows"]) < 50:

                    def sample(seq, start, end):
                        return clean(" ".join(seq[start : min(end, start + 12)]), 90) or "—"

                    r["rows"].append(
                        [f"Word {k + 1}", sample(before, i, j) + " → " + sample(words, k, last)]
                    )
            r["findings"].insert(
                0,
                [
                    "Word comparison",
                    f"{added:,} added and {removed:,} removed from the reference. Excerpts show up to 50 groups.",
                ],
            )
        else:
            r["findings"].append(
                [
                    "Word comparison unavailable",
                    "Some pages have no readable text. Word counts for changes are withheld.",
                ]
            )
        r["title"] = "Document comparison"
        r["summary"] = (
            "Review the differences below."
            if r["rows"]
            else "No differences reported by the available checks. Review coverage before drawing conclusions."
        )
        r["word_changes"] = (
            {"added": added, "removed": removed}
            if words and before and all(t.strip() for t, _ in pages + old)
            else None
        )
    else:
        r["findings"].append(
            [
                "Numeric tokens",
                f"{sum(bool(re.search(r'\d', s)) for s in words)} words contain digits. Compare against an earlier copy to inspect changes.",
            ]
        )
    return r
