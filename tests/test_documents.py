import io
from zipfile import ZipFile

from reportlab.pdfgen.canvas import Canvas
from tracengine.documents import analyze


def make_pdf(*pages):
    out = io.BytesIO()
    c = Canvas(out)
    for s in pages:
        c.drawString(100, 600, s)
        c.showPage()
    c.save()
    return out.getvalue()


def test_digit_change_and_extra_page():
    r = analyze("a.pdf", make_pdf("Amount 99", "Appendix"), ("b.pdf", make_pdf("Amount 98")))
    assert r["word_changes"] == dict(added=2, removed=1)
    assert "98 → 99" in str(r["rows"]) and "Page change" in str(r["rows"])


def test_matching_pdf_pages_after_insertion():
    r = analyze("a.pdf", make_pdf("New", "Same"), ("b.pdf", make_pdf("Same")))
    assert r["rows"][0] == ["Page addition", "Reference — → submitted 1"]


def test_no_text():
    r = analyze("a.pdf", make_pdf(""), ("b.txt", b"text"))
    assert r["word_changes"] is None


def test_docx_tracking():
    f = io.BytesIO()
    with ZipFile(f, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:ins><w:r><w:t>Hello</w:t></w:r></w:ins></w:p></w:document>',
        )
    r = analyze("a.docx", f.getvalue(), ("b.md", b"Hi"))
    assert "1 insertion" in str(r["findings"]) and "Hi → Hello" in str(r["rows"])
