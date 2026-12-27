"""Sign throwaway PDFs locally. No network, permanent certificates or private key files."""

import datetime as dt
import io
import shutil

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from PIL import Image, ImageDraw, ImageFont
from pyhanko.pdf_utils.incremental_writer import IncrementalPdfFileWriter
from pyhanko.sign import signers
from reportlab.pdfgen.canvas import Canvas
from tracengine.documents import analyze
from tracengine.pdf_checks import signature_checks


@pytest.fixture(scope="module")
def signed(tmp_path_factory):
    folder = tmp_path_factory.mktemp("signing")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Tracengine test signer")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(
            x509.KeyUsage(True, True, False, False, False, False, False, None, None), critical=True
        )
        .sign(key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    root = folder / "test.pem"
    secret = folder / "key.pem"
    root.write_bytes(cert.public_bytes(pem))
    secret.write_bytes(
        key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    signer = signers.SimpleSigner.load(str(secret), str(root))
    secret.unlink()
    plain = io.BytesIO()
    c = Canvas(plain, pageCompression=0)
    c.drawString(100, 400, "Total 5588")
    c.save()
    result = signers.sign_pdf(
        IncrementalPdfFileWriter(plain),
        signers.PdfSignatureMetadata(field_name="Approval"),
        signer=signer,
    )
    return result.getvalue(), str(root)


def test_offline_verification(signed, monkeypatch):
    data, root = signed
    monkeypatch.delenv("TRACENGINE_PDF_ROOTS", raising=False)
    assert "trust not established" in str(analyze("signed.pdf", data)["findings"])
    monkeypatch.setenv("TRACENGINE_PDF_ROOTS", root)
    assert "Verified against configured roots" in str(signature_checks(data, 1))
    assert b"5588" in data
    invalid = data.replace(b"Total 5588", b"Total 9999")
    assert "failed integrity" in str(signature_checks(invalid, 1))


def test_unsupported_signature_fails_closed():
    assert "Could not parse" in str(signature_checks(b"broken", 1))
    assert "Inconclusive" in str(signature_checks(b"", 9))


def scan(text):
    image = Image.new("RGB", (1024, 300), "white")
    ImageDraw.Draw(image).text((60, 80), text, font=ImageFont.load_default(size=68), fill="black")
    buf = io.BytesIO()
    image.save(buf, "PDF", resolution=150)
    return buf.getvalue()


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="English OCR requires local Tesseract"
)
def test_scan_text_and_comparison():
    result = analyze("new.pdf", scan("INVOICE 7300"), ("old.pdf", scan("INVOICE 1200")))
    assert "recovered text on 1" in str(result["findings"])
    assert "1200 → 7300" in str(result["rows"])


def test_missing_ocr(monkeypatch):
    monkeypatch.setattr("tracengine.pdf_checks.shutil.which", lambda _: None)
    result = analyze("a.pdf", scan("INVOICE 7300"), ("draft.txt", b"INVOICE 1200"))
    assert "Install Tesseract" in str(result["findings"])
    assert result["word_changes"] is None


def upload(data):
    from fastapi.testclient import TestClient
    from tracengine.main import app

    response = TestClient(app, headers={"X-Tracengine": "1"}).post(
        "/api/scans", data={"kind": "document"}, files={"file": ("test.pdf", data)}
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_signature_in_worker(signed, monkeypatch):
    data, root = signed
    monkeypatch.setenv("TRACENGINE_PDF_ROOTS", root)
    assert "Verified against configured roots" in str(upload(data)["findings"])


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="English OCR requires local Tesseract"
)
def test_ocr_preview_in_worker():
    result = upload(scan("INVOICE 7300"))
    assert result["ocr_preview"][0][0] == "Page 1"
    assert "INVOICE 7300" in result["ocr_preview"][0][1]


def test_later_page_revision_is_distinct_from_a_broken_digest(signed, monkeypatch):
    from pyhanko.pdf_utils import generic

    data, root = signed
    monkeypatch.setenv("TRACENGINE_PDF_ROOTS", root)
    writer = IncrementalPdfFileWriter(io.BytesIO(data))
    annotation = writer.add_object(
        generic.StreamObject(stream_data=b"q 1 0 0 rg 30 30 50 50 re f Q")
    )
    writer.add_stream_to_page(0, annotation)
    updated = io.BytesIO()
    writer.write(updated)
    findings = dict(signature_checks(updated.getvalue(), 1))
    message = findings["Signature 1"]
    assert "Signed bytes intact" in message
    assert "entire revision" in message
    assert "Verified against" not in message


def test_page_budget_withholds_incomplete_word_diff(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("tracengine.pdf_checks.shutil.which", lambda _: "tesseract")
    monkeypatch.setattr(
        "tracengine.pdf_checks.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout=b"Test"),
    )
    blank = Image.new("RGB", (256, 256), "white")
    buf = io.BytesIO()
    blank.save(buf, "PDF", save_all=True, append_images=[blank.copy() for _ in range(6)])
    report = analyze("long.pdf", buf.getvalue(), ("old.txt", b"Test"))
    assert len(report["ocr_preview"]) == 6
    assert "OCR work limit reached" in str(report["findings"])
    assert report["word_changes"] is None
