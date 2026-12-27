"""Bounded local OCR and offline signature validation on original PDF bytes."""

import io
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field


@dataclass
class OCR:
    executable: str | None = field(default_factory=lambda: shutil.which("tesseract"))
    remaining: float = 8.0
    attempted: int = 0
    recovered: list[int] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)

    def read(self, page, index):
        if self.executable and self.remaining > 0.2 and self.attempted < 6:
            start = time.monotonic()
            self.attempted += 1
            try:
                bitmap = page.render(scale=min(4, 2200 / max(page.get_size())), grayscale=True)
                try:
                    buffer = io.BytesIO()
                    bitmap.to_pil().save(buffer, format="PNG")
                finally:
                    bitmap.close()
                result = subprocess.run(
                    [self.executable, "stdin", "stdout", "-l", "eng", "--psm", "6"],
                    input=buffer.getvalue(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=min(3.5, self.remaining),
                    env={**os.environ, "OMP_THREAD_LIMIT": "1"},
                    check=True,
                )
                value = result.stdout.decode("utf-8", errors="replace").strip()
                if value:
                    self.recovered.append(index)
                    return value
            except (OSError, subprocess.SubprocessError):
                pass
            finally:
                self.remaining -= time.monotonic() - start
        self.missing.append(index)
        return ""

    def summary(self):
        if not self.recovered and not self.missing:
            return "Every page had a text layer. OCR was unnecessary."
        info = f"English OCR recovered text on {len(self.recovered)} pages."
        if self.recovered:
            info += (
                " Check OCR on pages "
                + ", ".join(map(str, self.recovered))
                + " against the originals."
            )
        if self.missing:
            info += " No readable text on pages " + ", ".join(map(str, self.missing)) + "."
            if not self.executable:
                info += " Install Tesseract and English language data to enable OCR."
            elif self.attempted < len(self.missing) + len(self.recovered):
                info += " OCR work limit reached."
        return info


def signature_checks(blob, count):
    """Never infer signer trust from a matching digest or an embedded certificate."""
    if count == 0:
        return [["PDF signatures", "No signature objects detected."]]
    if not 1 <= count <= 8:
        return [["PDF signatures", "Inconclusive. Signature count unavailable or over eight."]]
    try:
        from pyhanko.keys import load_certs_from_pemder
        from pyhanko.pdf_utils.reader import PdfFileReader
        from pyhanko.sign.validation import validate_pdf_signature
        from pyhanko_certvalidator import ValidationContext

        path = os.environ.get("TRACENGINE_PDF_ROOTS")
        roots = list(load_certs_from_pemder([path])) if path else []
        reader = PdfFileReader(io.BytesIO(blob), strict=True)
        signatures = reader.embedded_regular_signatures
        if len(signatures) > 8:
            return [["PDF signatures", "Inconclusive. Too many signatures."]]
    except Exception:
        return [
            [
                "PDF signatures",
                f"{count} detected. Could not parse signatures or configured trust roots.",
            ]
        ]
    result = [
        [
            "PDF signatures",
            f"{len(signatures)} regular signatures among {count} signature objects. "
            + ("Operator trust roots supplied. " if roots else "No trusted roots configured. ")
            + "Offline check. No live revocation lookup.",
        ]
    ]
    if count != len(signatures):
        result.append(
            [
                "Signature coverage",
                "Counts differ. Some objects, including possible timestamps, were not checked.",
            ]
        )
    for index, sig in enumerate(signatures, 1):
        try:
            vc = ValidationContext(
                trust_roots=roots, allow_fetching=False, revocation_mode="soft-fail"
            )
            status = validate_pdf_signature(
                sig, signer_validation_context=vc, ts_validation_context=vc
            )
            coverage = status.coverage.name if status.coverage else "UNCLEAR"
            if not status.intact or not status.valid:
                msg = "Signature or signed content failed integrity checks."
            elif coverage not in ("ENTIRE_FILE", "ENTIRE_REVISION"):
                msg = "Inconclusive. Signature does not cover a complete revision."
            elif status.docmdp_ok is False:
                msg = "Signed bytes intact. Later changes fail the document modification policy."
            elif not status.trusted or not roots:
                msg = "Signed bytes intact. Signer trust not established."
            elif status.bottom_line:
                msg = "Verified against configured roots under the offline policy."
            else:
                msg = "Signed bytes intact. Additional validation checks failed."
            level = status.modification_level
            msg += " Coverage: " + coverage.lower().replace("_", " ") + "."
            if level is not None:
                msg += " Later changes: " + level.name.lower().replace("_", " ") + "."
        except Exception:
            msg = "Verification inconclusive. Unsupported or malformed signature."
        result.append([f"Signature {index}", msg])
    return result
