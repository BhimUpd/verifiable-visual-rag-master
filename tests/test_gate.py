import pytest

from visual_verify.ingest.gate import (
    GateError,
    RejectReason,
    fingerprint,
    open_and_check,
)


def test_fingerprint_is_stable(born_digital_pdf):
    assert fingerprint(born_digital_pdf) == fingerprint(born_digital_pdf)
    assert len(fingerprint(born_digital_pdf)) == 64


def test_fingerprint_differs_by_content(born_digital_pdf, multipage_pdf):
    assert fingerprint(born_digital_pdf) != fingerprint(multipage_pdf)


def test_accepts_born_digital(born_digital_pdf):
    doc = open_and_check(born_digital_pdf)
    assert doc.page_count == 1
    doc.close()


def test_rejects_encrypted(encrypted_pdf):
    with pytest.raises(GateError) as exc:
        open_and_check(encrypted_pdf)
    assert exc.value.reason is RejectReason.ENCRYPTED


def test_rejects_corrupt(corrupt_pdf):
    with pytest.raises(GateError) as exc:
        open_and_check(corrupt_pdf)
    assert exc.value.reason is RejectReason.CORRUPT


def test_rejects_missing_file(tmp_path):
    with pytest.raises(GateError) as exc:
        open_and_check(tmp_path / "nope.pdf")
    assert exc.value.reason is RejectReason.CORRUPT


def test_encryption_is_checked_before_text_layer(tmp_path):
    """Reason precedence: an encrypted image-only PDF reports ENCRYPTED."""
    import fitz

    path = tmp_path / "encrypted_scanned.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 200))
    pix.clear_with(128)
    page.insert_image(fitz.Rect(50, 50, 250, 250), pixmap=pix)
    doc.save(path, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
    doc.close()

    with pytest.raises(GateError) as exc:
        open_and_check(path)
    assert exc.value.reason is RejectReason.ENCRYPTED


def test_programming_error_is_not_reported_as_corrupt():
    """A TypeError from misuse must propagate, not masquerade as a bad file."""
    with pytest.raises(TypeError):
        open_and_check(123)
