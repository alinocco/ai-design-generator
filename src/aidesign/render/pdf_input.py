"""Render a single plan sheet locally. PDFium operations must not overlap."""

import io
from threading import Lock

import pypdfium2 as pdfium

_lock = Lock()


def plan_image(data: bytes, page: int) -> bytes:
    with _lock, pdfium.PdfDocument(data) as document:
        if not 1 <= page <= len(document):
            raise ValueError(f"В PDF страниц: {len(document)}. Уточните номер листа.")
        sheet = document[page - 1]
        scale = 1800 / max(sheet.get_size())
        bitmap = sheet.render(scale=scale)
        out = io.BytesIO()
        bitmap.to_pil().save(out, format="PNG")
        return out.getvalue()
