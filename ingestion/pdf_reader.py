from io import BytesIO

from pypdf import PdfReader


def read_pages(pdf_bytes: bytes) -> list[str]:
    """Return extracted text in PDF page order."""
    reader = PdfReader(BytesIO(pdf_bytes))
    return [(page.extract_text() or "") for page in reader.pages]
