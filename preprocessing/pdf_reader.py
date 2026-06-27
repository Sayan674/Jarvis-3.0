"""
preprocessing/pdf_reader.py
---------------------------
Extract raw text from PDF files using PyMuPDF (fitz).

Handles:
  - Single or multi-page PDFs.
  - Basic error recovery (skips unreadable pages).
  - Returns text as a single string with page breaks preserved.
"""

import logging
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class PDFReader:
    """
    Utility class for extracting text from academic PDF files.

    Parameters
    ----------
    page_delimiter : str
        String inserted between pages in the returned text.
    """

    def __init__(self, page_delimiter: str = "\n\n--- Page Break ---\n\n") -> None:
        self.page_delimiter = page_delimiter

    def read(self, pdf_path: str | Path) -> str:
        """
        Extract all text from the given PDF file.

        Parameters
        ----------
        pdf_path : str or Path

        Returns
        -------
        text : str  – concatenated text from all pages.

        Raises
        ------
        FileNotFoundError : if the file does not exist.
        ValueError        : if the file is not a valid PDF.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {pdf_path.suffix}")

        logger.info("Reading PDF: %s", pdf_path)

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            raise ValueError(f"Could not open PDF '{pdf_path}': {exc}") from exc

        pages_text: list[str] = []
        for page_num in range(len(doc)):
            try:
                page = doc.load_page(page_num)
                page_text = page.get_text("text")
                pages_text.append(page_text)
            except Exception as exc:
                logger.warning("Skipping page %d – %s", page_num + 1, exc)

        doc.close()

        full_text = self.page_delimiter.join(pages_text)
        logger.info(
            "PDF read complete | pages=%d  chars=%d", len(pages_text), len(full_text)
        )
        return full_text

    def read_multiple(self, pdf_paths: list[str | Path]) -> dict[str, str]:
        """
        Read several PDFs and return a mapping of filename → extracted text.

        Parameters
        ----------
        pdf_paths : list of str or Path

        Returns
        -------
        dict : {filename: extracted_text}
        """
        results: dict[str, str] = {}
        for path in pdf_paths:
            path = Path(path)
            try:
                results[path.name] = self.read(path)
            except (FileNotFoundError, ValueError) as exc:
                logger.error("Failed to read '%s': %s", path.name, exc)
                results[path.name] = ""
        return results
