"""Document text extraction utilities (.txt and .docx) using Python stdlib."""

from __future__ import annotations

import base64
import binascii
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

MAX_FILE_BYTES = 5_000_000


class ExtractFileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1)


class ExtractFileResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    format: str
    characters: int
    text: str


def extract_docx_bytes(raw_bytes: bytes) -> str:
    """Extract paragraph text cleanly from a DOCX container using stdlib zipfile + XML."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
            xml_bytes = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise HTTPException(status_code=400, detail="Не удалось прочитать DOCX-файл.") from exc

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise HTTPException(status_code=400, detail="Некорректная XML-структура DOCX-файла.") from exc

    paragraphs: list[str] = []
    for p_node in root.iter():
        if p_node.tag.endswith("}p") or p_node.tag == "p":
            parts: list[str] = []
            for node in p_node.iter():
                tag = node.tag
                if tag.endswith("}t") or tag == "t":
                    if node.text:
                        parts.append(node.text)
                elif tag.endswith("}tab") or tag == "tab":
                    parts.append(" ")
                elif tag.endswith("}br") or tag == "br" or tag.endswith("}cr") or tag == "cr":
                    parts.append("\n")
            raw_line = "".join(parts)
            cleaned_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_line.splitlines()]
            line = "\n".join(ln for ln in cleaned_lines if ln)
            if line:
                paragraphs.append(line)
    return "\n\n".join(paragraphs)


def extract_file_text(filename: str, content_base64: str) -> ExtractFileResponse:
    """Decode base64 file content and extract normalized UTF-8 text."""
    try:
        raw_bytes = base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Некорректная base64-кодировка файла.") from exc

    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Файл превышает допустимый размер (5 МБ).")

    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("cp1251", errors="replace")
        fmt = "txt"
    elif ext == ".docx":
        text = extract_docx_bytes(raw_bytes)
        fmt = "docx"
    else:
        raise HTTPException(status_code=415, detail="Поддерживаются только файлы .txt и .docx.")

    cleaned = text.strip()
    if len(cleaned) < 20:
        raise HTTPException(status_code=422, detail="Извлечённый текст слишком короткий (< 20 символов).")

    return ExtractFileResponse(filename=filename, format=fmt, characters=len(cleaned), text=cleaned)
