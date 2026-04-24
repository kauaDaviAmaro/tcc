"""Extrai texto selecionavel de PDFs e salva em JSONL."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import pdfplumber

ORIGEM_DADOS = "Dataset_Publico"


def clean_text(raw_text: str) -> str:
    """Normaliza quebras de linha e remove espacos nas bordas."""
    return re.sub(r"\n+", "\n", raw_text).strip()


def extract_text_from_pdf(pdf_path: Path) -> Optional[str]:
    """Extrai texto de todas as paginas de um PDF.

    Retorna None quando nao ha texto selecionavel ou quando ocorre erro.
    """
    page_texts: list[str] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    page_texts.append(text)
    except Exception as exc:  # noqa: BLE001 - erro de leitura precisa ser tolerado
        print(f"[WARN] Falha ao ler '{pdf_path.name}': {exc}")
        return None

    if not page_texts:
        print(f"[WARN] PDF sem texto selecionavel: '{pdf_path.name}'")
        return None

    cleaned = clean_text("\n".join(page_texts))
    if not cleaned:
        print(f"[WARN] Texto vazio apos limpeza: '{pdf_path.name}'")
        return None

    return cleaned


def build_record(pdf_path: Path, texto_bruto: str) -> dict[str, str]:
    """Monta o objeto padrao do JSONL."""
    return {
        "id_documento": pdf_path.name,
        "origem": ORIGEM_DADOS,
        "texto_bruto": texto_bruto,
    }


def run_extraction(input_dir: Path, output_file: Path) -> None:
    """Processa PDFs de entrada e grava o arquivo JSONL de saida."""
    pdf_files = sorted(input_dir.glob("*.pdf"))
    output_file.parent.mkdir(parents=True, exist_ok=True)

    extracted_count = 0
    with output_file.open("w", encoding="utf-8") as writer:
        for pdf_file in pdf_files:
            texto_bruto = extract_text_from_pdf(pdf_file)
            if not texto_bruto:
                continue

            record = build_record(pdf_file, texto_bruto)
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            extracted_count += 1

    print(
        f"[INFO] Extração concluida. Documentos validos: {extracted_count}. "
        f"Saida: {output_file}"
    )


def main() -> None:
    """Ponto de entrada do script."""
    project_root = Path(__file__).resolve().parents[1]
    input_dir = project_root / "data" / "01_raw"
    output_file = project_root / "data" / "02_extracted" / "textos_extraidos.jsonl"

    if not input_dir.exists():
        raise FileNotFoundError(f"Diretorio de entrada nao encontrado: {input_dir}")

    run_extraction(input_dir=input_dir, output_file=output_file)


if __name__ == "__main__":
    main()
