"""Interface Streamlit para detecao e anonimização de dados sensiveis."""

from __future__ import annotations

import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import streamlit as st
from annotated_text import annotated_text
from dotenv import load_dotenv
from openai import OpenAI

from extrator import extract_text_from_pdf
from pre_anotador import (
    MODEL_NAME,
    parse_llm_entities,
    resolve_offsets,
    split_text_into_chunks,
)

LABEL_COLORS = {
    "PESSOA": "#8ecae6",
    "CPF": "#ffadad",
    "ENDERECO": "#b7e4c7",
    "DATA_NASCIMENTO": "#ffd6a5",
    "TELEFONE": "#cdb4db",
}
RIGID_PATTERNS = {
    "CPF": re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"),
    "DATA_NASCIMENTO": re.compile(r"\b\d{2}/\d{2}/\d{4}\b"),
    "TELEFONE": re.compile(r"(?:\+55\s?)?(?:\(?\d{2}\)?\s?)?9?\d{4}-?\d{4}\b"),
}
SYSTEM_PROMPT_UI = (
    "Você é um especialista em extração de dados e LGPD. "
    "Leia o texto e extraia as entidades: PESSOA, CPF, ENDERECO, "
    "DATA_NASCIMENTO, TELEFONE. Retorne estritamente um array JSON "
    "contendo objetos com as chaves 'texto' (a string exata encontrada) "
    "e 'label' (a categoria). Não adicione markdown, não use blocos de código. "
    "Retorne apenas o JSON puro."
)


def request_entities_ui(client: OpenAI, text: str) -> list[dict[str, str]]:
    """Solicita entidades para um chunk de texto via LLM."""
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_UI},
            {"role": "user", "content": text},
        ],
    )
    content = completion.choices[0].message.content or "[]"
    return parse_llm_entities(content)


def normalize_ls_result(result: dict[str, Any]) -> dict[str, Any]:
    """Converte resultado no formato Label Studio para formato simples."""
    value = result["value"]
    label = value["labels"][0] if value.get("labels") else "DESCONHECIDO"
    return {
        "text": value["text"],
        "label": label,
        "start": int(value["start"]),
        "end": int(value["end"]),
    }


def extract_entities_with_regex(text: str) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Extrai entidades de padroes rigidos via regex."""
    entities: list[dict[str, Any]] = []
    used_ranges: list[tuple[int, int]] = []

    for label, pattern in RIGID_PATTERNS.items():
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            entities.append(
                {
                    "text": match.group(0),
                    "label": label,
                    "start": start,
                    "end": end,
                }
            )
            used_ranges.append((start, end))

    entities.sort(key=lambda item: (item["start"], item["end"]))
    return entities, used_ranges


def run_inference_pipeline(text: str) -> tuple[list[dict[str, Any]], float]:
    """Executa detecção de entidades com regex e LLM em camadas."""
    start_time = time.perf_counter()
    regex_entities, used_ranges = extract_entities_with_regex(text)
    all_entities = list(regex_entities)

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        st.warning("OPENAI_API_KEY não encontrada. Exibindo apenas detecção por regex.")
        elapsed = time.perf_counter() - start_time
        return all_entities, elapsed

    try:
        client = OpenAI(api_key=api_key)
        chunks = split_text_into_chunks(text)
        for offset, chunk_text in chunks:
            llm_entities = request_entities_ui(client, chunk_text)
            resolved, used_ranges = resolve_offsets(
                text=chunk_text,
                entities=llm_entities,
                used_ranges=used_ranges,
                base_offset=offset,
            )
            all_entities.extend(normalize_ls_result(item) for item in resolved)
    except Exception as exc:  # noqa: BLE001 - erro externo de API precisa ser tolerado
        st.error(f"Falha ao consultar a API da OpenAI. Mantendo resultado parcial. Detalhe: {exc}")

    all_entities.sort(key=lambda item: (item["start"], item["end"]))
    elapsed = time.perf_counter() - start_time
    return all_entities, elapsed


def build_annotated_segments(text: str, entities: list[dict[str, Any]]) -> list[Any]:
    """Monta segmentos para visualização colorida no streamlit-annotated-text."""
    segments: list[Any] = []
    cursor = 0
    for entity in entities:
        start = int(entity["start"])
        end = int(entity["end"])
        if start < cursor:
            continue
        if start > cursor:
            segments.append(text[cursor:start])
        label = str(entity["label"])
        color = LABEL_COLORS.get(label, "#e0e0e0")
        segments.append((text[start:end], label, color))
        cursor = end

    if cursor < len(text):
        segments.append(text[cursor:])

    return segments if segments else [text]


def anonymize_text(text: str, entities: list[dict[str, Any]]) -> str:
    """Substitui spans detectados por tokens anonimizados [LABEL]."""
    if not entities:
        return text

    chunks: list[str] = []
    cursor = 0
    for entity in entities:
        start = int(entity["start"])
        end = int(entity["end"])
        label = str(entity["label"])

        if start < cursor:
            continue
        chunks.append(text[cursor:start])
        chunks.append(f"[{label}]")
        cursor = end

    chunks.append(text[cursor:])
    return "".join(chunks)


def read_uploaded_text(uploaded_file: Any) -> str:
    """Lê texto de upload .txt ou .pdf."""
    suffix = Path(uploaded_file.name).suffix.lower()
    file_bytes = uploaded_file.getvalue()

    if suffix == ".txt":
        try:
            return file_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            return file_bytes.decode("latin-1", errors="ignore").strip()

    if suffix == ".pdf":
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(file_bytes)
                tmp_path = Path(tmp_file.name)
            extracted = extract_text_from_pdf(tmp_path)
            return (extracted or "").strip()
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return ""


def main() -> None:
    """Renderiza a aplicação Streamlit."""
    st.set_page_config(page_title="Anonimizador de Dados Públicos (LGPD)", layout="wide")
    st.title("Anonimizador de Dados Públicos (LGPD)")
    st.caption(
        "Cole um texto ou envie um arquivo .txt/.pdf. "
        "Se ambos forem preenchidos, o texto colado terá prioridade."
    )

    input_text = st.text_area("Texto livre", height=200, placeholder="Cole aqui o conteúdo...")
    uploaded_file = st.file_uploader("Ou envie um arquivo", type=["txt", "pdf"])

    if st.button("Processar Documento", type="primary"):
        source_text = input_text.strip()
        if source_text and uploaded_file is not None:
            st.info("Texto colado detectado. O arquivo enviado será ignorado nesta execução.")

        if not source_text and uploaded_file is not None:
            source_text = read_uploaded_text(uploaded_file)

        if not source_text:
            st.warning("Nenhum texto válido encontrado para processamento.")
            return

        with st.spinner("Processando documento..."):
            entities, elapsed_seconds = run_inference_pipeline(source_text)
            anonymized = anonymize_text(source_text, entities)

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Detecção de Entidades (NER)")
            annotated_segments = build_annotated_segments(source_text, entities)
            annotated_text(*annotated_segments)

        with col_right:
            st.subheader("Texto Anonimizado")
            st.markdown(f"```text\n{anonymized}\n```")

        st.download_button(
            label="Baixar texto anonimizado (.txt)",
            data=anonymized.encode("utf-8"),
            file_name="texto_anonimizado.txt",
            mime="text/plain",
        )

        entity_counts = Counter(str(item["label"]) for item in entities)
        st.sidebar.header("Métricas do Processamento")
        st.sidebar.metric("Tempo de execução (s)", f"{elapsed_seconds:.2f}")
        st.sidebar.metric("Total de entidades encontradas", str(len(entities)))
        st.sidebar.subheader("Entidades por tipo")
        if entity_counts:
            st.sidebar.bar_chart(entity_counts)
        else:
            st.sidebar.info("Nenhuma entidade detectada.")


if __name__ == "__main__":
    main()
