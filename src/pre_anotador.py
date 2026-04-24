"""Gera pre-anotacoes LGPD com LLM e exporta para Label Studio."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

SYSTEM_PROMPT = (
    "Você é um especialista em extração de dados e LGPD. "
    "Leia o texto e extraia as entidades: PESSOA, CPF, ENDERECO, "
    "DATA_NASCIMENTO, TELEFONE. Retorne estritamente um array JSON "
    "contendo objetos com as chaves 'texto' (a string exata encontrada) "
    "e 'label' (a categoria). Não adicione markdown, não use blocos de código. "
    "Retorne apenas o JSON puro."
)
VALID_LABELS = {"PESSOA", "CPF", "ENDERECO", "DATA_NASCIMENTO", "TELEFONE"}
MODEL_NAME = "gpt-4o-mini"
MODEL_VERSION = "GPT-4o-mini-PreAnotacao"
CHUNK_SIZE_CHARS = 6000
CHUNK_OVERLAP_CHARS = 500


def load_documents(input_path: Path) -> list[dict[str, str]]:
    """Carrega documentos a partir do JSONL de textos extraidos."""
    if not input_path.exists():
        raise FileNotFoundError(f"Arquivo de entrada nao encontrado: {input_path}")

    documents: list[dict[str, str]] = []
    with input_path.open("r", encoding="utf-8") as reader:
        for line in reader:
            cleaned = line.strip()
            if not cleaned:
                continue
            data = json.loads(cleaned)
            documents.append(
                {
                    "id_documento": str(data.get("id_documento", "")),
                    "texto_bruto": str(data.get("texto_bruto", "")),
                }
            )
    return documents


def remove_markdown_fences(raw_output: str) -> str:
    """Remove cercas markdown caso o modelo retorne formato nao esperado."""
    text = raw_output.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_llm_entities(raw_output: str) -> list[dict[str, str]]:
    """Converte saida bruta da LLM em lista padronizada de entidades."""
    normalized = remove_markdown_fences(raw_output)
    try:
        payload = json.loads(normalized)
    except json.JSONDecodeError:
        print("[WARN] Resposta da LLM nao veio em JSON valido. Documento sem entidades.")
        return []

    if not isinstance(payload, list):
        print("[WARN] Resposta da LLM nao e um array JSON. Documento sem entidades.")
        return []

    entities: list[dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        texto = item.get("texto")
        label = item.get("label")
        if not isinstance(texto, str) or not isinstance(label, str):
            continue
        texto = texto.strip()
        label = label.strip().upper()
        if not texto or label not in VALID_LABELS:
            continue
        entities.append({"texto": texto, "label": label})
    return entities


def request_entities(client: OpenAI, text: str) -> list[dict[str, str]]:
    """Consulta a LLM para extrair entidades do texto."""
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    output = completion.choices[0].message.content or "[]"
    return parse_llm_entities(output)


def split_text_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[tuple[int, str]]:
    """Divide o texto em chunks com sobreposicao para evitar perda de contexto.

    Retorna uma lista de pares (offset_inicial_no_texto, chunk_texto).
    """
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap deve ser >= 0 e menor que chunk_size.")

    chunks: list[tuple[int, str]] = []
    step = chunk_size - overlap
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append((start, text[start:end]))
        if end == len(text):
            break
        start += step

    return chunks


def build_entity_pattern(entity_text: str) -> re.Pattern[str]:
    """Monta regex segura para localizar o texto exato no documento.

    Usa fronteiras de palavra quando a entidade e estritamente alfanumerica.
    """
    escaped = re.escape(entity_text)
    if re.fullmatch(r"\w+", entity_text, flags=re.UNICODE):
        pattern = rf"\b{escaped}\b"
    else:
        pattern = escaped
    return re.compile(pattern)


def overlaps(existing_ranges: list[tuple[int, int]], start: int, end: int) -> bool:
    """Verifica se um intervalo colide com outro ja usado."""
    for current_start, current_end in existing_ranges:
        if max(current_start, start) < min(current_end, end):
            return True
    return False


def resolve_offsets(
    text: str,
    entities: list[dict[str, str]],
    used_ranges: list[tuple[int, int]] | None = None,
    base_offset: int = 0,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Resolve offsets start/end de entidades no texto original.

    Args:
        text: Texto alvo da busca (pode ser documento completo ou chunk).
        entities: Entidades retornadas pela LLM.
        used_ranges: Intervalos globais ja usados para evitar duplicidades.
        base_offset: Offset absoluto do inicio de ``text`` no documento completo.
    """
    resolved: list[dict[str, Any]] = []
    active_ranges = used_ranges if used_ranges is not None else []

    for entity in entities:
        entity_text = entity["texto"]
        label = entity["label"]
        pattern = build_entity_pattern(entity_text)

        match_found = False
        for match in pattern.finditer(text):
            start = base_offset + match.start()
            end = base_offset + match.end()
            if overlaps(active_ranges, start, end):
                continue
            resolved.append(
                {
                    "value": {
                        "start": start,
                        "end": end,
                        "text": text[match.start() : match.end()],
                        "labels": [label],
                    },
                    "from_name": "label",
                    "to_name": "text",
                    "type": "labels",
                }
            )
            active_ranges.append((start, end))
            match_found = True
            break

        if not match_found:
            print(f"[WARN] Entidade nao localizada no texto original: '{entity_text}' ({label})")

    return resolved, active_ranges


def build_task(id_documento: str, text: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Monta estrutura de tarefa esperada pelo Label Studio."""
    return {
        "data": {
            "text": text,
            "id_documento": id_documento,
        },
        "predictions": [
            {
                "model_version": MODEL_VERSION,
                "result": results,
            }
        ],
    }


def write_tasks_snapshot(output_path: Path, tasks: list[dict[str, Any]]) -> None:
    """Escreve snapshot incremental das tarefas para permitir retomada."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as writer:
        json.dump(tasks, writer, ensure_ascii=False, indent=2)


def load_existing_tasks(output_path: Path) -> list[dict[str, Any]]:
    """Carrega tarefas previamente geradas, se existirem."""
    if not output_path.exists():
        return []
    try:
        with output_path.open("r", encoding="utf-8") as reader:
            payload = json.load(reader)
        if isinstance(payload, list):
            return payload
    except json.JSONDecodeError:
        print("[WARN] Arquivo de saida existente invalido. Recriando arquivo.")
    return []


def load_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Carrega estado de checkpoint para retomada por chunk."""
    if not checkpoint_path.exists():
        return {"documents": {}}
    try:
        with checkpoint_path.open("r", encoding="utf-8") as reader:
            payload = json.load(reader)
        if isinstance(payload, dict) and isinstance(payload.get("documents"), dict):
            return payload
    except json.JSONDecodeError:
        print("[WARN] Checkpoint invalido encontrado. Iniciando checkpoint limpo.")
    return {"documents": {}}


def write_checkpoint(checkpoint_path: Path, checkpoint_data: dict[str, Any]) -> None:
    """Salva estado de checkpoint no disco."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("w", encoding="utf-8") as writer:
        json.dump(checkpoint_data, writer, ensure_ascii=False, indent=2)


def persist_progress(
    output_path: Path,
    checkpoint_path: Path,
    tasks: list[dict[str, Any]],
    checkpoint_data: dict[str, Any],
) -> None:
    """Persiste snapshot de tarefas e checkpoint de retomada."""
    write_tasks_snapshot(output_path, tasks)
    write_checkpoint(checkpoint_path, checkpoint_data)


def parse_checkpoint_state(state: dict[str, Any]) -> tuple[int, list[tuple[int, int]], list[dict[str, Any]]]:
    """Normaliza estado de checkpoint de um documento."""
    next_chunk_index = int(state.get("next_chunk_index", 0))
    raw_used_ranges = state.get("used_ranges", [])
    used_ranges: list[tuple[int, int]] = [
        (int(item[0]), int(item[1]))
        for item in raw_used_ranges
        if isinstance(item, list) and len(item) == 2
    ]
    doc_results = state.get("results", [])
    if not isinstance(doc_results, list):
        doc_results = []
    return next_chunk_index, used_ranges, doc_results


def upsert_task(
    id_documento: str,
    text: str,
    doc_results: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    tasks_by_doc: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Cria ou atualiza a task do documento em memoria."""
    task = tasks_by_doc.get(id_documento)
    if task is None:
        task = build_task(id_documento=id_documento, text=text, results=doc_results)
        tasks.append(task)
        tasks_by_doc[id_documento] = task
        return task

    task["data"]["text"] = text
    task["predictions"][0]["result"] = doc_results
    return task


def checkpoint_doc_state(
    checkpoint_docs: dict[str, Any],
    id_documento: str,
    next_chunk_index: int,
    used_ranges: list[tuple[int, int]],
    doc_results: list[dict[str, Any]],
) -> None:
    """Atualiza estado de checkpoint de um unico documento."""
    checkpoint_docs[id_documento] = {
        "next_chunk_index": next_chunk_index,
        "used_ranges": [list(item) for item in used_ranges],
        "results": doc_results,
    }


def process_document_chunks(
    client: OpenAI,
    id_documento: str,
    chunks: list[tuple[int, str]],
    next_chunk_index: int,
    used_ranges: list[tuple[int, int]],
    doc_results: list[dict[str, Any]],
    task: dict[str, Any],
    tasks: list[dict[str, Any]],
    output_path: Path,
    checkpoint_path: Path,
    checkpoint_data: dict[str, Any],
    checkpoint_docs: dict[str, Any],
) -> None:
    """Processa chunks de um documento com persistencia incremental."""
    for chunk_pos in range(next_chunk_index, len(chunks)):
        chunk_start, chunk_text = chunks[chunk_pos]
        print(
            f"[INFO]   Chunk {chunk_pos + 1}/{len(chunks)} "
            f"(offset {chunk_start}:{chunk_start + len(chunk_text)})"
        )
        try:
            entities = request_entities(client, chunk_text)
        except Exception as exc:  # noqa: BLE001 - tolerancia a falha externa da API
            print(
                "[WARN] Falha ao consultar LLM. "
                f"Progresso parcial foi salvo para '{id_documento}' e podera ser retomado: {exc}"
            )
            checkpoint_doc_state(
                checkpoint_docs=checkpoint_docs,
                id_documento=id_documento,
                next_chunk_index=chunk_pos,
                used_ranges=used_ranges,
                doc_results=doc_results,
            )
            persist_progress(output_path, checkpoint_path, tasks, checkpoint_data)
            return

        chunk_results, used_ranges = resolve_offsets(
            text=chunk_text,
            entities=entities,
            used_ranges=used_ranges,
            base_offset=chunk_start,
        )
        doc_results.extend(chunk_results)
        task["predictions"][0]["result"] = doc_results
        checkpoint_doc_state(
            checkpoint_docs=checkpoint_docs,
            id_documento=id_documento,
            next_chunk_index=chunk_pos + 1,
            used_ranges=used_ranges,
            doc_results=doc_results,
        )
        persist_progress(output_path, checkpoint_path, tasks, checkpoint_data)

    checkpoint_doc_state(
        checkpoint_docs=checkpoint_docs,
        id_documento=id_documento,
        next_chunk_index=len(chunks),
        used_ranges=used_ranges,
        doc_results=doc_results,
    )
    persist_progress(output_path, checkpoint_path, tasks, checkpoint_data)


def run_pre_annotation(input_path: Path, output_path: Path) -> None:
    """Executa pipeline de pre-anotacao para todos os documentos."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Variavel OPENAI_API_KEY nao encontrada. Configure o arquivo .env.")

    client = OpenAI(api_key=api_key)
    documents = load_documents(input_path)
    tasks = load_existing_tasks(output_path)
    tasks_by_doc: dict[str, dict[str, Any]] = {
        str(task.get("data", {}).get("id_documento", "")): task for task in tasks
    }
    checkpoint_path = output_path.parent / "pre_anotacao_checkpoint.json"
    checkpoint_data = load_checkpoint(checkpoint_path)
    checkpoint_docs: dict[str, Any] = checkpoint_data["documents"]

    for index, doc in enumerate(documents, start=1):
        id_documento = doc["id_documento"]
        text = doc["texto_bruto"]
        if not text.strip():
            print(f"[WARN] Documento sem texto. Ignorado: {id_documento}")
            continue

        chunks = split_text_into_chunks(text)
        state = checkpoint_docs.get(id_documento, {})
        next_chunk_index, used_ranges, doc_results = parse_checkpoint_state(state)
        task = upsert_task(
            id_documento=id_documento,
            text=text,
            doc_results=doc_results,
            tasks=tasks,
            tasks_by_doc=tasks_by_doc,
        )

        if next_chunk_index >= len(chunks):
            print(f"[INFO] Documento ja concluido, pulando: {id_documento}")
            continue

        print(
            f"[INFO] Processando {index}/{len(documents)}: {id_documento} "
            f"(retomando no chunk {next_chunk_index + 1}/{len(chunks)})"
        )
        persist_progress(output_path, checkpoint_path, tasks, checkpoint_data)
        process_document_chunks(
            client=client,
            id_documento=id_documento,
            chunks=chunks,
            next_chunk_index=next_chunk_index,
            used_ranges=used_ranges,
            doc_results=doc_results,
            task=task,
            tasks=tasks,
            output_path=output_path,
            checkpoint_path=checkpoint_path,
            checkpoint_data=checkpoint_data,
            checkpoint_docs=checkpoint_docs,
        )

    persist_progress(output_path, checkpoint_path, tasks, checkpoint_data)

    print(f"[INFO] Pré-anotação concluida. Tarefas geradas: {len(tasks)}. Saida: {output_path}")


def main() -> None:
    """Ponto de entrada do script."""
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "02_extracted" / "textos_extraidos.jsonl"
    output_path = project_root / "data" / "03_annotated" / "label_studio_import.json"
    run_pre_annotation(input_path=input_path, output_path=output_path)


if __name__ == "__main__":
    main()
