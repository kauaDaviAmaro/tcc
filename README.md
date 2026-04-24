# Anonimizador de dados públicos (LGPD)

Projeto de detecção e anonimização de dados sensíveis em textos e PDFs públicos, alinhado à LGPD. Inclui extração de texto, pré-anotação com LLM (export para Label Studio), treino de modelo NER com BERTimbau e uma interface web em Streamlit.

## Funcionalidades

- **Entidades:** PESSOA, CPF, ENDERECO, DATA_NASCIMENTO, TELEFONE
- **Interface (`src/app.py`):** cola texto ou envia `.txt` / `.pdf`; aplica regex (CPF, data, telefone) e, com `OPENAI_API_KEY`, complementa com GPT (`gpt-4o-mini`); mostra destaque colorido, texto anonimizado (`[LABEL]`), download e métricas na barra lateral
- **Pipeline offline:** PDFs → JSONL → pré-anotação → JSON do Label Studio → (após anotação manual) export → treino BERT

## Requisitos

- Python 3.10+ recomendado
- GPU opcional para o treinador (`torch` + `transformers`)

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copie as variáveis de ambiente:

```bash
copy .env.example .env
```

Edite `.env` e defina `OPENAI_API_KEY` para a interface e para o pré-anotador.

## Executar a interface Streamlit

Na raiz do repositório:

```bash
streamlit run src/app.py
```

Sem chave da OpenAI, a interface ainda roda usando apenas detecção por regex.

## Pipeline de dados (CLI)

Caminhos esperados (já usados pelos scripts):

| Etapa | Entrada | Saída |
|--------|---------|--------|
| Extração | `data/01_raw/*.pdf` | `data/02_extracted/textos_extraidos.jsonl` |
| Pré-anotação | `data/02_extracted/textos_extraidos.jsonl` | `data/03_annotated/label_studio_import.json` (+ checkpoint) |
| Treino NER | `data/03_annotated/export.json` (export do Label Studio) | `models/bert_ner_lgpd/` |

Comandos (sempre a partir da raiz do projeto):

```bash
python src/extrator.py
python src/pre_anotador.py
```

Após importar/corrigir anotações no Label Studio, exporte o projeto para `data/03_annotated/export.json` (lista de tarefas em JSON). O treinador lê esse arquivo por padrão:

```bash
python src/treinador.py
```

O treinador usa `neuralmind/bert-base-portuguese-cased`, métrica seqeval (F1 no conjunto de validação) e salva modelo e tokenizador em `models/bert_ner_lgpd/`.

## Estrutura principal

```
data/01_raw/              PDFs brutos
data/02_extracted/        JSONL com texto extraído
data/03_annotated/        Import Label Studio, checkpoint, export para treino
models/bert_ner_lgpd/     Artefatos do modelo fine-tunado
src/
  app.py           Interface Streamlit
  extrator.py      PDF → JSONL
  pre_anotador.py  JSONL → tarefas Label Studio (LLM)
  treinador.py     Export Label Studio → treino NER
```

## Licença e uso

Documentos em `data/01_raw/` são exemplos de fontes públicas; use o fluxo de anonimização de acordo com políticas institucionais e a LGPD. A chave da OpenAI não deve ser versionada (use apenas `.env` local).
