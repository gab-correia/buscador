import bisect
import math
import os
import random
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# experts_alimentada_v4.xlsx nao existe no diretorio; a versao disponivel e a v5.
EXPERTS_XLSX = "experts_alimentada_v5.xlsx"
DICIONARIO_CSV = "dicionario_consolidado.csv"
OUTPUT_VETORES = "vetores.npy"
OUTPUT_METADADOS = "metadados.parquet"

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
EMBEDDING_BATCH_SIZE = 100
EMBEDDING_TENTATIVAS = 3

DESCRICAO_MAX_CHARS = 300

ITEM_PATTERN = re.compile(r"^(.*?)\s—\s(.*?)\s\((.*?)\)(?::\s*(.*))?$", re.DOTALL)
ATUAL_PATTERN = re.compile(r"present|hoje", re.IGNORECASE)
NAO_EMPRESA_PATTERN = re.compile(
    r"universi|faculdade|school|college|instituto|career break|self.?employed|"
    r"freelance|autonomo|gap year|sabbatical",
    re.IGNORECASE,
)
# S.A. e A/S terminam em pontuacao/nao-letra, entao usam lookahead em vez de \b no final
SUFIXO_PATTERN = re.compile(
    r"\b(?:S\.A\.|A/S)(?=\s|$)|\b(?:SA|Ltda|Ltd|plc|Inc|LLC|Corporation|Corp|Company|Co)\b\.?",
    re.IGNORECASE,
)


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return " ".join(texto.lower().split())


def limpar_nome_empresa(nome: str) -> str:
    texto = re.sub(r"\([^)]*\)", " ", nome)
    texto = re.sub(r"\bInvestments\b", "Investimentos", texto, flags=re.IGNORECASE)
    texto = re.sub(r"^\s*Banco\s+", "", texto, flags=re.IGNORECASE)
    texto = re.sub(r"&\s*Company\b", " ", texto, flags=re.IGNORECASE)
    texto = re.sub(r"&\s*Co\b\.?", " ", texto, flags=re.IGNORECASE)
    texto = SUFIXO_PATTERN.sub(" ", texto)
    return re.sub(r"\s{2,}", " ", texto).strip()


def texto_seguro(valor) -> str:
    if pd.isna(valor):
        return ""
    return str(valor).strip()


def truncar_sem_cortar_palavra(texto: str, limite: int = DESCRICAO_MAX_CHARS) -> str:
    if len(texto) <= limite:
        return texto
    cortado = texto[:limite]
    ultimo_espaco = cortado.rfind(" ")
    if ultimo_espaco > 0:
        cortado = cortado[:ultimo_espaco]
    return cortado.strip()


def parsear_experiencias(texto: str):
    itens = []
    for parte in texto.split(" | "):
        m = ITEM_PATTERN.match(parte)
        if m:
            cargo, empresa, datas, descricao = m.groups()
            itens.append(
                {
                    "cargo": cargo.strip(),
                    "empresa": empresa.strip(),
                    "datas": datas.strip(),
                    "descricao": (descricao or "").strip(),
                }
            )
        elif "—" not in parte and itens:
            # o "|" fazia parte do texto da descricao anterior, nao era um separador real
            fragmento = parte.strip()
            if itens[-1]["descricao"]:
                itens[-1]["descricao"] += " | " + fragmento
            else:
                itens[-1]["descricao"] = fragmento
        else:
            itens.append({"cargo": "", "empresa": "", "datas": "", "descricao": parte.strip()})

    for item in itens:
        item["atual"] = bool(ATUAL_PATTERN.search(item["datas"]))
    return itens


def construir_lookup(dicionario_df: pd.DataFrame):
    dict_exact = {}
    dict_clean = {}
    for _, row in dicionario_df.iterrows():
        setores = row["setores"]
        o_que_faz = row["o_que_faz"]
        if not setores and not o_que_faz:
            continue
        canonica = row["empresa_canonica"]
        if not canonica:
            continue

        norm_exato = normalizar(canonica)
        dict_exact.setdefault(norm_exato, (setores, o_que_faz))

        norm_limpo = normalizar(limpar_nome_empresa(canonica))
        dict_clean.setdefault(norm_limpo, (setores, o_que_faz))

    canon_sorted = sorted(dict_clean.keys())
    return dict_exact, dict_clean, canon_sorted


def buscar_empresa(nome_empresa: str, dict_exact, dict_clean, canon_sorted):
    if not nome_empresa or NAO_EMPRESA_PATTERN.search(normalizar(nome_empresa)):
        return None

    norm_exato = normalizar(nome_empresa)
    if norm_exato in dict_exact:
        return dict_exact[norm_exato]

    norm_limpo = normalizar(limpar_nome_empresa(nome_empresa))
    if norm_limpo in dict_clean:
        return dict_clean[norm_limpo]

    # cascata de prefixo: so casa se exatamente um candidato existir em qualquer direcao
    candidatos = set()

    prefixo = norm_limpo + " "
    posicao = bisect.bisect_left(canon_sorted, prefixo)
    for chave in canon_sorted[posicao:]:
        if not chave.startswith(prefixo):
            break
        candidatos.add(chave)

    palavras = norm_limpo.split(" ")
    for i in range(1, len(palavras)):
        candidato = " ".join(palavras[:i])
        if candidato in dict_clean:
            candidatos.add(candidato)

    if len(candidatos) == 1:
        return dict_clean[next(iter(candidatos))]
    return None


def montar_texto_cartao(cargo: str, empresa_limpa: str, o_que_faz: str, descricao: str) -> str:
    texto = f"{cargo} na {empresa_limpa}"
    if o_que_faz:
        texto += f" — {o_que_faz.rstrip('.')}"
    texto += "."
    if descricao:
        texto += f" {truncar_sem_cortar_palavra(descricao)}"
    return re.sub(r"\s{2,}", " ", texto).strip()


def montar_cartoes(experts_df: pd.DataFrame, dict_exact, dict_clean, canon_sorted):
    cartoes = []
    for idx, row in experts_df.iterrows():
        texto_exp = texto_seguro(row.get("Experiência (completa)"))
        if not texto_exp:
            continue

        for item in parsear_experiencias(texto_exp):
            dados_empresa = buscar_empresa(item["empresa"], dict_exact, dict_clean, canon_sorted)
            o_que_faz = dados_empresa[1] if dados_empresa else ""
            empresa_limpa = limpar_nome_empresa(item["empresa"]) if item["empresa"] else ""
            texto_cartao = montar_texto_cartao(item["cargo"], empresa_limpa, o_que_faz, item["descricao"])
            if not texto_cartao:
                continue

            cartoes.append(
                {
                    "expert_id": idx,
                    "expert": texto_seguro(row.get("Expert")),
                    "responsavel": texto_seguro(row.get("Responsável pela Relação")),
                    "linkedin": texto_seguro(row.get("Linkedin")),
                    "sector_spectra": texto_seguro(row.get("Sector Spectra")),
                    "location": texto_seguro(row.get("Location")),
                    "empresa": item["empresa"],
                    "cargo": item["cargo"],
                    "datas": item["datas"],
                    "atual": item["atual"],
                    "texto_cartao": texto_cartao,
                    "casou_dicionario": dados_empresa is not None,
                }
            )
    return cartoes


def chamar_embeddings_com_retry(client: OpenAI, textos_lote):
    espera = 1
    ultimo_erro = None
    for tentativa in range(EMBEDDING_TENTATIVAS):
        try:
            resposta = client.embeddings.create(model=EMBEDDING_MODEL, input=textos_lote)
            return [item.embedding for item in resposta.data]
        except Exception as e:
            ultimo_erro = e
            if tentativa < EMBEDDING_TENTATIVAS - 1:
                time.sleep(espera)
                espera *= 2
    raise ultimo_erro


def gerar_embeddings(client: OpenAI, textos: list) -> np.ndarray:
    total = len(textos)
    n_batches = math.ceil(total / EMBEDDING_BATCH_SIZE)
    vetores = np.zeros((total, EMBEDDING_DIM), dtype=np.float32)

    for i in range(n_batches):
        inicio = i * EMBEDDING_BATCH_SIZE
        fim = min(inicio + EMBEDDING_BATCH_SIZE, total)
        embeddings_lote = chamar_embeddings_com_retry(client, textos[inicio:fim])
        for j, emb in enumerate(embeddings_lote):
            vetores[inicio + j] = emb
        print(f"batch {i + 1}/{n_batches}")

    normas = np.linalg.norm(vetores, axis=1, keepdims=True)
    normas[normas == 0] = 1
    return (vetores / normas).astype(np.float32)


def imprimir_relatorio(n_perfis: int, cartoes: list):
    n_cartoes = len(cartoes)
    pct_casou = 100 * sum(c["casou_dicionario"] for c in cartoes) / n_cartoes if n_cartoes else 0

    print("\n===== RELATORIO =====")
    print(f"Perfis processados: {n_perfis}")
    print(f"Cartões gerados: {n_cartoes}")
    print(f"Cartões com casou_dicionario: {pct_casou:.1f}%")

    print("\n10 cartões aleatórios para inspeção:")
    for c in random.sample(cartoes, min(10, n_cartoes)):
        print("-" * 80)
        for chave, valor in c.items():
            print(f"{chave}: {valor}")


def main():
    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    experts_df = pd.read_excel(EXPERTS_XLSX)
    dicionario_df = pd.read_csv(DICIONARIO_CSV, dtype=str, keep_default_na=False)

    dict_exact, dict_clean, canon_sorted = construir_lookup(dicionario_df)
    cartoes = montar_cartoes(experts_df, dict_exact, dict_clean, canon_sorted)

    vetores = gerar_embeddings(client, [c["texto_cartao"] for c in cartoes])

    np.save(OUTPUT_VETORES, vetores)
    pd.DataFrame(cartoes).to_parquet(OUTPUT_METADADOS, index=False)

    imprimir_relatorio(len(experts_df), cartoes)


if __name__ == "__main__":
    main()
