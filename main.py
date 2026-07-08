import os
import re
import unicodedata

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from openai import OpenAI

PADRAO_DOMINIO = re.compile(r"^(www\.)?[a-z0-9-]+(\.[a-z0-9-]+)+(/\S*)?$", re.IGNORECASE)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

load_dotenv()

app = FastAPI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return " ".join(texto.lower().split())


dicionario = pd.read_csv("dicionario_consolidado.csv", dtype=str, keep_default_na=False)
dicionario["empresa_normalizada"] = dicionario["empresa_canonica"].apply(normalizar)


def limpar(texto: str) -> str:
    # remove as citações markdown com link: ([dominio.com](http...))
    texto = re.sub(r"\s*\(\[[^\]]*\]\([^)]*\)\)", "", texto)
    # remove qualquer link solto que tenha sobrado
    texto = re.sub(r"https?://\S+", "", texto)
    # tira espaços duplos e antes de pontuação
    texto = re.sub(r"\s+([.,;])", r"\1", texto)
    texto = re.sub(r"\s{2,}", " ", texto)
    return texto.strip()


def eh_url(texto: str) -> bool:
    texto = texto.strip()
    if re.match(r"^https?://", texto, re.IGNORECASE):
        return True
    return bool(PADRAO_DOMINIO.match(texto))


def normalizar_url(texto: str) -> str:
    texto = texto.strip()
    if not re.match(r"^https?://", texto, re.IGNORECASE):
        texto = "https://" + texto
    return texto


def extrair_texto_site(url: str) -> str:
    resposta = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=10)
    resposta.raise_for_status()

    soup = BeautifulSoup(resposta.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    partes = []
    meta_description = soup.find("meta", attrs={"name": "description"})
    if meta_description and meta_description.get("content"):
        partes.append(meta_description["content"])
    meta_keywords = soup.find("meta", attrs={"name": "keywords"})
    if meta_keywords and meta_keywords.get("content"):
        partes.append(meta_keywords["content"])

    partes.append(soup.get_text(separator=" ", strip=True))

    texto = re.sub(r"\s{2,}", " ", " ".join(partes)).strip()
    return texto[:4000]


def buscar_contexto(nome: str):
    """Procura o nome no dicionário e retorna (setores, o_que_faz) se encontrar, senão None."""
    nome_normalizado = normalizar(nome)

    candidatos = dicionario[dicionario["empresa_normalizada"] == nome_normalizado]
    if candidatos.empty:
        candidatos = dicionario[dicionario["empresa_normalizada"].str.contains(nome_normalizado, na=False)]

    candidatos = candidatos[(candidatos["setores"] != "") | (candidatos["o_que_faz"] != "")]
    if candidatos.empty:
        return None

    linha = candidatos.loc[candidatos["empresa_normalizada"].str.len().idxmin()]
    return linha["setores"], linha["o_que_faz"]


@app.get("/")
def index():
    return FileResponse("index.html")


def resolver_site(nome: str):
    url = normalizar_url(nome)

    try:
        texto_extraido = extrair_texto_site(url)
    except requests.RequestException:
        return {"descricao": "Não foi possível acessar o site."}

    prompt = (
        "Abaixo está o conteúdo extraído do site de uma empresa. Com base APENAS nesse "
        "conteúdo, escreva uma descrição CURTA (máximo 3 frases, ~50 palavras) em português, "
        "em texto corrido e simples, dos SETORES e ATIVIDADES da empresa.\n\n"
        "REGRAS OBRIGATÓRIAS:\n"
        "- Ignore menus, navegação, rodapé, telefones e endereços.\n"
        "- Escreva apenas setores e atividades, não estrutura de produtos nem listas.\n"
        "- Além das atividades específicas, nomeie o SETOR econômico geral em que a "
        "empresa se enquadra (ex: construção civil, locação de equipamentos, varejo).\n"
        "- NÃO use parênteses, aspas, travessões ou siglas. Só frases simples com vírgulas.\n"
        "- NÃO cite fontes, links, nem o nome do site.\n"
        "- Registro neutro, sem adjetivos de marketing.\n"
        "- Comece direto pela descrição.\n\n"
        f"CONTEÚDO DO SITE:\n{texto_extraido}"
    )

    try:
        # Sem web_search: o conteúdo já veio direto do site.
        response = client.responses.create(
            model="gpt-4.1",
            input=prompt,
        )
        descricao = limpar(response.output_text.strip())
    except Exception as e:
        return {"descricao": f"Erro ao consultar a OpenAI: {e}"}

    return {"descricao": descricao}


@app.get("/resolver")
def resolver(nome: str):
    if eh_url(nome):
        return resolver_site(nome)

    contexto = buscar_contexto(nome)

    if contexto:
        setores, _ = contexto
        prompt = (
            f"Empresa: '{nome}'. Dica de setor (uso interno, NÃO mencione): '{setores}'. "
            "Pesquise na internet e escreva uma descrição CURTA (máximo 3 frases, ~50 palavras) "
            "em português, em texto corrido e simples, dos SETORES e TEMAS em que a empresa atua.\n\n"
            "REGRAS OBRIGATÓRIAS:\n"
            "- Escreva apenas SETORES e ATIVIDADES, não instrumentos financeiros nem estrutura de "
            "produtos (proibido citar FIP, debênture, fundo multimercado, taxa, veículo, cotas).\n"
            "- NÃO use parênteses, aspas, travessões ou siglas. Só frases simples com vírgulas.\n"
            "- NÃO cite fontes, links, ano de fundação, nem o contexto interno.\n"
            "- Registro neutro, sem adjetivos de marketing (inovadora, pioneira, sofisticada).\n"
            "- Comece direto pela descrição."
        )
    else:
        prompt = (
            f"Empresa: '{nome}'. "
            "Pesquise na internet e escreva uma descrição CURTA (máximo 3 frases, ~50 palavras) "
            "em português, em texto corrido e simples, dos SETORES e TEMAS em que a empresa atua.\n\n"
            "REGRAS OBRIGATÓRIAS:\n"
            "- Escreva apenas SETORES e ATIVIDADES, não instrumentos financeiros nem estrutura de "
            "produtos (proibido citar FIP, debênture, fundo multimercado, taxa, veículo, cotas).\n"
            "- NÃO use parênteses, aspas, travessões ou siglas. Só frases simples com vírgulas.\n"
            "- NÃO cite fontes, links, nem ano de fundação.\n"
            "- Registro neutro, sem adjetivos de marketing (inovadora, pioneira, sofisticada).\n"
            "- Comece direto pela descrição.\n"
            "- Se não encontrar a empresa com segurança, responda exatamente: 'Empresa não encontrada.'"
        )

    try:
        # Responses API com web search habilitada: o modelo busca na internet antes de responder.
        response = client.responses.create(
            model="gpt-4.1",
            input=prompt,
            tools=[{"type": "web_search"}],
        )
        descricao = limpar(response.output_text.strip())
    except Exception as e:
        return {"descricao": f"Erro ao consultar a OpenAI: {e}"}

    return {"descricao": descricao}
