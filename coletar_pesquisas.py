"""
Coleta o histórico de pesquisas eleitorais para presidente (2010 a 2026) a partir das
tabelas públicas da Wikipédia e grava dados/pesquisas.csv.

Para cada pesquisa guarda só o que o modelo usa, sem identificar candidatos:
  data_fim_campo, ano, turno, instituto, lead (diferença entre 1º e 2º, em p.p.)

Uso:
    python coletar_pesquisas.py                 (todas as eleições)
    python coletar_pesquisas.py --anos 2022 2026
    python coletar_pesquisas.py --modelo        (só cria dados/pesquisas_modelo.csv)

Se a página de algum ano mudar de formato e a leitura falhar, o script avisa. Nesse caso,
preencha as pesquisas que faltam em dados/pesquisas.csv seguindo dados/pesquisas_modelo.csv
(fontes possíveis: sites dos institutos, agregadores de pesquisas, TSE).
"""

import argparse
import io
import os
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import requests

CABECALHOS = {"User-Agent": "AlphaPulse/1.0 (projeto academico UFV; pesquisa de mercado)"}
API = "https://{lang}.wikipedia.org/w/api.php"
# Páginas tentadas em ordem. Em alguns anos (ex.: 2014) não há página só de pesquisas e
# as tabelas ficam no artigo da eleição.
PAGINAS = [
    ("en", "Opinion polling for the {ano} Brazilian presidential election"),
    ("pt", "Pesquisas eleitorais para a eleição presidencial no Brasil em {ano}"),
    ("en", "{ano} Brazilian presidential election"),
    ("en", "{ano} Brazilian general election"),
    ("pt", "Eleição presidencial no Brasil em {ano}"),
    ("pt", "Eleições gerais no Brasil em {ano}"),
]
MESES = {
    "jan": 1, "feb": 2, "fev": 2, "mar": 3, "apr": 4, "abr": 4, "may": 5, "mai": 5, "jun": 6,
    "jul": 7, "aug": 8, "ago": 8, "sep": 9, "set": 9, "sept": 9, "oct": 10, "out": 10,
    "nov": 11, "dec": 12, "dez": 12,
}
NAO_CANDIDATO = ("sample", "amostra", "other", "outro", "blank", "branco", "nulo", "null",
                 "undecided", "indeciso", "abst", "lead", "vantagem", "margin", "margem", "dif",
                 "none", "nenhum", "n/a", "ns/nr", "date", "data", "poll", "instituto", "firm",
                 "pesquisa", "client", "contratante", "registro", "error", "erro", "type", "tipo")


def sem_acento(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def numero(valor):
    """'46.0%' -> 46.0 ; '46,0' -> 46.0 ; '−3' -> 3 ; 'Tie' -> 0 ; outros -> nan."""
    t = sem_acento(valor)
    t = re.sub(r"\[.*?\]", "", t)
    if t.strip() in ("tie", "empate", "empatados"):
        return 0.0
    t = t.replace("−", "-").replace("–", "-").replace(",", ".")
    m = re.search(r"-?\d+(\.\d+)?", t)
    return float(m.group()) if m else np.nan


def data_fim(texto, ano_padrao):
    """Última data do texto ('26–28 Sep 2022', '28 set.–1 out. 2022', '2022-09-30', '30/09/2022')."""
    t = sem_acento(texto)
    t = re.sub(r"\[.*?\]", "", t)
    t = t.replace("–", "-").replace("—", "-").replace("−", "-")
    m = re.findall(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        a, mes, d = m[-1]
        return pd.Timestamp(int(a), int(mes), int(d))
    m = re.findall(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", t)
    if m:
        d, mes, a = m[-1]
        a = int(a) + (2000 if len(a) == 2 else 0)
        return pd.Timestamp(a, int(mes), int(d))
    anos = re.findall(r"(?<!\d)(20\d{2})(?!\d)", t)
    ano = int(anos[-1]) if anos else ano_padrao
    pares = re.findall(r"(\d{1,2})\s*(?:de\s+)?([a-z]{3,9})\.?", t)
    pares = [(int(d), MESES.get(mes[:4]) or MESES.get(mes[:3])) for d, mes in pares]
    pares = [(d, mes) for d, mes in pares if mes and 1 <= d <= 31]
    if not pares:                                   # formato 'Sep 26–28, 2022'
        m = re.findall(r"([a-z]{3,9})\.?\s+(\d{1,2})(?:\s*-\s*(\d{1,2}))?", t)
        pares = [(int(d2 or d1), MESES.get(mes[:4]) or MESES.get(mes[:3])) for mes, d1, d2 in m]
        pares = [(d, mes) for d, mes in pares if mes and 1 <= d <= 31]
    if not pares:
        return pd.NaT
    d, mes = pares[-1]
    try:
        return pd.Timestamp(ano, mes, d)
    except ValueError:
        return pd.NaT


def achatar_colunas(df):
    if isinstance(df.columns, pd.MultiIndex):
        nomes = []
        for col in df.columns:
            partes = [str(p) for p in col if not str(p).startswith("Unnamed")]
            unicos = list(dict.fromkeys(partes))
            nomes.append(" ".join(unicos).strip())
        df.columns = nomes
    df.columns = [str(c).strip() for c in df.columns]
    # nomes repetidos ganham sufixo para não se misturarem
    vistos = {}
    novos = []
    for c in df.columns:
        vistos[c] = vistos.get(c, 0) + 1
        novos.append(c if vistos[c] == 1 else f"{c}.{vistos[c]}")
    df.columns = novos
    return df


def achar_coluna(colunas, chaves):
    for c in colunas:
        if any(k in sem_acento(c) for k in chaves):
            return c
    return None


def ler_tabela(df, ano):
    """Extrai (data, instituto, turno, lead) de uma tabela de pesquisas da Wikipédia."""
    df = achatar_colunas(df.copy())
    if any(k in sem_acento(c) for c in df.columns for k in ("aggregat", "agregad")):
        return pd.DataFrame()                       # médias de agregadores, não pesquisas
    col_data = achar_coluna(df.columns, ("fieldwork", "date", "data", "period", "realizacao"))
    if col_data is None:
        return pd.DataFrame()
    col_inst = achar_coluna(df.columns, ("poll", "instituto", "firm", "pesquisa"))
    col_lead = achar_coluna(df.columns, ("lead", "vantagem", "margem", "dif"))

    candidatos = []
    for c in df.columns:
        if c in (col_data, col_inst, col_lead) or any(k in sem_acento(c) for k in NAO_CANDIDATO):
            continue
        valores = df[c].map(numero)
        ok = valores.between(0, 100)
        if ok.mean() > 0.6 and valores.max() > 3:
            candidatos.append(c)

    saida = []
    for _, linha in df.iterrows():
        instituto = str(linha[col_inst]) if col_inst else ""
        rotulo = sem_acento(f"{instituto} {linha[col_data]}")
        if any(k in rotulo for k in ("result", "eleicao", "election", "turno", "round")):
            continue                                # linhas de resultado oficial
        data = data_fim(linha[col_data], ano)
        if pd.isna(data):
            continue
        valores = sorted([v for v in (numero(linha[c]) for c in candidatos) if 0 <= v <= 100],
                         reverse=True)
        lead = numero(linha[col_lead]) if col_lead else np.nan
        if np.isnan(lead) and len(valores) >= 2:
            lead = valores[0] - valores[1]
        if np.isnan(lead):
            continue
        turno = "2" if len(candidatos) == 2 else "1"
        saida.append({"data_fim_campo": data.date(), "ano": ano, "turno": turno,
                      "instituto": re.sub(r"\[.*?\]", "", instituto).strip()[:60],
                      "lead": round(abs(lead), 2), "n_candidatos": len(candidatos)})
    return pd.DataFrame(saida)


def baixar_html(ano, lang, pagina):
    params = {"action": "parse", "page": pagina.format(ano=ano), "prop": "text",
              "format": "json", "redirects": 1, "formatversion": 2}
    r = requests.get(API.format(lang=lang), params=params, headers=CABECALHOS, timeout=60)
    r.raise_for_status()
    dados = r.json()
    if "error" in dados:
        return None
    return dados["parse"]["text"]


def coletar_ano(ano):
    for lang, pagina in PAGINAS:
        nome = pagina.format(ano=ano)
        try:
            html = baixar_html(ano, lang, pagina)
        except requests.RequestException as e:
            print(f"   [{lang}] {nome}: erro de rede: {e}")
            continue
        if not html:
            print(f"   [{lang}] {nome}: página não encontrada")
            continue
        try:
            tabelas = pd.read_html(io.StringIO(html))
        except ValueError:
            continue
        partes = [ler_tabela(t, ano) for t in tabelas]
        partes = [p for p in partes if not p.empty]
        if not partes:
            print(f"   [{lang}] {nome}: nenhuma tabela de pesquisas reconhecida")
            continue
        df = pd.concat(partes, ignore_index=True)
        df["data_fim_campo"] = pd.to_datetime(df["data_fim_campo"])
        # só o ciclo da eleição (do início do ano anterior até o fim de outubro)
        df = df[(df["data_fim_campo"] >= f"{ano - 1}-01-01") & (df["data_fim_campo"] <= f"{ano}-10-31")]
        df = df.drop_duplicates(["data_fim_campo", "instituto", "turno", "lead"])
        if len(df) < 10:                 # poucas linhas: provavelmente não é a tabela de pesquisas
            print(f"   [{lang}] {nome}: só {len(df)} linhas reconhecidas, tentando a próxima página")
            continue
        df["fonte"] = f"wikipedia-{lang}"
        print(f"   [{ano}/{lang}] {len(df)} pesquisas "
              f"({(df['turno'] == '1').sum()} de 1º turno, {(df['turno'] == '2').sum()} de 2º turno)")
        return df
    return pd.DataFrame()


def criar_modelo(pasta="dados"):
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, "pesquisas_modelo.csv")
    pd.DataFrame([
        {"data_fim_campo": "2022-09-28", "data_divulgacao": "2022-09-29", "ano": 2022, "turno": 1,
         "instituto": "Nome do instituto", "lead": 10.0, "fonte": "site do instituto"},
    ]).to_csv(caminho, index=False)
    print(f"[SALVO] {caminho} (formato esperado; data_divulgacao é opcional)")


def main():
    ap = argparse.ArgumentParser(description="Coleta pesquisas eleitorais (presidente) da Wikipédia.")
    ap.add_argument("--anos", nargs="+", type=int, default=[2010, 2014, 2018, 2022, 2026])
    ap.add_argument("--saida", default="dados/pesquisas.csv")
    ap.add_argument("--modelo", action="store_true", help="só cria o arquivo modelo")
    a = ap.parse_args()

    criar_modelo(os.path.dirname(a.saida) or ".")
    if a.modelo:
        return
    partes = []
    for ano in a.anos:
        print(f"[pesquisas] {ano}")
        df = coletar_ano(ano)
        if df.empty:
            print(f"   [AVISO] {ano}: preencha manualmente seguindo pesquisas_modelo.csv")
        partes.append(df)
        time.sleep(1)
    partes = [p for p in partes if not p.empty]
    if not partes:
        raise SystemExit("Nenhuma pesquisa coletada. Verifique a conexão ou preencha o CSV manualmente.")
    final = pd.concat(partes, ignore_index=True)
    if os.path.exists(a.saida):
        # mantém os anos que não foram coletados agora (permite: --anos 2014)
        antigo = pd.read_csv(a.saida, parse_dates=["data_fim_campo"])
        antigo = antigo[~antigo["ano"].isin(final["ano"].unique())]
        final = pd.concat([antigo, final], ignore_index=True)
    final = final.sort_values("data_fim_campo")
    os.makedirs(os.path.dirname(a.saida) or ".", exist_ok=True)
    final.to_csv(a.saida, index=False, date_format="%Y-%m-%d")
    print(f"\n[SALVO] {a.saida}: {len(final)} pesquisas")
    print(final.groupby(["ano", "turno"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()