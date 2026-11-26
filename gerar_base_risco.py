"""
Gera a base do Termômetro de Risco Eleitoral, um arquivo por ativo em dados/risco/:

  preços (yfinance)            -> volatilidade diária, variáveis HAR e alvos
  notícias de mercado          -> sentimento do FinBERT (dados/base_diaria_BVSP.csv, de gerar_base.py)
  notícias políticas           -> coletadas nos anos eleitorais e pontuadas pelo FinBERT
  pesquisas eleitorais         -> dados/pesquisas.csv (coletar_pesquisas.py)
  calendário eleitoral         -> eleicoes.py

Uso:
    python gerar_base_risco.py                      (tudo)
    python gerar_base_risco.py --sem-politica       (sem coletar notícias políticas)
    python gerar_base_risco.py --ativos ^BVSP PETR4.SA

As variáveis de notícias de mercado ficam vazias antes do início da coleta (2018); os
modelos que as usam são treinados só a partir daí (ver main_risco.py).
"""

import argparse
import copy
import os

import numpy as np
import pandas as pd

import eleicoes as E
import volatilidade as V
from config import CONFIG

COLS_POLITICA_BRUTA = ["Sent_Ponderado", "N_Noticias", "Prop_Negativas"]


def slug(ticker):
    return ticker.replace("^", "").replace(".SA", "").replace("=X", "").replace(".", "_")


def salvar_csv(df, caminho, **kw):
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    tmp = caminho + ".tmp"
    df.to_csv(tmp, **kw)
    os.replace(tmp, caminho)


# -----------------------------------------------------------------------------------
# Notícias
# -----------------------------------------------------------------------------------
def noticias_mercado(cfg):
    """Sentimento diário das notícias de mercado, já calculado por gerar_base.py."""
    caminho = os.path.join(cfg["pasta_dados"], "base_diaria_BVSP.csv")
    if not os.path.exists(caminho):
        print(f"[AVISO] {caminho} não encontrado: rode gerar_base.py para ter a camada de notícias.")
        return None
    b = pd.read_csv(caminho, index_col="Data", parse_dates=True)
    f = V.features_noticias(b, "not")
    # antes da primeira notícia coletada, a variável é desconhecida (não zero)
    com_noticia = b.index[b["N_Noticias"] > 0]
    if len(com_noticia):
        f.loc[f.index < com_noticia[0]] = np.nan
    print(f"[notícias de mercado] {f.dropna().index.min():%d/%m/%Y} a {f.index.max():%d/%m/%Y}")
    return f


def noticias_politicas(cfg, datas_pregao, coletar=True):
    """
    Coleta notícias sobre a eleição presidencial só nos anos eleitorais (janeiro até
    uma semana após o 2º turno), pontua com o FinBERT e agrega por pregão.
    Fora dessas janelas as variáveis valem 0, como as demais variáveis eleitorais.
    """
    from banco import Banco
    from sentimento import agregar_por_pregao, pontuar_pendentes

    r = cfg["risco"]
    c = copy.deepcopy(cfg)
    c["google_news"]["consulta"] = r["consulta_politica"]
    for site in c["wordpress"]["sites"]:
        site["termos"] = r["termos_politica"]

    banco = Banco(r["banco_politica"])
    try:
        if coletar:
            from noticias import coletar_noticias
            hoje = pd.Timestamp.today().normalize()
            for e in E.eleicoes():
                inicio = pd.Timestamp(f"{e['ano']}-01-01")
                fim = min(e["turno2"] + pd.Timedelta(days=8), hoje + pd.Timedelta(days=1))
                if inicio < pd.Timestamp(r["inicio"]) or inicio > hoje:
                    continue
                print(f"[notícias políticas] {e['ano']}")
                coletar_noticias(banco, c, inicio, fim)
            pontuar_pendentes(banco, c)
        noticias = banco.ler_noticias()
    finally:
        banco.fechar()

    if noticias.empty or noticias["score"].isna().all():
        print("[AVISO] Nenhuma notícia política pontuada: a camada eleitoral usará só calendário e pesquisas.")
        return None, None
    salvar_csv(noticias, os.path.join(r["pasta"], "noticias_politica.csv"), index=False,
               float_format="%.6f")
    diario = agregar_por_pregao(noticias, datas_pregao)
    f = V.features_noticias(diario, "pol")
    print(f"[notícias políticas] {len(noticias)} manchetes | "
          f"{(diario['N_Noticias'] > 0).sum()} pregões com notícia")
    return f, noticias


# -----------------------------------------------------------------------------------
# Montagem por ativo
# -----------------------------------------------------------------------------------
def alinhar(f, datas, limite=3):
    """Leva variáveis diárias de mercado para as datas do ativo (câmbio negocia em dias sem pregão)."""
    if f is None:
        return None
    uniao = f.index.union(datas)
    return f.reindex(uniao).ffill(limit=limite).reindex(datas)


def montar_ativo(pregoes, mercado, politica, pesquisas):
    base = V.montar_features(pregoes)
    datas = base.index
    partes = [base, E.features_calendario(datas)[E.FEATURES_CALENDARIO],
              E.features_pesquisas(datas, pesquisas)]
    m = alinhar(mercado, datas)
    if m is not None:
        partes.append(m)
    else:
        partes.append(pd.DataFrame(np.nan, index=datas, columns=V.FEATURES_NOTICIAS))
    p = alinhar(politica, datas)
    if p is not None:
        partes.append(p.fillna(0.0))
    else:
        partes.append(pd.DataFrame(0.0, index=datas, columns=V.FEATURES_POLITICA))
    out = pd.concat(partes, axis=1)
    out.index.name = "Data"
    return out


def main(cfg, ativos=None, coletar_politica=True):
    r = cfg["risco"]
    ativos = ativos or list(r["ativos"])
    from pregoes import baixar_pregoes

    pesquisas = None
    if os.path.exists(r["pesquisas"]):
        pesquisas = E.carregar_pesquisas(r["pesquisas"])
        print(f"[pesquisas] {len(pesquisas)} pesquisas ({E.resumo_pesquisas(pesquisas)})")
    else:
        print(f"[AVISO] {r['pesquisas']} não encontrado: rode coletar_pesquisas.py. "
              "Sem ele, as variáveis de pesquisa ficam zeradas.")

    mercado = noticias_mercado(cfg)

    precos = {}
    for t in ativos:
        try:
            precos[t] = baixar_pregoes(t, r["inicio"], None, cfg["fuso"])
            print(f"[preços] {t}: {len(precos[t])} pregões desde {precos[t].index[0]:%d/%m/%Y}")
        except Exception as e:                    # um ativo com problema não para os demais
            print(f"[AVISO] {t}: {e}")
    if not precos:
        raise SystemExit("Nenhum preço baixado.")

    referencia = precos.get("^BVSP", next(iter(precos.values())))
    politica = None
    try:
        politica, _ = noticias_politicas(cfg, referencia.index, coletar_politica)
    except Exception as e:
        print(f"[AVISO] Notícias políticas indisponíveis ({type(e).__name__}: {e}).")

    for t, df in precos.items():
        base = montar_ativo(df, mercado, politica, pesquisas)
        caminho = os.path.join(r["pasta"], f"base_{slug(t)}.csv")
        salvar_csv(base, caminho, float_format="%.8g")
        print(f"[SALVO] {caminho} ({len(base)} pregões)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gera a base do Termômetro de Risco Eleitoral.")
    ap.add_argument("--ativos", nargs="+")
    ap.add_argument("--sem-politica", action="store_true",
                    help="não coleta notícias políticas (usa as já salvas, se houver)")
    a = ap.parse_args()
    main(copy.deepcopy(CONFIG), a.ativos, coletar_politica=not a.sem_politica)
