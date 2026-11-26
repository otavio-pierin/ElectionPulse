"""
Camada de serviço do Termômetro de Risco Eleitoral (usada por app_risco.py).

Lê as bases de dados/risco/ e os resultados de resultados/risco/, ajusta o modelo escolhido
com todo o histórico disponível e calcula, para o último pregão:
  - a volatilidade prevista para os próximos h pregões (anualizada, em %);
  - a parcela eleitoral: previsão com as variáveis eleitorais reais menos a previsão
    "como se não houvesse eleição" (mesmas variáveis, eleitorais zeradas);
  - o termômetro: percentil da previsão no histórico do próprio ativo (0 = calmo, 100 = extremo);
  - cenários: a mesma previsão com o calendário eleitoral simulado (campanha, entre turnos, pós-turno).
Também monta ranking, risco de carteira, linha do tempo e lista de notícias políticas.
"""

import os
import sqlite3

import numpy as np
import pandas as pd

import eleicoes as E
import volatilidade as V
from config import CONFIG
from gerar_base_risco import slug
from main_risco import CAMADAS, ELEITORAIS, SELETIVAS, preparar, sensivel
from modelos_vol import MODELOS

RC = CONFIG["risco"]
CENARIOS = {                     # calendário dos próximos h pregões em cada cenário
    "Sem eleição": {},
    "Campanha": {"janela_campanha": 1.0, "prox_eleicao": np.exp(-25 / 30)},
    "Semana após o 1º turno": {"entre_turnos": 1.0, "pos_turno": 1.0, "prox_eleicao": np.exp(-20 / 30)},
    "Entre turnos": {"entre_turnos": 1.0, "prox_eleicao": np.exp(-10 / 30)},
    "Semana após o 2º turno": {"pos_turno": 1.0, "prox_eleicao": 0.0},
}


# -----------------------------------------------------------------------------------
# Leitura
# -----------------------------------------------------------------------------------
def ativos():
    return RC["ativos"]


def caminho_base(ticker):
    return os.path.join(RC["pasta"], f"base_{slug(ticker)}.csv")


def ler_base(ticker):
    c = caminho_base(ticker)
    return pd.read_csv(c, index_col="Data", parse_dates=True) if os.path.exists(c) else None


def ler_resultado(nome):
    c = os.path.join(RC["resultados"], nome)
    return pd.read_csv(c) if os.path.exists(c) else None


def ler_previsoes(ticker, h, coluna):
    """Série de previsões fora da amostra; entre os experimentos salvos, usa o de teste mais longo."""
    import glob
    melhor = None
    for c in glob.glob(os.path.join(RC["resultados"], f"previsoes_{slug(ticker)}_h{h}_*.csv")):
        df = pd.read_csv(c, index_col=0, parse_dates=True)
        if coluna in df:
            s = df[coluna].dropna()
            if melhor is None or len(s) > len(melhor):
                melhor = s
    return melhor


def bases_disponiveis():
    return [t for t in RC["ativos"] if os.path.exists(caminho_base(t))]


# -----------------------------------------------------------------------------------
# Previsão atual
# -----------------------------------------------------------------------------------
def camada_utilizavel(base, camada):
    """Se as notícias de mercado não estão atualizadas no último pregão, usa a camada sem notícias."""
    ultima = base.iloc[-1]
    if ultima[CAMADAS[camada]].notna().all():
        return camada
    alternativas = {"eleicoes": "preco_eleicoes", "calendario": "preco_calendario", "noticias": "preco"}
    if camada in alternativas:
        alternativa = alternativas[camada]
        if ultima[CAMADAS[alternativa]].notna().all():
            return alternativa
    return None


def ajustar(base, camada, modelo="linear", h=5, val=252, seed=42):
    cols = CAMADAS[camada]
    F = base[cols].to_numpy(float)
    y = base[f"y_h{h}"].to_numpy(float)
    ok = np.isfinite(F).all(axis=1)
    treino = np.where(ok & np.isfinite(y))[0]
    m = MODELOS[modelo](seed=seed)
    m.purga = h
    m.fit(F, y, treino, treino[-val:])
    return m, cols


def prever(m, linha_df):
    F = linha_df.to_numpy(float)
    return float(V.anualizar(m.prever_variancia(F, np.arange(len(F))))[-1])


def percentil(serie_hist, valor):
    s = np.asarray(serie_hist, float)
    s = s[np.isfinite(s)]
    return float((s < valor).mean() * 100) if len(s) else np.nan


def previsao_atual(ticker, camada="sel_preco_calendario", modelo="linear", h=5):
    base = ler_base(ticker)
    if base is None:
        return None
    base = preparar(base, h)
    eh_sensivel = sensivel(base)
    pedida = camada
    if camada in SELETIVAS:                       # calendário só se o ativo for sensível
        camada = SELETIVAS[camada][0] if eh_sensivel else SELETIVAS[camada][1]
    c = camada_utilizavel(base, camada)
    if c is None:
        return None
    m, cols = ajustar(base, c, modelo, h)
    ultima = base[cols].iloc[[-1]]
    vol = prever(m, ultima)
    cf = ultima.copy()
    for f in ELEITORAIS:
        if f in cf:
            cf[f] = 0.0
    vol_sem = prever(m, cf) if any(f in cols for f in ELEITORAIS) else vol
    historico = V.anualizar(base[f"var_pass_h{h}"])
    cen = {}
    for nome, valores in CENARIOS.items():
        x = cf.copy()
        for f, v in valores.items():
            if f in x:
                x[f] = v
        if "competitividade" in x and nome != "Sem eleição":
            x["competitividade"] = np.exp(-5 / 5)          # disputa acirrada (5 p.p.), sem lado
            x["n_pesquisas"] = np.log1p(4)
        cen[nome] = prever(m, x) if any(f in cols for f in ELEITORAIS) else vol
    info = RC["ativos"].get(ticker, {"nome": ticker, "grupo": "Outro"})
    return {
        "ticker": ticker, "nome": info["nome"], "grupo": info["grupo"], "data": base.index[-1],
        "camada": c, "camada_pedida": pedida, "sensivel": eh_sensivel, "modelo": modelo, "h": h,
        "vol_prevista": vol, "vol_sem_eleicao": vol_sem, "parcela_eleitoral": vol - vol_sem,
        "vol_recente": float(V.anualizar(base[f"var_pass_h{h}"].iloc[-1])),
        "mediana_ano": float(V.anualizar(base[f"limiar_h{h}"].iloc[-1])),
        "termometro": percentil(historico, vol),
        "cenarios": cen,
        "fechamento": float(base["Fechamento"].iloc[-1]),
    }


def nivel(termometro):
    if termometro < 40:
        return "Baixo", "#1B7F5B"
    if termometro < 70:
        return "Moderado", "#C9A227"
    if termometro < 90:
        return "Alto", "#D9822B"
    return "Extremo", "#B3392F"


def ranking(camada="sel_preco_calendario", modelo="linear", h=5):
    linhas = []
    betas = ler_resultado("beta_eleitoral.csv")
    for t in bases_disponiveis():
        p = previsao_atual(t, camada, modelo, h)
        if p is None:
            continue
        linha = {k: p[k] for k in ("ticker", "nome", "grupo", "vol_prevista", "vol_sem_eleicao",
                                   "parcela_eleitoral", "termometro", "vol_recente")}
        linha["estresse_campanha"] = p["cenarios"]["Campanha"] - p["cenarios"]["Sem eleição"]
        if betas is not None and t in set(betas["ativo"]):
            b = betas.set_index("ativo").loc[t]
            linha.update({"beta_eleitoral_pct": b["vol_extra_pct"], "beta_p": b["p_valor"],
                          "beta_ic_inf": b["vol_extra_ic95_inf"], "beta_ic_sup": b["vol_extra_ic95_sup"]})
        linhas.append(linha)
    return pd.DataFrame(linhas)


# -----------------------------------------------------------------------------------
# Carteira
# -----------------------------------------------------------------------------------
def correlacoes(tickers, janela=126):
    rets = {}
    for t in tickers:
        b = ler_base(t)
        if b is not None:
            rets[t] = np.log(b["Fechamento"]).diff()
    df = pd.DataFrame(rets).dropna().tail(janela)
    return df.corr()


def risco_carteira(pesos, camada="sel_preco_calendario", modelo="linear", h=5, prev=None):
    """
    Volatilidade da carteira = sqrt(w' D C D w): D = volatilidades previstas por ativo,
    C = correlação dos retornos nos últimos 6 meses. A parcela eleitoral é a diferença para a
    mesma conta com as volatilidades "sem eleição". Contribuição de risco de cada ativo:
    w_i (Σ w)_i / σ_carteira (soma 100%).
    """
    pesos = {t: w for t, w in pesos.items() if w > 0}
    if not pesos:
        return None
    tot = sum(pesos.values())
    tickers = list(pesos)
    prev = prev or {t: previsao_atual(t, camada, modelo, h) for t in tickers}
    tickers = [t for t in tickers if prev.get(t)]
    w = np.array([pesos[t] / tot for t in tickers])
    C = correlacoes(tickers).reindex(index=tickers, columns=tickers).fillna(0).to_numpy().copy()
    np.fill_diagonal(C, 1.0)

    def vol(chave):
        d = np.array([prev[t][chave] for t in tickers])
        S = np.outer(d, d) * C
        return float(np.sqrt(w @ S @ w)), S

    v, S = vol("vol_prevista")
    v0, _ = vol("vol_sem_eleicao")
    contrib = w * (S @ w) / v ** 2
    cenarios = {}
    for nome in CENARIOS:
        d = np.array([prev[t]["cenarios"][nome] for t in tickers])
        cenarios[nome] = float(np.sqrt(w @ (np.outer(d, d) * C) @ w))
    return {"vol": v, "vol_sem_eleicao": v0, "parcela_eleitoral": v - v0, "cenarios": cenarios,
            "contribuicao": pd.DataFrame({"ticker": tickers, "peso": w, "contribuicao": contrib,
                                          "vol_ativo": [prev[t]["vol_prevista"] for t in tickers],
                                          "parcela_ativo": [prev[t]["parcela_eleitoral"] for t in tickers]})}


# -----------------------------------------------------------------------------------
# Linha do tempo, eventos e notícias
# -----------------------------------------------------------------------------------
def calendario():
    linhas = []
    for e in E.eleicoes():
        for rotulo, d in (("Início da pré-campanha", e["pre_campanha"]), ("Início da campanha", e["campanha"]),
                          ("1º turno", e["turno1"]), ("2º turno", e["turno2"])):
            linhas.append({"ano": e["ano"], "evento": rotulo, "data": pd.Timestamp(d)})
    return pd.DataFrame(linhas)


def proximo_evento(hoje=None):
    hoje = pd.Timestamp(hoje or pd.Timestamp.today().normalize())
    cal = calendario()
    futuro = cal[cal["data"] >= hoje].sort_values("data")
    if futuro.empty:
        return None
    r = futuro.iloc[0]
    return {"evento": r["evento"], "ano": int(r["ano"]), "data": r["data"], "dias": int((r["data"] - hoje).days)}


def pesquisas():
    if not os.path.exists(RC["pesquisas"]):
        return None
    return E.carregar_pesquisas(RC["pesquisas"])


def noticias_politicas(limite=50, inicio=None):
    """Manchetes políticas mais recentes já pontuadas pelo FinBERT (sem filtrar por candidato)."""
    if not os.path.exists(RC["banco_politica"]):
        return pd.DataFrame()
    con = sqlite3.connect(RC["banco_politica"])
    try:
        q = ("SELECT data_efetiva, veiculo, titulo, url, score, prob_neg FROM noticias "
             "WHERE score IS NOT NULL")
        par = []
        if inicio is not None:
            q += " AND data_efetiva >= ?"
            par.append(str(pd.Timestamp(inicio).date()))
        q += " ORDER BY datahora_utc DESC LIMIT ?"
        par.append(int(limite))
        return pd.read_sql_query(q, con, params=par)
    finally:
        con.close()


def atualizar_dados(coletar_politica=True):
    """Baixa preços, coleta notícias políticas e regrava as bases (pode levar alguns minutos)."""
    import copy
    import gerar_base_risco
    gerar_base_risco.main(copy.deepcopy(CONFIG), coletar_politica=coletar_politica)
