"""
Calendário das eleições gerais e variáveis eleitorais diárias.

Todas as variáveis são NEUTRAS em relação a candidatos e partidos: medem quando há
eleição, quão disputada ela está e quanto as pesquisas estão mudando. Assim o modelo
mede a reação do mercado à incerteza eleitoral, sem avaliar quem lidera.

Nenhuma variável usa informação futura:
  - o calendário é conhecido com antecedência (fixado em lei);
  - cada pesquisa só entra no dia em que ficou pública (data de divulgação ou, se não
    houver, fim do campo + 2 dias, uma defasagem conservadora).
"""

import numpy as np
import pandas as pd

# Turnos das eleições gerais (presidente e governadores). Domingos fixados pelo TSE.
ELEICOES = [
    {"ano": 2010, "turno1": "2010-10-03", "turno2": "2010-10-31"},
    {"ano": 2014, "turno1": "2014-10-05", "turno2": "2014-10-26"},
    {"ano": 2018, "turno1": "2018-10-07", "turno2": "2018-10-28"},
    {"ano": 2022, "turno1": "2022-10-02", "turno2": "2022-10-30"},
    {"ano": 2026, "turno1": "2026-10-04", "turno2": "2026-10-25"},
    {"ano": 2030, "turno1": "2030-10-06", "turno2": "2030-10-27"},   # próximo ciclo (previsto)
]
INICIO_CAMPANHA = "08-16"          # propaganda eleitoral permitida a partir de 16 de agosto
INICIO_PRE_CAMPANHA = "05-01"      # período de definição de candidaturas e alianças
DIAS_REACAO = 5                    # pregões após cada turno tratados como reação
DEFASAGEM_DIVULGACAO = 2           # dias entre o fim do campo e a divulgação, se não informada

FEATURES_CALENDARIO = ["prox_eleicao", "pre_campanha", "janela_campanha", "entre_turnos", "pos_turno"]
FEATURES_PESQUISAS = ["n_pesquisas", "competitividade", "choque_pesquisa"]


def eleicoes(ate=None):
    lista = [{**e, "turno1": pd.Timestamp(e["turno1"]), "turno2": pd.Timestamp(e["turno2"]),
              "campanha": pd.Timestamp(f"{e['ano']}-{INICIO_CAMPANHA}"),
              "pre_campanha": pd.Timestamp(f"{e['ano']}-{INICIO_PRE_CAMPANHA}")} for e in ELEICOES]
    if ate is not None:
        lista = [e for e in lista if e["turno1"] <= pd.Timestamp(ate) + pd.Timedelta(days=400)]
    return lista


def proximo_turno(data):
    for e in eleicoes():
        for t in ("turno1", "turno2"):
            if e[t] >= data:
                return e[t]
    return None


def primeiro_pregao_apos(datas, dia):
    pos = datas.searchsorted(dia, side="right")
    return datas[pos] if pos < len(datas) else None


def features_calendario(datas):
    """Variáveis diárias do calendário eleitoral para um índice de pregões."""
    datas = pd.DatetimeIndex(datas)
    f = pd.DataFrame(index=datas, dtype=float)
    dias = []
    for d in datas:
        p = proximo_turno(d)
        dias.append((p - d).days if p is not None else 9999)
    f["dias_ate_turno"] = np.minimum(dias, 9999)
    f["prox_eleicao"] = np.exp(-np.asarray(dias, dtype=float) / 30.0)   # ~1 perto do voto, ~0 longe
    for c in ("pre_campanha", "janela_campanha", "entre_turnos", "pos_turno"):
        f[c] = 0.0
    for e in eleicoes():
        f.loc[(datas >= e["pre_campanha"]) & (datas < e["campanha"]), "pre_campanha"] = 1.0
        f.loc[(datas >= e["campanha"]) & (datas <= e["turno1"]), "janela_campanha"] = 1.0
        f.loc[(datas > e["turno1"]) & (datas <= e["turno2"]), "entre_turnos"] = 1.0
        for t in ("turno1", "turno2"):
            inicio = primeiro_pregao_apos(datas, e[t])
            if inicio is None:
                continue
            pos = datas.get_loc(inicio)
            f.iloc[pos: pos + DIAS_REACAO, f.columns.get_loc("pos_turno")] = 1.0
    return f


def calendario_a_frente(datas, h):
    """
    Calendário eleitoral do período que está sendo previsto: fração dos próximos h pregões
    em cada fase. O calendário é oficial e conhecido com antecedência, então não há vazamento,
    e o modelo "sabe" que o 1º turno cai dentro da semana prevista mesmo na sexta-feira anterior.
    """
    datas = pd.DatetimeIndex(datas)
    extra = pd.bdate_range(datas[-1] + pd.Timedelta(days=1), periods=h + 2)
    f = features_calendario(datas.append(extra))[FEATURES_CALENDARIO]
    frente = f[::-1].rolling(h, min_periods=1).mean()[::-1].shift(-1)
    return frente.reindex(datas)


def janelas_eleitorais(datas, apos_turno2=7):
    """Períodos de campanha (16/ago até o 2º turno + alguns pregões), para avaliação."""
    datas = pd.DatetimeIndex(datas)
    saida = []
    for e in eleicoes():
        fim = primeiro_pregao_apos(datas, e["turno2"])
        if fim is None:
            fim = e["turno2"]
        else:
            pos = min(datas.get_loc(fim) + apos_turno2 - 1, len(datas) - 1)
            fim = datas[pos]
        if e["campanha"] <= datas[-1] and e["turno2"] >= datas[0] - pd.Timedelta(days=3):
            saida.append({"ano": e["ano"], "inicio": e["campanha"], "fim": fim})
    return saida


# -----------------------------------------------------------------------------------
# Pesquisas eleitorais
# -----------------------------------------------------------------------------------
def carregar_pesquisas(caminho):
    """
    Lê o CSV de pesquisas (ver coletar_pesquisas.py ou dados/pesquisas_modelo.csv).
    Colunas: data_fim_campo, [data_divulgacao], ano, turno, instituto, lead.
    lead = diferença, em pontos percentuais, entre o 1º e o 2º colocados.
    """
    p = pd.read_csv(caminho)
    p["data_fim_campo"] = pd.to_datetime(p["data_fim_campo"], errors="coerce")
    if "data_divulgacao" in p.columns:
        p["data_publica"] = pd.to_datetime(p["data_divulgacao"], errors="coerce")
    else:
        p["data_publica"] = pd.NaT
    p["data_publica"] = p["data_publica"].fillna(p["data_fim_campo"] + pd.Timedelta(days=DEFASAGEM_DIVULGACAO))
    p["lead"] = pd.to_numeric(p["lead"], errors="coerce").abs()
    p["turno"] = p["turno"].astype(str).str.extract(r"(\d)")[0]
    p = p.dropna(subset=["data_publica", "lead", "turno"])
    return p.sort_values("data_publica").reset_index(drop=True)


def features_pesquisas(datas, pesquisas, janela_media=14, defasagem_choque=7):
    """
    Variáveis diárias das pesquisas, todas sem identificar candidatos:
      n_pesquisas      log(1 + pesquisas divulgadas nos últimos 7 dias)
      competitividade  exp(-margem/5): ~1 quando o 1º e o 2º estão empatados
      choque_pesquisa  |margem média de hoje - margem média de 7 dias atrás|
    Fora do ano eleitoral (de janeiro até o 2º turno), todas valem 0.
    Antes do 1º turno usam pesquisas de 1º turno; entre os turnos, as de 2º turno.
    """
    datas = pd.DatetimeIndex(datas)
    f = pd.DataFrame(0.0, index=datas, columns=FEATURES_PESQUISAS)
    if pesquisas is None or pesquisas.empty:
        return f
    margem = pd.Series(np.nan, index=datas)
    for e in eleicoes():
        inicio_ano = pd.Timestamp(f"{e['ano']}-01-01")
        janela = (datas >= inicio_ano) & (datas <= e["turno2"])
        if not janela.any():
            continue
        for d in datas[janela]:
            turno = "1" if d <= e["turno1"] else "2"
            recentes = pesquisas[(pesquisas["data_publica"] <= d)
                                 & (pesquisas["data_publica"] > d - pd.Timedelta(days=7))]
            # a mesma pesquisa aparece em vários cenários: conta cada instituto/data uma vez
            n = len(recentes.drop_duplicates(["data_fim_campo", "instituto"]))
            f.at[d, "n_pesquisas"] = np.log1p(n)
            base = pesquisas[(pesquisas["turno"] == turno) & (pesquisas["data_publica"] <= d)
                             & (pesquisas["data_publica"] > d - pd.Timedelta(days=janela_media))
                             & (pesquisas["data_publica"] >= inicio_ano)]
            if len(base):
                margem.at[d] = base["lead"].mean()
        m = margem[janela].ffill(limit=20)
        f.loc[janela, "competitividade"] = np.exp(-m / 5.0).fillna(0.0).values
        anterior = m.shift(5)                     # margem de 5 pregões atrás (~7 dias)
        f.loc[janela, "choque_pesquisa"] = (m - anterior).abs().clip(upper=20).fillna(0.0).values
    return f


def resumo_pesquisas(pesquisas):
    if pesquisas is None or pesquisas.empty:
        return "nenhuma pesquisa carregada"
    por_ano = pesquisas.groupby("ano").size().to_dict()
    return ", ".join(f"{a}: {n}" for a, n in por_ano.items())
