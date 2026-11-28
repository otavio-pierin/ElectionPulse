"""
Agenda de eventos com data marcada que costumam mexer com o mercado, além das eleições
(eleicoes.py): as reuniões do Copom (Banco Central do Brasil) e do FOMC (Federal Reserve, EUA).

As datas são oficiais e divulgadas com meses de antecedência, então entram no modelo do mesmo
jeito que o calendário eleitoral: pela fração dos próximos h pregões que têm o evento. Não há
vazamento. Só entram as reuniões ordinárias; as extraordinárias não são conhecidas de antemão.

Pregão de impacto de cada evento:
  Copom   a decisão sai depois do fechamento da B3 (por volta das 18h30) -> primeiro pregão seguinte
  FOMC    a decisão sai às 14h de Washington, com a B3 aberta -> o próprio dia (ou o pregão seguinte)
  Turnos  a eleição é num domingo -> primeiro pregão seguinte (como em estudo_eventos.py)

Fontes das datas (data da decisão, último dia da reunião):
  Copom 2009-2026  API de atas do Banco Central: bcb.gov.br/api/servico/sitebcb/copom/atas
  Copom dez/2026 e 2027  calendário divulgado pelo Banco Central (Comunicado nº 45.452, 23/06/2026)
  FOMC  federalreserve.gov/monetarypolicy/fomccalendars.htm e páginas fomchistorical<ano>.htm

Uso:
    python agenda.py               estudo de eventos: volatilidade anormal no pregão de impacto,
                                   comparada com os dias comuns do mesmo dia da semana
    python agenda.py --conferir    compara as datas do Copom com a API do Banco Central
Saída: resultados/risco/agenda_efeitos.csv (um efeito por ativo e tipo de evento)
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import eleicoes as E

COPOM = [
    "2009-01-21", "2009-03-11", "2009-04-29", "2009-06-10", "2009-07-22", "2009-09-02", "2009-10-21", "2009-12-09",
    "2010-01-27", "2010-03-17", "2010-04-28", "2010-06-09", "2010-07-21", "2010-09-01", "2010-10-20", "2010-12-08",
    "2011-01-19", "2011-03-02", "2011-04-20", "2011-06-08", "2011-07-20", "2011-08-31", "2011-10-19", "2011-11-30",
    "2012-01-18", "2012-03-07", "2012-04-18", "2012-05-30", "2012-07-11", "2012-08-29", "2012-10-10", "2012-11-28",
    "2013-01-16", "2013-03-06", "2013-04-17", "2013-05-29", "2013-07-10", "2013-08-28", "2013-10-09", "2013-11-27",
    "2014-01-15", "2014-02-26", "2014-04-02", "2014-05-28", "2014-07-16", "2014-09-03", "2014-10-29", "2014-12-03",
    "2015-01-21", "2015-03-04", "2015-04-29", "2015-06-03", "2015-07-29", "2015-09-02", "2015-10-21", "2015-11-25",
    "2016-01-20", "2016-03-02", "2016-04-27", "2016-06-08", "2016-07-20", "2016-08-31", "2016-10-19", "2016-11-30",
    "2017-01-11", "2017-02-22", "2017-04-12", "2017-05-31", "2017-07-26", "2017-09-06", "2017-10-25", "2017-12-06",
    "2018-02-07", "2018-03-21", "2018-05-16", "2018-06-20", "2018-08-01", "2018-09-19", "2018-10-31", "2018-12-12",
    "2019-02-06", "2019-03-20", "2019-05-08", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-02-05", "2020-03-18", "2020-05-06", "2020-06-17", "2020-08-05", "2020-09-16", "2020-10-28", "2020-12-09",
    "2021-01-20", "2021-03-17", "2021-05-05", "2021-06-16", "2021-08-04", "2021-09-22", "2021-10-27", "2021-12-08",
    "2022-02-02", "2022-03-16", "2022-05-04", "2022-06-15", "2022-08-03", "2022-09-21", "2022-10-26", "2022-12-07",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-21", "2023-08-02", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-08", "2024-06-19", "2024-07-31", "2024-09-18", "2024-11-06", "2024-12-11",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-11-05", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-08-05", "2026-09-16", "2026-11-04", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-16", "2027-08-04", "2027-09-22", "2027-10-27", "2027-12-08",
]

FOMC = [
    "2009-01-28", "2009-03-18", "2009-04-29", "2009-06-24", "2009-08-12", "2009-09-23", "2009-11-04", "2009-12-16",
    "2010-01-27", "2010-03-16", "2010-04-28", "2010-06-23", "2010-08-10", "2010-09-21", "2010-11-03", "2010-12-14",
    "2011-01-26", "2011-03-15", "2011-04-27", "2011-06-22", "2011-08-09", "2011-09-21", "2011-11-02", "2011-12-13",
    "2012-01-25", "2012-03-13", "2012-04-25", "2012-06-20", "2012-08-01", "2012-09-13", "2012-10-24", "2012-12-12",
    "2013-01-30", "2013-03-20", "2013-05-01", "2013-06-19", "2013-07-31", "2013-09-18", "2013-10-30", "2013-12-18",
    "2014-01-29", "2014-03-19", "2014-04-30", "2014-06-18", "2014-07-30", "2014-09-17", "2014-10-29", "2014-12-17",
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17", "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-01-29", "2020-03-18", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-10-27", "2027-11-17",
]

TIPOS = {
    "copom": {"nome": "Copom (Selic)", "datas": COPOM, "apos_fechamento": True},
    "fomc": {"nome": "FOMC (juros nos EUA)", "datas": FOMC, "apos_fechamento": False},
}
FEATURES_AGENDA = ["agenda_copom", "agenda_fomc"]


def eventos():
    """Todos os eventos da agenda, incluindo os marcos eleitorais, em ordem de data."""
    linhas = [{"data": pd.Timestamp(d), "tipo": t, "evento": info["nome"]}
              for t, info in TIPOS.items() for d in info["datas"]]
    for e in E.eleicoes():
        for rotulo, chave, tipo in (("Início da campanha eleitoral", "campanha", "campanha"),
                                    ("1º turno das eleições", "turno1", "turno1"),
                                    ("2º turno das eleições", "turno2", "turno2")):
            linhas.append({"data": pd.Timestamp(e[chave]), "tipo": tipo, "evento": rotulo})
    return pd.DataFrame(linhas).sort_values("data").reset_index(drop=True)


def pregao_de_impacto(datas, dia, apos_fechamento):
    """Primeiro pregão em que o mercado pode reagir ao evento (ou None, se já passou da série)."""
    datas = pd.DatetimeIndex(datas)
    lado = "right" if apos_fechamento else "left"
    pos = datas.searchsorted(pd.Timestamp(dia), side=lado)
    return datas[pos] if pos < len(datas) else None


def features_agenda(datas):
    """1 no pregão de impacto de cada reunião, 0 nos demais."""
    datas = pd.DatetimeIndex(datas)
    f = pd.DataFrame(0.0, index=datas, columns=FEATURES_AGENDA)
    for t, info in TIPOS.items():
        for d in info["datas"]:
            p = pregao_de_impacto(datas, d, info["apos_fechamento"])
            # um evento muito antes do início da série cairia no primeiro pregão: descarta
            if p is not None and (p - pd.Timestamp(d)).days <= 7:
                f.at[p, f"agenda_{t}"] = 1.0
    return f


def agenda_a_frente(datas, h):
    """
    Fração dos próximos h pregões com cada evento. Como em eleicoes.calendario_a_frente, os
    pregões futuros são aproximados por dias úteis, porque o modelo precisa do valor no último dia.
    """
    datas = pd.DatetimeIndex(datas)
    extra = pd.bdate_range(datas[-1] + pd.Timedelta(days=1), periods=h + 2)
    f = features_agenda(datas.append(extra))
    frente = f[::-1].rolling(h, min_periods=1).mean()[::-1].shift(-1)
    return frente.reindex(datas)


def proximos(hoje=None, dias=120, datas_pregao=None):
    """Eventos dos próximos 'dias' dias, com quantos dias faltam e o pregão em que o mercado reage."""
    hoje = pd.Timestamp(hoje or pd.Timestamp.today().normalize())
    ev = eventos()
    ev = ev[(ev["data"] >= hoje) & (ev["data"] <= hoje + pd.Timedelta(days=dias))].copy()
    ev["dias"] = (ev["data"] - hoje).dt.days
    futuro = pd.bdate_range(hoje, hoje + pd.Timedelta(days=dias + 10))
    if datas_pregao is not None:
        futuro = pd.DatetimeIndex(datas_pregao).append(futuro[futuro > pd.DatetimeIndex(datas_pregao)[-1]])

    def impacto(r):
        apos = TIPOS[r["tipo"]]["apos_fechamento"] if r["tipo"] in TIPOS else True
        return pregao_de_impacto(futuro, r["data"], apos)
    if ev.empty:
        ev["pregao_impacto"] = pd.Series(dtype="datetime64[ns]")
        return ev.reset_index(drop=True)
    ev["pregao_impacto"] = ev.apply(impacto, axis=1)
    return ev.sort_values(["data", "pregao_impacto"]).reset_index(drop=True)


def proximo(hoje=None):
    """Próximo dia com evento; se houver mais de um no mesmo dia (ex.: Copom e FOMC), junta os nomes."""
    ev = proximos(hoje, dias=400)
    if ev.empty:
        return None
    dia = ev[ev["data"] == ev["data"].iloc[0]]
    nomes = list(dict.fromkeys(dia["evento"]))
    return {"data": dia["data"].iloc[0], "dias": int(dia["dias"].iloc[0]),
            "evento": " e ".join(nomes), "tipos": list(dia["tipo"]),
            "pregao_impacto": dia["pregao_impacto"].min()}


# -----------------------------------------------------------------------------------
# Estudo de eventos: o risco sobe no pregão de impacto?
# -----------------------------------------------------------------------------------
HAR = ["lrv_d", "lrv_w", "lrv_m"]
JANELA = 250        # pregões usados para estimar o HAR antes de cada evento


def _har_antes(lv, X, pos):
    """HAR (log da variância de amanhã) estimado nos JANELA pregões anteriores à posição 'pos'."""
    ini = max(0, pos - JANELA)
    y, Xe = lv[ini + 1:pos], X[ini:pos - 1]
    ok = np.isfinite(y) & np.isfinite(Xe).all(axis=1)
    if ok.sum() < 100:
        return None
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), Xe[ok]]), y[ok], rcond=None)
    return b


def anormal_diario(base):
    """
    Volatilidade anormal de cada pregão: log da variância do dia menos o log esperado por um
    HAR estimado só com os 250 pregões anteriores (NaN quando não há histórico suficiente).
    """
    lv = np.log(base["var"].to_numpy(float))
    X = base[HAR].to_numpy(float)
    saida = np.full(len(base), np.nan)
    for pos in range(JANELA, len(base)):
        if not (np.isfinite(lv[pos]) and np.isfinite(X[pos - 1]).all()):
            continue
        b = _har_antes(lv, X, pos)
        if b is not None:
            saida[pos] = lv[pos] - (b[0] + X[pos - 1] @ b[1:])
    return pd.Series(saida, index=base.index)


def _pct(x):
    """Média do log da variância -> % de volatilidade acima do esperado."""
    return float((np.exp(x / 2) - 1) * 100)


def efeitos(base):
    """
    Volatilidade anormal no pregão de impacto de cada tipo de evento, comparada com os pregões
    comuns do mesmo dia da semana (placebo). O placebo controla efeitos do calendário que não
    têm a ver com o evento: no câmbio, por exemplo, as quintas-feiras comuns já são mais agitadas,
    e o Copom quase sempre cai numa quinta. Teste de Welch, unilateral (H1: risco maior no evento).
    """
    datas = base.index
    anormal = anormal_diario(base)
    tipos = {t: (info["datas"], info["apos_fechamento"]) for t, info in TIPOS.items()}
    for chave in ("turno1", "turno2"):
        tipos[chave] = ([str(e[chave].date()) for e in E.eleicoes()], True)
    impacto = {}
    for tipo, (lista, apos) in tipos.items():
        dias = []
        for d in lista:
            p = pregao_de_impacto(datas, d, apos)
            if p is not None and (p - pd.Timestamp(d)).days <= 7:
                dias.append(p)
        impacto[tipo] = pd.DatetimeIndex(dias)
    com_evento = pd.DatetimeIndex(sorted(set().union(*[set(v) for v in impacto.values()])))
    linhas = []
    for tipo, dias in impacto.items():
        a = anormal.reindex(dias).dropna().to_numpy()
        if len(a) < 3:
            continue
        semana = set(dias.dayofweek)
        comuns = anormal[anormal.index.dayofweek.isin(list(semana)) & ~anormal.index.isin(com_evento)].dropna()
        t, p_bi = stats.ttest_ind(a, comuns.to_numpy(), equal_var=False)
        linhas.append({
            "tipo": tipo, "eventos": len(a),
            "vol_anormal_pct": _pct(a.mean()),
            "mediana_pct": _pct(np.median(a)),
            "frac_acima": float((a > 0).mean()),
            "placebo_pct": _pct(comuns.mean()), "dias_placebo": len(comuns),
            "efeito_pct": _pct(a.mean() - comuns.mean()),             # evento menos dia comum
            "t": float(t), "p_valor": float(p_bi / 2 if t > 0 else 1 - p_bi / 2),
        })
    return pd.DataFrame(linhas)


def conferir_copom():
    """Compara a lista do Copom com a API de atas do Banco Central (reuniões já realizadas)."""
    import requests
    url = "https://www.bcb.gov.br/api/servico/sitebcb/copom/atas"
    r = requests.get(url, params={"quantidade": 400}, timeout=60)
    r.raise_for_status()
    api = {x["dataReferencia"] for x in r.json()["conteudo"] if x["dataReferencia"] >= "2009"}
    lista = {d for d in COPOM if d <= max(api)}
    print(f"[Copom] {len(api)} reuniões na API desde 2009, {len(lista)} na lista até {max(api)}")
    for d in sorted(api - lista):
        print(f"   falta na lista: {d}")
    for d in sorted(lista - api):
        print(f"   na lista, mas não na API: {d}")
    if api == lista:
        print("   as datas conferem")


def main():
    from config import CONFIG
    from gerar_base_risco import slug

    rc = CONFIG["risco"]
    ap = argparse.ArgumentParser(description="Agenda de eventos (Copom, FOMC, eleições) e estudo de eventos.")
    ap.add_argument("--ativos", nargs="+", default=list(rc["ativos"]))
    ap.add_argument("--conferir", action="store_true", help="confere as datas do Copom com o Banco Central")
    a = ap.parse_args()
    if a.conferir:
        conferir_copom()
        return

    tabelas = []
    for t in a.ativos:
        caminho = os.path.join(rc["pasta"], f"base_{slug(t)}.csv")
        if not os.path.exists(caminho):
            print(f"[AVISO] {caminho} não encontrado (rode gerar_base_risco.py)")
            continue
        ef = efeitos(pd.read_csv(caminho, index_col="Data", parse_dates=True))
        info = rc["ativos"].get(t, {"nome": t, "grupo": "Outro"})
        ef.insert(0, "ativo", t)
        ef.insert(1, "nome", info["nome"])
        ef.insert(2, "grupo", info["grupo"])
        tabelas.append(ef)
    if not tabelas:
        raise SystemExit("Nenhuma base encontrada.")
    res = pd.concat(tabelas, ignore_index=True)
    os.makedirs(rc["resultados"], exist_ok=True)
    saida = os.path.join(rc["resultados"], "agenda_efeitos.csv")
    res.to_csv(saida, index=False, float_format="%.6g")
    tab = res.pivot_table(index="nome", columns="tipo", values="efeito_pct").round(1)
    sig = res.pivot_table(index="nome", columns="tipo", values="p_valor")
    print("Volatilidade a mais no pregão do evento, em relação aos dias comuns do mesmo dia da semana (%), "
          "* = p < 0,05:")
    print(tab.astype(str).where(sig >= 0.05, tab.astype(str) + "*").to_string())
    print(f"\n[SALVO] {saida}")


if __name__ == "__main__":
    main()
