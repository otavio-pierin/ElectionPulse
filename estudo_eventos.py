"""
Estudo de eventos e "beta eleitoral" por ativo.

Três resultados, todos neutros (nenhuma variável identifica candidato ou partido):

1. Beta eleitoral (beta_eleitoral.csv)
   Regressão do log da variância diária no HAR (dia, semana, mês) mais um indicador de
   período eleitoral (16/ago até 5 pregões após o 2º turno) e o choque de pesquisas.
   Erros-padrão de Newey-West. O coeficiente vira "% de volatilidade a mais" na campanha:
   o indicador é propagado pela dinâmica do HAR durante um período eleitoral de duração típica
   e tira-se a média (intervalo de confiança pelo método delta).

2. Eventos de turno (eventos_turnos.csv)
   Para cada eleição, turno e ativo: volatilidade anormal (realizada / esperada pelo HAR
   estimado nos 250 pregões anteriores à campanha) nos pregões [0, +4] após o voto, e retorno
   anormal acumulado (CAR) em [-1, +4] pelo modelo de mercado contra o Ibovespa
   (MacKinlay, 1997). Para o próprio Ibovespa e o câmbio, retorno ajustado pela média.

3. Curva média (curva_eventos.csv)
   Volatilidade anormal média por dia relativo (-20 a +20) ao redor dos turnos, por grupo
   de ativos. É o gráfico "o que costuma acontecer perto do voto".

Uso:
    python estudo_eventos.py
    python estudo_eventos.py --ativos PETR4.SA ITUB4.SA
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import eleicoes as E
from config import CONFIG
from gerar_base_risco import slug

HAR = ["lrv_d", "lrv_w", "lrv_m"]
ESTIMACAO = 250          # pregões da janela de estimação
FOLGA = 20               # pregões entre o fim da estimação e o início da campanha
POS = 5                  # pregões após o 2º turno que contam como período eleitoral


def mqo_hac(y, X, lags=5):
    """MQO com erros-padrão de Newey-West. X já inclui a constante."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = Xu[L:].T @ Xu[:-L]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv * n / (n - k)
    ep = np.sqrt(np.diag(V))
    return b, ep, V, n, 1 - u.var() / y.var()


def periodo_eleitoral(datas):
    datas = pd.DatetimeIndex(datas)
    s = pd.Series(0.0, index=datas)
    for e in E.eleicoes():
        fim = E.primeiro_pregao_apos(datas, e["turno2"])
        if fim is None:
            continue
        pos = min(datas.get_loc(fim) + POS - 1, len(datas) - 1)
        s[(datas >= e["campanha"]) & (datas <= datas[pos])] = 1.0
    return s


def beta_eleitoral(base):
    d = base.copy()
    d["lv"] = np.log(d["var"])
    for c in HAR:
        d[c + "_1"] = d[c].shift(1)       # variáveis até ontem explicam a variância de hoje
    d["eleitoral"] = periodo_eleitoral(d.index)
    d["choque"] = d["choque_pesquisa"].shift(1).fillna(0)
    d = d.dropna(subset=["lv"] + [c + "_1" for c in HAR])
    X = np.column_stack([np.ones(len(d))] + [d[c + "_1"] for c in HAR] + [d["eleitoral"], d["choque"]])
    b, ep, V, n, r2 = mqo_hac(d["lv"].to_numpy(), X, lags=10)
    persist = b[1:4].sum()
    duracao = int(round(d["eleitoral"].sum() / max(1, _n_eleicoes(d.index))))
    lr = efeito_medio(b, duracao)
    # método delta (gradiente numérico) para o intervalo de confiança
    g = np.zeros(len(b))
    for i in range(len(b)):
        bb = b.copy()
        bb[i] += 1e-6
        g[i] = (efeito_medio(bb, duracao) - lr) / 1e-6
    ep_lr = float(np.sqrt(g @ V @ g))
    z = b[4] / ep[4]
    return {
        "beta_curto": b[4], "ep_curto": ep[4], "p_valor": 2 * (1 - stats.norm.cdf(abs(z))),
        "efeito_longo_log": lr, "ep_longo": ep_lr,
        "vol_extra_pct": (np.exp(lr / 2) - 1) * 100,                 # variância -> volatilidade
        "vol_extra_ic95_inf": (np.exp((lr - 1.96 * ep_lr) / 2) - 1) * 100,
        "vol_extra_ic95_sup": (np.exp((lr + 1.96 * ep_lr) / 2) - 1) * 100,
        "coef_choque_pesquisa": b[5], "p_choque": 2 * (1 - stats.norm.cdf(abs(b[5] / ep[5]))),
        "persistencia": persist, "n": n, "r2": r2,
        "dias_eleitorais": int(d["eleitoral"].sum()), "duracao_media": duracao,
        "eleicoes": _n_eleicoes(d.index),
    }


def _n_eleicoes(datas):
    return int(sum(1 for e in E.eleicoes() if datas[0] <= e["turno2"] <= datas[-1]))


def efeito_medio(b, duracao):
    """
    Efeito médio no log da variância ao longo de um período eleitoral típico, propagando o
    indicador pela dinâmica do HAR (o efeito se acumula com a persistência, mas o período é finito).
    """
    x = np.zeros(duracao + 22)
    for t in range(22, len(x)):
        x[t] = (b[1] * x[t - 1] + b[2] * x[t - 5:t].mean() + b[3] * x[t - 22:t].mean() + b[4])
    return float(x[22:].mean())


def har_estimado(base, fim):
    """HAR (previsão de 1 dia do log da variância) estimado até 'fim' (exclusive)."""
    d = base.loc[:fim].iloc[:-1].tail(ESTIMACAO + 1)
    y = np.log(d["var"]).to_numpy()[1:]
    X = np.column_stack([np.ones(len(d) - 1)] + [d[c].to_numpy()[:-1] for c in HAR])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 100:
        return None
    b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    s2 = np.var(y[ok] - X[ok] @ b)
    return b, s2


def vol_anormal(base, coef, idx):
    """log(variância realizada) - log(esperada pelo HAR com informação até a véspera)."""
    b, s2 = coef
    lv = np.log(base["var"].to_numpy())
    X = np.column_stack([np.ones(len(base))] + [base[c].shift(1).to_numpy() for c in HAR])
    esperado = X @ b          # comparação em log: sem correção de viés (E[log] já é a média)
    return pd.Series(lv - esperado, index=base.index).iloc[idx]


def retorno_anormal(ret, mercado, ini_est, fim_est, janela):
    est = pd.concat([ret, mercado], axis=1).iloc[ini_est:fim_est].dropna()
    if mercado is None or len(est) < 100:
        mu = ret.iloc[ini_est:fim_est].mean()
        return ret.iloc[janela] - mu
    beta, alfa = np.polyfit(est.iloc[:, 1], est.iloc[:, 0], 1)
    return ret.iloc[janela] - (alfa + beta * mercado.iloc[janela])


def eventos(base, ret_mercado, ativo_indice):
    datas = base.index
    ret = np.log(base["Fechamento"]).diff()
    linhas, curvas = [], []
    for e in E.eleicoes():
        inicio_camp = E.primeiro_pregao_apos(datas, e["campanha"])
        if inicio_camp is None or e["turno1"] > datas[-1]:
            continue
        pos_camp = datas.get_loc(inicio_camp)
        if pos_camp - FOLGA < ESTIMACAO:
            continue
        corte = datas[pos_camp - FOLGA]
        coef = har_estimado(base, corte)
        if coef is None:
            continue
        ini_est = pos_camp - FOLGA - ESTIMACAO
        for turno in ("turno1", "turno2"):
            dia0 = E.primeiro_pregao_apos(datas, e[turno])
            if dia0 is None:
                continue
            p0 = datas.get_loc(dia0)
            if p0 + 4 >= len(datas):
                continue
            av = vol_anormal(base, coef, slice(p0, p0 + 5))
            mercado = None if ativo_indice else ret_mercado.reindex(datas)
            ar = retorno_anormal(ret, mercado, ini_est, pos_camp - FOLGA, slice(p0 - 1, p0 + 5))
            linhas.append({
                "ano": e["ano"], "turno": 1 if turno == "turno1" else 2, "dia0": dia0.date(),
                "vol_anormal_media_log": float(av.mean()),
                "vol_anormal_pct": float((np.exp(av.mean() / 2) - 1) * 100),
                "vol_dia0_pct": float((np.exp(av.iloc[0] / 2) - 1) * 100),
                "car_pct": float(ar.sum() * 100),
                "retorno_dia0_pct": float(ar.iloc[1] * 100),
            })
            for rel in range(-20, 21):
                p = p0 + rel
                if 0 <= p < len(datas):
                    curvas.append({"ano": e["ano"], "turno": linhas[-1]["turno"], "dia_rel": rel,
                                   "vol_anormal_log": float(vol_anormal(base, coef, [p]).iloc[0])})
    return pd.DataFrame(linhas), pd.DataFrame(curvas)


def main():
    rc = CONFIG["risco"]
    ap = argparse.ArgumentParser(description="Estudo de eventos e beta eleitoral por ativo.")
    ap.add_argument("--ativos", nargs="+", default=list(rc["ativos"]))
    a = ap.parse_args()
    os.makedirs(rc["resultados"], exist_ok=True)

    def ler(t):
        caminho = os.path.join(rc["pasta"], f"base_{slug(t)}.csv")
        return pd.read_csv(caminho, index_col="Data", parse_dates=True) if os.path.exists(caminho) else None

    ibov = ler("^BVSP")
    ret_ibov = np.log(ibov["Fechamento"]).diff() if ibov is not None else None
    betas, evs, curvas = [], [], []
    for t in a.ativos:
        base = ler(t)
        if base is None:
            print(f"[AVISO] base de {t} não encontrada (rode gerar_base_risco.py)")
            continue
        info = rc["ativos"].get(t, {"nome": t, "grupo": "Outro"})
        b = beta_eleitoral(base)
        b.update({"ativo": t, "nome": info["nome"], "grupo": info["grupo"]})
        betas.append(b)
        ev, cv = eventos(base, ret_ibov, ativo_indice=(t in ("^BVSP", "BRL=X") or ret_ibov is None))
        for df in (ev, cv):
            if not df.empty:
                df.insert(0, "ativo", t)
                df.insert(1, "grupo", info["grupo"])
        evs.append(ev)
        curvas.append(cv)
        sig = "*" if b["p_valor"] < 0.05 else " "
        print(f"[{t:9s}] vol. extra na campanha: {b['vol_extra_pct']:+6.1f}% "
              f"(IC95 {b['vol_extra_ic95_inf']:+.1f} a {b['vol_extra_ic95_sup']:+.1f}){sig} | "
              f"{b['eleicoes']} eleições | {len(ev)} eventos de turno")

    tb = pd.DataFrame(betas).sort_values("vol_extra_pct", ascending=False)
    tb.insert(0, "posicao", range(1, len(tb) + 1))
    ev = pd.concat(evs, ignore_index=True)
    cv = pd.concat(curvas, ignore_index=True)
    tb.to_csv(os.path.join(rc["resultados"], "beta_eleitoral.csv"), index=False, float_format="%.6g")
    ev.to_csv(os.path.join(rc["resultados"], "eventos_turnos.csv"), index=False, float_format="%.6g")
    if not cv.empty:
        media = (cv.groupby(["grupo", "dia_rel"])["vol_anormal_log"].agg(["mean", "count", "std"])
                 .reset_index().rename(columns={"mean": "vol_anormal_log", "count": "n"}))
        media["vol_anormal_pct"] = (np.exp(media["vol_anormal_log"] / 2) - 1) * 100
        media.to_csv(os.path.join(rc["resultados"], "curva_eventos.csv"), index=False, float_format="%.6g")
    if not ev.empty:
        print("\nVolatilidade anormal média nos 5 pregões após o voto, por grupo (% acima do esperado):")
        print(ev.groupby(["grupo", "turno"])["vol_anormal_pct"].mean().unstack().round(1).to_string())
    print(f"\n[SALVO] {rc['resultados']}/beta_eleitoral.csv, eventos_turnos.csv, curva_eventos.csv")
    print("* = efeito significativo a 5% (erros de Newey-West). Efeito = média do período eleitoral, propagada pela persistência do HAR.")


if __name__ == "__main__":
    main()
