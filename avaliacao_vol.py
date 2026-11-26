"""
Métricas para previsão de volatilidade.

  RMSE (p.p.)   erro da volatilidade anualizada prevista, em pontos percentuais
  QLIKE         perda padrão para variância (Patton, 2011): penaliza mais subestimar o risco;
                é robusta ao ruído da medida de volatilidade. Quanto menor, melhor
  R² (log)      fração da variação do log da volatilidade futura explicada fora da amostra
  Diebold-Mariano  testa se a perda de um modelo é menor que a de outro; usa variância de
                Newey-West, porque com horizonte h as previsões de dias vizinhos se sobrepõem
  Acurácia de regime  acerto em "volatilidade acima ou abaixo da mediana do último ano"
"""

import numpy as np
from scipy import stats

from volatilidade import anualizar


def qlike(real, prev):
    r = np.asarray(real) / np.asarray(prev)
    return r - np.log(r) - 1


def metricas(real_var, prev_var, limiar=None, passo=1):
    real_var, prev_var = np.asarray(real_var, float), np.asarray(prev_var, float)
    ok = np.isfinite(real_var) & np.isfinite(prev_var) & (prev_var > 0)
    real_var, prev_var = real_var[ok], prev_var[ok]
    y, p = np.log(real_var), np.log(prev_var)
    m = {
        "n": int(ok.sum()),
        "rmse_vol_pp": float(np.sqrt(np.mean((anualizar(prev_var) - anualizar(real_var)) ** 2))),
        "qlike": float(np.mean(qlike(real_var, prev_var))),
        "r2_log": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
        "vies_pct": float((np.mean(anualizar(prev_var)) / np.mean(anualizar(real_var)) - 1) * 100),
    }
    if limiar is not None:
        lim = np.asarray(limiar, float)[ok]
        v = np.isfinite(lim)
        real_alto, prev_alto = real_var[v] > lim[v], prev_var[v] > lim[v]
        acc = float(np.mean(real_alto == prev_alto))
        base = float(max(real_alto.mean(), 1 - real_alto.mean()))
        sub = np.arange(v.sum()) % passo == 0          # dias sem sobreposição
        acertos = int(np.sum((real_alto == prev_alto)[sub]))
        m.update({
            "acuracia_regime": acc,
            "baseline_regime": base,
            "p_regime": float(stats.binomtest(acertos, int(sub.sum()), base, alternative="greater").pvalue),
            "auc_regime": float(_auc(real_alto, np.log(prev_var[v]) - np.log(lim[v]))),
        })
    return m


def _auc(y, s):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    ordem = stats.rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return (ordem[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def diebold_mariano(perda_ref, perda_mod, h=1):
    """
    H1: o modelo tem perda média MENOR que a referência. Retorna (estatística, p-valor).
    Variância de longo prazo de Newey-West com h defasagens e correção de Harvey,
    Leybourne e Newbold (1997) para amostras pequenas.
    """
    d = np.asarray(perda_ref, float) - np.asarray(perda_mod, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 20:
        return np.nan, np.nan
    dc = d - d.mean()
    lags = max(int(h), 1)
    var = np.sum(dc ** 2) / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        var += 2 * w * np.sum(dc[k:] * dc[:-k]) / n
    if var <= 0:
        return np.nan, np.nan
    estat = d.mean() / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    estat *= hln
    return float(estat), float(1 - stats.t.cdf(estat, df=n - 1))
