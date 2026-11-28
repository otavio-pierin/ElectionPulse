"""
Medidas de volatilidade e variáveis dos modelos de risco.

Volatilidade diária (variância realizada estimada só com dados diários OHLC):
    var_t = ln(A_t / F_{t-1})^2                                  (salto da noite)
          + 0,5 ln(Max_t / Min_t)^2 - (2 ln 2 - 1) ln(F_t / A_t)^2  (Garman-Klass, intradiário)
Os preços são ajustados por proventos antes do cálculo. Quando o OHLC do dia é inválido
(máxima = mínima, zeros), usa o retorno ao quadrado.

Alvo de previsão no horizonte h:
    y_t = ln( média de var_{t+1}, ..., var_{t+h} )
O modelo prevê o logaritmo; a variância prevista volta à escala original com correção de
viés (ver modelos_vol.py).
"""

import numpy as np
import pandas as pd

PISO_VAR = 1e-8                   # evita log(0) em dias sem oscilação registrada
MAX_DIAS_ENTRE_PREGOES = 7        # feriados longos (Carnaval, fim de ano) ficam abaixo disso

FEATURES_HAR = ["lrv_d", "lrv_w", "lrv_m"]
FEATURES_PRECO = ["lrv_q", "lrv_l1", "lrv_l2", "lrv_l3", "lrv_l4", "r", "r_neg", "vol_var"]
FEATURES_NOTICIAS = ["not_sent", "not_sent_mm5", "not_log_n", "not_prop_neg"]
FEATURES_POLITICA = ["pol_log_n", "pol_sent", "pol_prop_neg"]


def ohlc_ajustado(df):
    fator = (df["Fechamento_Ajustado"] / df["Fechamento"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return (df["Abertura"] * fator, df["Maxima"] * fator, df["Minima"] * fator,
            df["Fechamento_Ajustado"])


def variancia_diaria(df):
    a, mx, mn, f = ohlc_ajustado(df)
    f_ant = f.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        noite = np.log(a / f_ant) ** 2
        gk = 0.5 * np.log(mx / mn) ** 2 - (2 * np.log(2) - 1) * np.log(f / a) ** 2
        r2 = np.log(f / f_ant) ** 2
    # Depois de um buraco longo na série (dias sem negociação removidos em pregoes.py), o
    # "salto da noite" acumularia semanas de variação num dia só: ele é ignorado nesse dia.
    buraco = pd.Series(df.index, index=df.index).diff().dt.days > MAX_DIAS_ENTRE_PREGOES
    noite = noite.mask(buraco, 0.0)
    r2 = r2.mask(buraco)
    valido =(a > 0) & (mx > 0) & (mn > 0) & (f > 0) & (mx > mn) & (mx >= np.maximum(a, f) * 0.999) \
        & (mn <= np.minimum(a, f) * 1.001)
    var = (noite.fillna(0) + gk).where(valido, r2)
    return var.clip(lower=PISO_VAR)


def anualizar(var):
    """Variância diária -> volatilidade anualizada em %. Mantém o índice de uma Series."""
    if isinstance(var, (pd.Series, pd.DataFrame)):
        return np.sqrt(252 * var.astype(float)) * 100
    return np.sqrt(252 * np.asarray(var, dtype=float)) * 100


def montar_features(pregoes, horizontes=(5, 20)):
    """Variáveis de preço e alvos de volatilidade para um ativo."""
    d = pd.DataFrame(index=pregoes.index)
    var = variancia_diaria(pregoes)
    d["var"] = var
    d["lrv_d"] = np.log(var)
    d["lrv_w"] = np.log(var.rolling(5).mean())
    d["lrv_m"] = np.log(var.rolling(22).mean())
    d["lrv_q"] = np.log(var.rolling(66).mean())
    for k in range(1, 5):
        d[f"lrv_l{k}"] = d["lrv_d"].shift(k)
    r = np.log(pregoes["Fechamento_Ajustado"]).diff()
    d["r"] = r
    d["r_neg"] = r.clip(upper=0)                          # efeito alavancagem: quedas elevam a volatilidade
    vol = pregoes["Volume"].replace(0, np.nan)
    d["vol_var"] = np.log(vol).diff().clip(-3, 3).fillna(0.0)
    d["Fechamento"] = pregoes["Fechamento"]
    for h in horizontes:
        futuro = var[::-1].rolling(h).mean()[::-1].shift(-1)      # média de t+1 ... t+h
        d[f"var_fut_h{h}"] = futuro
        d[f"y_h{h}"] = np.log(futuro)
        passado = var.rolling(h).mean()
        d[f"var_pass_h{h}"] = passado
        # limiar de "risco alto": mediana do último ano da mesma medida (só passado)
        d[f"limiar_h{h}"] = passado.rolling(252, min_periods=126).median()
    return d.replace([np.inf, -np.inf], np.nan)


def features_noticias(base_diaria, prefixo):
    """Converte o sentimento agregado por pregão (gerar_base.py) nas variáveis dos modelos."""
    b = base_diaria
    f = pd.DataFrame(index=b.index)
    f[f"{prefixo}_sent"] = b["Sent_Ponderado"]
    f[f"{prefixo}_log_n"] = np.log1p(b["N_Noticias"])
    f[f"{prefixo}_prop_neg"] = b["Prop_Negativas"]
    if prefixo == "not":
        f["not_sent_mm5"] = b["Sent_Ponderado"].rolling(5, min_periods=1).mean()
    return f
