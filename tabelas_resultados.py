"""
Gera as tabelas de resultados do README a partir dos CSVs de resultados/risco/.

Lê metricas_<tag>_h<h>.csv (métricas por ativo, saída de main_risco.py), beta_eleitoral.csv
(saída de estudo_eventos.py) e agenda_efeitos.csv (saída de agenda.py) e imprime as tabelas
em Markdown, no mesmo formato do README.
As médias são refeitas a partir das métricas por ativo, o que permite excluir ativos com
dados inválidos (--excluir) sem rodar o walk-forward de novo.

Uso:
    python tabelas_resultados.py                                   (experimento "camadas", h = 5)
    python tabelas_resultados.py --tag longo
    python tabelas_resultados.py --tag agenda                      (camadas com Copom e FOMC)
    python tabelas_resultados.py --beta                            (tabela do beta eleitoral)
    python tabelas_resultados.py --agenda                          (efeito de cada evento da agenda)
    python tabelas_resultados.py --tag longo --excluir PETR4.SA    (refaz as médias sem um ativo)
"""

import argparse
import os

import numpy as np
import pandas as pd

from config import CONFIG

RC = CONFIG["risco"]
SIG = 0.05


def br(x, casas=3):
    if not np.isfinite(x):
        return "–"
    return f"{x:.{casas}f}".replace("-", "−").replace(".", ",")


def br_sinal(x, casas=1):
    if not np.isfinite(x):
        return "–"
    return ("+" if x >= 0 else "−") + br(abs(x), casas)


def nome_curto(rotulo, com_noticias=False):
    """'+ calendário eleitoral (sem notícias) · GBM' -> '+ calendário eleitoral · GBM'."""
    if com_noticias:          # as duas versões estão na tabela: mantém a marca "sem notícias"
        return rotulo.replace("Linear (HAR-X)", "Linear")
    for trecho in (" (sem notícias de mercado)", " (pré-teste, sem notícias)", " (sem notícias)"):
        rotulo = rotulo.replace(trecho, " (pré-teste)" if "pré-teste" in trecho else "")
    return rotulo.replace("Linear (HAR-X)", "Linear")


def resumir(det):
    """Média entre ativos por modelo, como main_risco.resumir, mais contagens de significância."""
    linhas = []
    for (escopo, combo), g in det.groupby(["escopo", "combo"], sort=False):
        linhas.append({
            "escopo": escopo, "combo": combo, "rotulo": g["rotulo"].iloc[0], "ativos": g["ativo"].nunique(),
            "qlike": g["qlike"].mean(), "rmse": g["rmse_vol_pp"].mean(), "r2": g["r2_log"].mean(),
            "acc": g["acuracia_regime"].mean(), "base": g["baseline_regime"].mean(),
            "acc_sig": int((g["p_regime"] < SIG).sum()),
            "melhor_har": int((g["p_vs_har"] < SIG).sum()) if "p_vs_har" in g else 0,
            "melhor_ant": int((g["p_vs_anterior"] < SIG).sum()) if "p_vs_anterior" in g else 0,
            "ganho_ant": g["ganho_qlike_vs_anterior_pct"].mean() if "ganho_qlike_vs_anterior_pct" in g else np.nan,
            "tem_har": "p_vs_har" in g and g["p_vs_har"].notna().any(),
            "tem_ant": "p_vs_anterior" in g and g["p_vs_anterior"].notna().any(),
        })
    return pd.DataFrame(linhas)


def tabela_modelos(r, escopo):
    r = r[r["escopo"] == escopo].copy()
    har = r.loc[r["combo"] == "har", "qlike"]
    q_har = har.iloc[0] if len(har) else np.nan
    melhor = r["qlike"].min()
    com_noticias = r["combo"].str.startswith("noticias").any()
    n = int(r["ativos"].max())
    linhas = ["| Modelo | QLIKE | Ganho sobre o HAR | RMSE (p.p.) | R² (log) | Acurácia de regime "
              "| Ganho sobre a base (p.p.) | Ativos com acurácia significativa | Melhor que o HAR (DM) "
              "| Melhor que a camada anterior (DM) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in r.iterrows():
        nome = nome_curto(x["rotulo"], com_noticias)
        destaque = x["qlike"] == melhor
        q = f"**{br(x['qlike'])}**" if destaque else br(x["qlike"])
        nome = f"**{nome}**" if destaque else nome
        ganho_har = "–" if x["combo"] == "har" else f"{br_sinal((1 - x['qlike'] / q_har) * 100)}%"
        dm_har = f"{x['melhor_har']}/{n}" if x["tem_har"] else "–"
        dm_ant = (f"{x['melhor_ant']}/{n} ({br_sinal(x['ganho_ant'])}%)" if x["tem_ant"] else "–")
        linhas.append(
            f"| {nome} | {q} | {ganho_har} | {br(x['rmse'], 1)} | {br(x['r2'], 2)} | {br(x['acc'] * 100, 1)}% "
            f"| {br_sinal((x['acc'] - x['base']) * 100)} | {x['acc_sig']}/{n} | {dm_har} | {dm_ant} |")
    return "\n".join(linhas)


def tabela_beta(beta, excluir):
    linhas = ["| # | Ativo | Grupo | Volatilidade a mais na campanha | IC 95% | p-valor | Choque de pesquisa (p-valor) |",
              "|---|---|---|---|---|---|---|"]
    b = beta[~beta["ativo"].isin(excluir)].sort_values("vol_extra_pct", ascending=False).reset_index(drop=True)
    for i, x in b.iterrows():
        sig = x["p_valor"] < SIG
        efeito = f"{br_sinal(x['vol_extra_pct'])}%"
        efeito = f"**{efeito}**" if sig else efeito
        p = f"**{br(x['p_valor'])}**" if sig else br(x["p_valor"])
        linhas.append(f"| {i + 1} | {x['nome']} | {x['grupo']} | {efeito} "
                      f"| {br_sinal(x['vol_extra_ic95_inf'])}% a {br_sinal(x['vol_extra_ic95_sup'])}% "
                      f"| {p} | {br_sinal(x['coef_choque_pesquisa'], 3)} ({br(x['p_choque'])}) |")
    return "\n".join(linhas)


def tabela_agenda(ef, excluir):
    """Volatilidade a mais no pregão de cada tipo de evento (contra dias comuns do mesmo dia da semana)."""
    tipos = {"copom": "Copom", "fomc": "FOMC", "turno1": "1º turno", "turno2": "2º turno"}
    tipos = {t: n for t, n in tipos.items() if t in set(ef["tipo"])}
    ef = ef[~ef["ativo"].isin(excluir)]
    ordem = list(dict.fromkeys(ef["ativo"]))

    def celula(x):
        if x is None or not np.isfinite(x["efeito_pct"]):
            return "–"
        v = f"{br_sinal(x['efeito_pct'])}%"
        return f"**{v}**" if x["p_valor"] < SIG else v

    linhas = ["| Ativo | Grupo | " + " | ".join(tipos.values()) + " |",
              "|---|---|" + "---|" * len(tipos)]
    idx = ef.set_index(["ativo", "tipo"])
    for a in ordem:
        nome, grupo = ef.loc[ef["ativo"] == a, ["nome", "grupo"]].iloc[0]
        cels = [celula(idx.loc[(a, t)]) if (a, t) in idx.index else "–" for t in tipos]
        linhas.append(f"| {nome} | {grupo} | " + " | ".join(cels) + " |")
    eventos = " | ".join(f"{int(ef.loc[ef['tipo'] == t, 'eventos'].median())}" for t in tipos)
    sig = " | ".join(f"{int((ef.loc[ef['tipo'] == t, 'p_valor'] < SIG).sum())}/{len(ordem)}" for t in tipos)
    linhas.append(f"| *Eventos por ativo (mediana)* | | {eventos} |")
    linhas.append(f"| *Ativos com efeito significativo* | | {sig} |")
    return "\n".join(linhas)


def main():
    ap = argparse.ArgumentParser(description="Tabelas de resultados em Markdown para o README.")
    ap.add_argument("--tag", default="camadas")
    ap.add_argument("--horizonte", type=int, default=5)
    ap.add_argument("--excluir", nargs="*", default=[], help="ativos com dados inválidos")
    ap.add_argument("--beta", action="store_true", help="imprime a tabela do beta eleitoral")
    ap.add_argument("--agenda", action="store_true", help="imprime o efeito de cada evento da agenda")
    a = ap.parse_args()

    if a.agenda:
        ef = pd.read_csv(os.path.join(RC["resultados"], "agenda_efeitos.csv"))
        print(tabela_agenda(ef, a.excluir))
        return

    if a.beta:
        beta = pd.read_csv(os.path.join(RC["resultados"], "beta_eleitoral.csv"))
        print(tabela_beta(beta, a.excluir))
        return

    det = pd.read_csv(os.path.join(RC["resultados"], f"metricas_{a.tag}_h{a.horizonte}.csv"))
    det = det[~det["ativo"].isin(a.excluir)]
    r = resumir(det)
    for escopo, titulo in (("total", "Teste completo"), ("eleicoes", "Só janelas eleitorais")):
        print(f"\n{titulo} ({r.loc[r['escopo'] == escopo, 'ativos'].max()} ativos)\n")
        print(tabela_modelos(r, escopo))


if __name__ == "__main__":
    main()
