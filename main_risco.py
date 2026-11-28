"""
Sismo: previsão de volatilidade em camadas, com walk-forward.

Camadas (cada uma acrescenta variáveis à anterior):
  har              HAR: volatilidade do último dia, semana e mês           (modelo base da literatura)
  preco            + volatilidade trimestral, defasagens, retorno, queda e volume
  noticias         + sentimento das notícias de mercado (FinBERT ajustado)
  calendario       + calendário eleitoral enxuto (campanha, entre turnos, pós-turno)
  eleicoes         + todas as variáveis eleitorais: proximidade do voto, pré-campanha,
                     pesquisas (quantidade, competitividade, choques) e notícias políticas
  preco_calendario / preco_eleicoes   as mesmas sem notícias de mercado (permitem usar 2009-2026)
  sel_*            calendário só nos ativos em que o beta eleitoral, estimado só com o treino,
                   é positivo e significativo (gerada automaticamente quando as duas camadas rodam)
  preco_agenda     + agenda de eventos fora das eleições: reuniões do Copom e do FOMC (agenda.py)
  preco_calendario_agenda   calendário eleitoral + agenda Copom/FOMC

Referências sem IA: "persistencia" (a volatilidade dos próximos h dias será igual à dos
últimos h dias) e o HAR estimado por mínimos quadrados.

Uso:
    python main_risco.py                                           (teste 2021-2026, todas as camadas)
    python main_risco.py --camadas har preco preco_calendario preco_eleicoes --inicio-teste 2013-01-01 --tag longo
    python main_risco.py --horizonte 20
    python main_risco.py --lstm                                    (inclui o LSTM; mais lento)
    python main_risco.py --camadas har preco preco_agenda preco_calendario preco_calendario_agenda --inicio-teste 2013-01-01 --tag agenda

Saídas em resultados/risco/:
    resumo_<tag>_h<h>.csv      médias entre ativos por modelo e camada (tabela da apresentação)
    metricas_<tag>_h<h>.csv    métricas por ativo, no teste inteiro e nas janelas eleitorais
    previsoes_<slug>_h<h>_<tag>.csv  previsões fora da amostra por dia, usadas pelo app
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import agenda as A
import eleicoes as E
import volatilidade as V
from avaliacao_vol import diebold_mariano, metricas, qlike
from config import CONFIG
from gerar_base_risco import slug
from modelos_vol import MODELOS

CALENDARIO = ["janela_campanha", "entre_turnos", "pos_turno"]          # versão enxuta (3 parâmetros)
ELEITORAIS = E.FEATURES_CALENDARIO + E.FEATURES_PESQUISAS + V.FEATURES_POLITICA
_P = V.FEATURES_HAR + V.FEATURES_PRECO
_N = _P + V.FEATURES_NOTICIAS
CAMADAS = {
    "har": V.FEATURES_HAR,
    "preco": _P,
    "noticias": _N,
    "calendario": _N + CALENDARIO,
    "eleicoes": _N + ELEITORAIS,
    "preco_calendario": _P + CALENDARIO,
    "preco_eleicoes": _P + ELEITORAIS,
    "preco_agenda": _P + A.FEATURES_AGENDA,
    "preco_calendario_agenda": _P + CALENDARIO + A.FEATURES_AGENDA,
}
ANTERIOR = {"preco": "har", "noticias": "preco", "calendario": "noticias", "eleicoes": "calendario",
            "preco_calendario": "preco", "preco_eleicoes": "preco_calendario",
            "preco_agenda": "preco", "preco_calendario_agenda": "preco_calendario"}
NOMES = {"persistencia": "Persistência (sem IA)", "har": "HAR", "preco": "+ preço",
         "noticias": "+ notícias", "calendario": "+ calendário eleitoral",
         "eleicoes": "+ calendário, pesquisas e notícias políticas",
         "preco_calendario": "+ calendário eleitoral (sem notícias)",
         "preco_eleicoes": "+ calendário, pesquisas e notícias políticas (sem notícias de mercado)",
         "sel_calendario": "+ calendário só se o ativo for sensível (pré-teste)",
         "sel_preco_calendario": "+ calendário só se o ativo for sensível (pré-teste, sem notícias)",
         "preco_agenda": "+ agenda Copom e FOMC (sem notícias)",
         "preco_calendario_agenda": "+ calendário eleitoral + agenda Copom e FOMC (sem notícias)"}

# Variante seletiva: em cada reajuste, estima o beta eleitoral só com o treino e usa a camada
# de calendário apenas se o ativo mostrou sensibilidade (p < 0,10 e efeito positivo).
# Ativos sem efeito ficam com a camada anterior, o que evita o sobreajuste com poucas eleições.
SELETIVAS = {"sel_calendario": ("calendario", "noticias"), "sel_preco_calendario": ("preco_calendario", "preco")}
ANTERIOR.update({"sel_calendario": "noticias", "sel_preco_calendario": "preco"})
P_SENSIVEL = 0.10


def combinacoes(camadas, modelos):
    combos = [("persistencia", None)]
    if "har" in camadas:
        combos.append(("har", "har"))
    for c in camadas:
        if c != "har":
            combos += [(c, m) for m in modelos]
    for sel, (com, sem) in SELETIVAS.items():
        if com in camadas and sem in camadas:
            combos += [(sel, m) for m in modelos]
    return combos


def sensivel(base_treino):
    """Pré-teste do beta eleitoral com dados até o fim do treino."""
    from estudo_eventos import beta_eleitoral
    try:
        b = beta_eleitoral(base_treino)
    except Exception:
        return False
    return b["eleicoes"] >= 1 and b["p_valor"] < P_SENSIVEL and b["vol_extra_pct"] > 0


def chave(camada, modelo):
    return camada if modelo is None or camada == "har" else f"{camada}|{modelo}"


def rotulo(camada, modelo):
    if camada in ("persistencia", "har"):
        return NOMES[camada]
    return f"{NOMES[camada]} · {MODELOS[modelo].nome}"


def anterior_de(camada, modelo):
    ant = ANTERIOR.get(camada)
    if ant is None:
        return None
    return "har" if ant == "har" else chave(ant, modelo)


# -----------------------------------------------------------------------------------
# Walk-forward por ativo
# -----------------------------------------------------------------------------------
def preparar(base, h):
    """
    Troca o calendário do dia pelo calendário dos próximos h pregões (conhecido de antemão)
    e acrescenta a agenda Copom/FOMC do mesmo período.
    """
    base = base.copy()
    base[E.FEATURES_CALENDARIO] = E.calendario_a_frente(base.index, h)
    base[A.FEATURES_AGENDA] = A.agenda_a_frente(base.index, h)
    return base


def combos_viaveis(base, camadas, modelos, args, ticker):
    """
    Descarta, para este ativo, as camadas cujas variáveis não têm dados suficientes
    (ex.: notícias de mercado ou políticas que não foram coletadas) e explica o motivo,
    em vez de deixar uma coluna vazia derrubar todas as camadas.
    """
    base = preparar(base, args.horizonte)
    fim_teste = base.index[-1]
    minimo = args.min_treino + args.passo
    validas = {}
    for c in camadas:
        ok = base[CAMADAS[c]].notna().all(axis=1)
        validas[c] = int(ok.sum())
    manter = [c for c in camadas if validas[c] >= minimo]
    for c in camadas:
        if c in manter:
            continue
        vazias = [f"{f} ({int(base[f].notna().sum())} dias válidos)" for f in CAMADAS[c]
                  if base[f].notna().sum() < minimo]
        print(f"[AVISO] {ticker}: camada '{c}' ignorada; só {validas[c]} dias com todas as variáveis "
              f"(mínimo {minimo}). Colunas com falta de dados: {', '.join(vazias) or 'combinação delas'}")
    if not manter:
        print(f"[AVISO] {ticker}: nenhuma camada tem dados suficientes até {fim_teste:%d/%m/%Y}")
    return combinacoes(manter, modelos) if manter else []


def avaliar_ativo(base, combos, args):
    h = args.horizonte
    base = preparar(base, h)
    y = base[f"y_h{h}"].to_numpy(float)
    real = base[f"var_fut_h{h}"].to_numpy(float)
    passado = base[f"var_pass_h{h}"].to_numpy(float)
    camadas = sorted({c for c, _ in combos if c != "persistencia" and c not in SELETIVAS})
    usadas = sorted({f for c in camadas for f in CAMADAS[c]})
    disponivel = base[usadas].notna().all(axis=1).to_numpy() & np.isfinite(passado)
    com_alvo = np.isfinite(y)
    datas = base.index
    n = len(base)

    matrizes = {c: base[CAMADAS[c]].to_numpy(float) for c in camadas}
    contrafactual = {}
    for c in camadas:
        if any(f in ELEITORAIS for f in CAMADAS[c]):
            F = base[CAMADAS[c]].copy()
            for f in ELEITORAIS:
                if f in F:
                    F[f] = 0.0                       # "como se não houvesse eleição"
            contrafactual[c] = F.to_numpy(float)

    prev = {chave(c, m): np.full(n, np.nan) for c, m in combos}
    cf = {chave(c, m): np.full(n, np.nan) for c, m in combos if c in contrafactual or c in SELETIVAS}
    sens = np.full(n, np.nan)
    tem_sel = any(c in SELETIVAS for c, _ in combos)
    pos = np.arange(n)
    inicio = int(np.searchsorted(datas, pd.Timestamp(args.inicio_teste)))
    inicio = max(inicio, int(np.argmax(disponivel)) + args.min_treino)
    folds = 0
    for s in range(inicio, n, args.passo):
        e = min(s + args.passo, n)
        teste = pos[s:e][disponivel[s:e]]
        treino = pos[: max(s - h, 0)][disponivel[: max(s - h, 0)] & com_alvo[: max(s - h, 0)]]
        if len(teste) == 0 or len(treino) < args.min_treino:
            continue
        val = treino[-args.val:]
        folds += 1
        if tem_sel:
            sens[teste] = float(sensivel(base.iloc[: max(s - h, 0)]))
        for c, m in combos:
            k = chave(c, m)
            if c in SELETIVAS:
                continue
            if c == "persistencia":
                prev[k][teste] = passado[teste]
                continue
            modelo = MODELOS[m](seed=args.seed)
            modelo.purga = h
            modelo.fit(matrizes[c], y, treino, val)
            prev[k][teste] = modelo.prever_variancia(matrizes[c], teste)
            if k in cf:
                cf[k][teste] = modelo.prever_variancia(contrafactual[c], teste)
        for c, m in combos:
            if c in SELETIVAS:
                com, sem = (chave(x, m) for x in SELETIVAS[c])
                k = chave(c, m)
                usar = sens[teste[0]] == 1
                prev[k][teste] = prev[com][teste] if usar else prev[sem][teste]
                cf[k][teste] = cf[com][teste] if usar else prev[sem][teste]
    return prev, cf, folds, real, sens


def tabela_previsoes(base, prev, cf, real, h, sens=None):
    df = pd.DataFrame(index=base.index)
    if sens is not None and np.isfinite(sens).any():
        df["sensivel_eleicao"] = sens
    df["var_real"] = real
    df["var_passada"] = base[f"var_pass_h{h}"]
    df["limiar"] = base[f"limiar_h{h}"]
    df["Fechamento"] = base["Fechamento"]
    for k, v in prev.items():
        df[f"f_{k}"] = v
    for k, v in cf.items():
        df[f"cf_{k}"] = v
    cols = [c for c in df.columns if c.startswith("f_")]
    return df[df[cols].notna().any(axis=1)]


def medir(prev_df, combos, h, janelas):
    """Métricas no teste inteiro e só nas janelas eleitorais, nas mesmas linhas para todos."""
    cols = [f"f_{chave(c, m)}" for c, m in combos]
    ok = prev_df[cols].notna().all(axis=1) & prev_df["var_real"].notna()
    d = prev_df[ok]
    na_janela = pd.Series(False, index=d.index)
    for j in janelas:
        na_janela |= (d.index >= j["inicio"]) & (d.index <= j["fim"])
    linhas = []
    for escopo, sel in (("total", slice(None)), ("eleicoes", na_janela.values)):
        dd = d[sel] if escopo == "total" else d[na_janela.values]
        if len(dd) < 20:
            continue
        perdas = {chave(c, m): qlike(dd["var_real"], dd[f"f_{chave(c, m)}"]) for c, m in combos}
        for c, m in combos:
            k = chave(c, m)
            met = metricas(dd["var_real"], dd[f"f_{k}"], dd["limiar"], passo=h)
            met.update({"combo": k, "camada": c, "modelo": m or "", "escopo": escopo,
                        "rotulo": rotulo(c, m)})
            if "har" in perdas and k != "har":
                met["dm_vs_har"], met["p_vs_har"] = diebold_mariano(perdas["har"], perdas[k], h)
            ant = anterior_de(c, m)
            if ant and ant in perdas:
                met["anterior"] = ant
                met["dm_vs_anterior"], met["p_vs_anterior"] = diebold_mariano(perdas[ant], perdas[k], h)
                met["ganho_qlike_vs_anterior_pct"] = (1 - np.mean(perdas[k]) / np.mean(perdas[ant])) * 100
            linhas.append(met)
    return linhas


def resumir(detalhe):
    g = detalhe.groupby(["escopo", "combo", "rotulo"], sort=False)
    r = g.agg(ativos=("ativo", "nunique"), rmse_vol_pp=("rmse_vol_pp", "mean"), qlike=("qlike", "mean"),
              r2_log=("r2_log", "mean"), acuracia_regime=("acuracia_regime", "mean"),
              baseline_regime=("baseline_regime", "mean"))
    if "p_vs_har" in detalhe:
        r["ativos_melhor_que_har"] = g["p_vs_har"].apply(lambda s: int((s < 0.05).sum()))
    if "p_vs_anterior" in detalhe:
        r["ganho_vs_anterior_pct"] = g["ganho_qlike_vs_anterior_pct"].mean()
        r["ativos_melhor_que_anterior"] = g["p_vs_anterior"].apply(lambda s: int((s < 0.05).sum()))
    return r.reset_index()


def main():
    rc = CONFIG["risco"]
    ap = argparse.ArgumentParser(description="Previsão de volatilidade em camadas (walk-forward).")
    ap.add_argument("--ativos", nargs="+", default=list(rc["ativos"]))
    ap.add_argument("--camadas", nargs="+", default=["har", "preco", "noticias", "calendario", "eleicoes", "preco_calendario", "preco_eleicoes"],
                    choices=list(CAMADAS))
    ap.add_argument("--modelos", nargs="+", default=["linear", "gbm"], choices=["linear", "gbm", "lstm"])
    ap.add_argument("--lstm", action="store_true", help="atalho para incluir o LSTM")
    ap.add_argument("--horizonte", type=int, default=5)
    ap.add_argument("--inicio-teste", default="2021-01-01")
    ap.add_argument("--passo", type=int, default=126, help="pregões entre reajustes (~6 meses)")
    ap.add_argument("--val", type=int, default=252, help="pregões de validação no fim do treino")
    ap.add_argument("--min-treino", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="camadas")
    a = ap.parse_args()
    if a.lstm and "lstm" not in a.modelos:
        a.modelos.append("lstm")

    combos = combinacoes(a.camadas, a.modelos)
    os.makedirs(rc["resultados"], exist_ok=True)
    detalhe = []
    for t in a.ativos:
        caminho = os.path.join(rc["pasta"], f"base_{slug(t)}.csv")
        if not os.path.exists(caminho):
            print(f"[AVISO] {caminho} não encontrado (rode gerar_base_risco.py)")
            continue
        inicio = time.time()
        base = pd.read_csv(caminho, index_col="Data", parse_dates=True)
        combos_t = combos_viaveis(base, a.camadas, a.modelos, a, t)
        if not combos_t:
            continue
        prev, cf, folds, real, sens = avaliar_ativo(base, combos_t, a)
        if folds == 0:
            print(f"[AVISO] {t}: histórico insuficiente para o período de teste "
                  f"(teste a partir de {a.inicio_teste}, mínimo de {a.min_treino} pregões de treino)")
            continue
        prev_df = tabela_previsoes(base, prev, cf, real, a.horizonte, sens)
        prev_df.to_csv(os.path.join(rc["resultados"], f"previsoes_{slug(t)}_h{a.horizonte}_{a.tag}.csv"),
                       float_format="%.8g")
        linhas = medir(prev_df, combos_t, a.horizonte, E.janelas_eleitorais(prev_df.index))
        for l in linhas:
            l["ativo"] = t
        detalhe += linhas
        tot = {l["combo"]: l for l in linhas if l["escopo"] == "total"}
        melhor = min(tot.values(), key=lambda l: l["qlike"])
        print(f"[{t}] {folds} reajustes | {time.time() - inicio:.0f}s | QLIKE HAR "
              f"{tot.get('har', {}).get('qlike', np.nan):.3f} | melhor: {melhor['rotulo']} "
              f"({melhor['qlike']:.3f})")

    if not detalhe:
        raise SystemExit("Nenhum ativo avaliado.")
    det = pd.DataFrame(detalhe)
    res = resumir(det)
    nome = f"{a.tag}_h{a.horizonte}"
    det.to_csv(os.path.join(rc["resultados"], f"metricas_{nome}.csv"), index=False, float_format="%.6g")
    res.to_csv(os.path.join(rc["resultados"], f"resumo_{nome}.csv"), index=False, float_format="%.6g")
    with open(os.path.join(rc["resultados"], f"config_{nome}.json"), "w", encoding="utf-8") as f:
        json.dump(vars(a), f, ensure_ascii=False, indent=2)

    cols = ["rotulo", "ativos", "rmse_vol_pp", "qlike", "r2_log", "acuracia_regime", "baseline_regime",
            "ativos_melhor_que_har", "ganho_vs_anterior_pct", "ativos_melhor_que_anterior"]
    for escopo, titulo in (("total", "TESTE COMPLETO"), ("eleicoes", "SÓ NAS JANELAS ELEITORAIS")):
        r = res[res["escopo"] == escopo]
        if r.empty:
            continue
        print("\n" + "=" * 120)
        print(f" {titulo} (h = {a.horizonte} pregões; média entre ativos; teste a partir de {a.inicio_teste})")
        print("=" * 120)
        with pd.option_context("display.width", 250, "display.max_columns", 20,
                               "display.float_format", "{:.3f}".format):
            print(r[[c for c in cols if c in r]].to_string(index=False))
    print(f"\n[SALVO] {rc['resultados']}/resumo_{nome}.csv, metricas_{nome}.csv e previsoes_*_h{a.horizonte}_{a.tag}.csv")
    print("Leitura: QLIKE e RMSE menores são melhores. 'ativos_melhor_que_*' conta os ativos com "
          "melhora significativa (Diebold-Mariano, p < 0,05).")


if __name__ == "__main__":
    main()