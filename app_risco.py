"""
Sismo - aplicação web (PoC)

Mostra a volatilidade prevista para cada ativo, quanto dela vem do período eleitoral e os
próximos eventos com data marcada (Copom, FOMC, eleições), com um modelo validado em
walk-forward contra o HAR (referência da literatura).

Abas: Painel · Agenda · Ranking · Carteira · Linha do tempo · Notícias políticas · Desempenho · Metodologia

Executar na pasta do projeto (depois de gerar_base_risco.py, main_risco.py e estudo_eventos.py):
    streamlit run app_risco.py
"""

import os
import threading
import warnings

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import agenda as A
import eleicoes as E
import servico_risco as S
import volatilidade as V

st.set_page_config(page_title="Sismo · risco por ativo", page_icon="📈", layout="wide")

VERDE, VERMELHO, CINZA, AZUL, LARANJA = "#1B7F5B", "#B3392F", "#8A94A0", "#2E6DA4", "#D9822B"
st.markdown(f"""
<style>
  .cartao {{ border-radius: 14px; padding: 1.0rem 1.2rem; border: 1px solid; margin-bottom: .6rem; }}
  .cartao .rotulo {{ font-size: .88rem; opacity: .8; margin: 0; }}
  .cartao .valor {{ font-size: 2.1rem; font-weight: 700; line-height: 1.1; margin: .2rem 0 .35rem; }}
  .cartao .detalhe {{ font-size: .86rem; margin: .15rem 0 0; opacity: .9; }}
  .termo {{ height: 10px; border-radius: 6px; overflow: hidden; margin-top: .35rem;
            background: linear-gradient(90deg, {VERDE}55, #C9A22755 55%, {LARANJA}55 80%, {VERMELHO}55); position: relative; }}
  .termo > div {{ position: absolute; top: -3px; width: 4px; height: 16px; background: #222; border-radius: 2px; }}
</style>""", unsafe_allow_html=True)

CAMADAS_APP = {
    "preco_calendario": "Preço + calendário eleitoral (desde 2009)",
    "preco_calendario_agenda": "Preço + calendário eleitoral + Copom e FOMC (desde 2009)",
    "preco_agenda": "Preço + Copom e FOMC, sem eleições (desde 2009)",
    "sel_preco_calendario": "Automático: calendário só nos ativos sensíveis (desde 2009)",
    "sel_calendario": "Automático, com notícias de mercado (desde 2018)",
    "preco_eleicoes": "Preço + calendário + pesquisas (desde 2009)",
    "calendario": "Preço + notícias + calendário (desde 2018)",
    "eleicoes": "Preço + notícias + calendário + pesquisas (desde 2018)",
    "har": "Só HAR (sem variáveis eleitorais)",
}
MODELOS_APP = {"linear": "Linear (HAR-X)", "gbm": "Gradient boosting"}


def br(x, casas=1):
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def sinal(x, casas=1):
    return ("+" if x >= 0 else "−") + br(abs(x), casas)


def cartao(rotulo, valor, detalhe, cor, termometro=None):
    t = (f'<div class="termo"><div style="left:calc({termometro:.1f}% - 2px)"></div></div>'
         if termometro is not None else "")
    st.markdown(f"""<div class="cartao" style="border-color:{cor}66; background:{cor}12;">
      <p class="rotulo">{rotulo}</p><p class="valor" style="color:{cor};">{valor}</p>{t}
      <p class="detalhe">{detalhe}</p></div>""", unsafe_allow_html=True)


def eixos(ax):
    ax.set_facecolor("none")
    ax.tick_params(colors=CINZA, labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(CINZA)
    ax.grid(axis="y", color=CINZA, alpha=0.2, linewidth=0.6)


def figura(w=10, h=3.0):
    fig, ax = plt.subplots(figsize=(w, h), dpi=140)
    fig.patch.set_alpha(0)
    eixos(ax)
    return fig, ax


def mostrar(fig):
    import io
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=160, bbox_inches="tight")
    plt.close(fig)
    st.image(buf, width="stretch")


def sombrear_eleicoes(ax, ini, fim):
    for j in E.janelas_eleitorais(pd.bdate_range(ini, fim)):
        ax.axvspan(j["inicio"], j["fim"], color=LARANJA, alpha=0.10, lw=0)


# -----------------------------------------------------------------------------------
# Cache
# -----------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def trava():
    return threading.Lock()


@st.cache_data(show_spinner=False)
def previsao(t, camada, modelo, h, versao):
    try:
        return S.previsao_atual(t, camada, modelo, h)
    except Exception as e:
        return {"erro": str(e)}


@st.cache_data(show_spinner=False)
def ranking(camada, modelo, h, versao):
    return S.ranking(camada, modelo, h)


@st.cache_data(show_spinner=False)
def base(t, versao):
    return S.ler_base(t)


if "versao" not in st.session_state:
    st.session_state.versao = 0
disponiveis = S.bases_disponiveis()
ativos = S.ativos()

with st.sidebar:
    st.title("📈 Sismo")
    st.caption("Quanto cada ativo deve oscilar e quanto disso vem de eventos com data marcada, como as eleições.")
    camada = st.selectbox("Modelo de previsão", list(CAMADAS_APP), format_func=CAMADAS_APP.get)
    modelo = st.selectbox("Algoritmo", list(MODELOS_APP), format_func=MODELOS_APP.get) if camada != "har" else "har"
    h = st.radio("Horizonte", [5, 20], format_func=lambda x: f"{x} pregões", horizontal=True)
    if st.button("Atualizar preços e notícias", width="stretch"):
        with st.status("Baixando preços, coletando notícias políticas e recalculando...", expanded=False):
            with trava():
                S.atualizar_dados()
        st.cache_data.clear()
        st.session_state.versao += 1
        st.rerun()
    st.divider()
    st.caption("Variáveis eleitorais neutras: calendário, número de pesquisas, quão acirrada está a disputa "
               "e o tamanho das mudanças nas pesquisas. Nenhuma identifica candidato ou partido.")
    st.caption("Projeto acadêmico (UFV). Não é recomendação de investimento.")

if not disponiveis:
    st.error("Nenhuma base encontrada. Rode, nesta ordem: `python coletar_pesquisas.py`, "
             "`python gerar_base_risco.py`, `python main_risco.py` e `python estudo_eventos.py`.")
    st.stop()

v = st.session_state.versao
abas = st.tabs(["🌡️ Painel", "📅 Agenda", "🏆 Ranking", "💼 Carteira", "🗓️ Linha do tempo",
                "🗞️ Notícias políticas", "✅ Desempenho", "📘 Metodologia"])

# -----------------------------------------------------------------------------------
# 1. Painel
# -----------------------------------------------------------------------------------
def painel():
    t = st.selectbox("Ativo", disponiveis, format_func=lambda x: f"{ativos[x]['nome']} ({x})")
    p = previsao(t, camada, modelo, h, v)
    if not p or "erro" in p:
        st.error(f"Não foi possível prever {t}: {(p or {}).get('erro', 'dados insuficientes')}")
        return
    nv, cor = S.nivel(p["termometro"])
    prox = A.proximo()
    if camada in S.SELETIVAS:
        if p["sensivel"]:
            st.success("Este ativo mostrou sensibilidade eleitoral significativa no histórico: "
                       "a previsão inclui o calendário eleitoral.")
        else:
            st.info("Este ativo não mostrou sensibilidade eleitoral significativa no histórico: a previsão "
                    "usa o modelo sem variáveis eleitorais, e a parcela eleitoral fica em zero.")
    elif p["camada"] != camada:
        st.info("As notícias de mercado não estão atualizadas para o último pregão; "
                "a previsão usa o modelo sem notícias.")
    c1, c2, c3 = st.columns(3)
    with c1:
        cartao(f"Volatilidade prevista · próximos {h} pregões", f"{br(p['vol_prevista'])}%",
               f"Risco <b>{nv}</b> · maior que {br(p['termometro'], 0)}% dos dias desde 2009 · "
               f"mediana do último ano: {br(p['mediana_ano'])}%", cor, termometro=p["termometro"])
    with c2:
        pe = p["parcela_eleitoral"]
        cartao("Parcela eleitoral da previsão", f"{sinal(pe)} p.p.",
               f"Sem o calendário e as pesquisas, a previsão seria {br(p['vol_sem_eleicao'])}%",
               LARANJA if pe > 0.5 else CINZA)
    with c3:
        if prox:
            cartao("Próximo evento da agenda", f"{prox['dias']} dias",
                   f"{prox['evento']} · {prox['data']:%d/%m/%Y} · o mercado reage a partir do pregão de "
                   f"{prox['pregao_impacto']:%d/%m}", AZUL)
    st.caption(f"Dados até {p['data']:%d/%m/%Y}. Volatilidade anualizada (desvio-padrão dos retornos × √252). "
               "A parcela eleitoral compara a previsão com uma cópia em que as variáveis eleitorais valem zero.")

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.subheader("Previsto × realizado")
        b = base(t, v)
        fig, ax = figura(7, 3.2)
        ini = b.index[-750]
        real = V.anualizar(b[f"var_pass_h{h}"]).loc[ini:]
        ax.plot(real.index, real, color=CINZA, lw=1.0, label=f"realizada ({h} pregões)")
        col = f"f_{camada}|{modelo}" if camada != "har" else "f_har"
        prev = S.ler_previsoes(t, h, col)
        if prev is not None:
            fo = V.anualizar(prev.reindex(b.index)).loc[ini:].shift(h)   # alinha ao período que ela cobre
            ax.plot(fo.index, fo, color=AZUL, lw=1.4, label="prevista fora da amostra")
        sombrear_eleicoes(ax, ini, b.index[-1])
        ax.set_ylabel("% ao ano", color=CINZA, fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%y"))
        ax.legend(fontsize=7, frameon=False, labelcolor=CINZA, loc="upper left")
        mostrar(fig)
        st.caption("Faixas laranja: campanhas eleitorais (16/ago até uma semana após o 2º turno). "
                   "A linha azul só aparece onde houve teste walk-forward (rode main_risco.py).")
    with col_b:
        st.subheader("Simulação de cenário")
        cen = p["cenarios"]
        fig, ax = figura(4.5, 3.2)
        nomes = list(cen)
        vals = [cen[n] for n in nomes]
        ax.barh(nomes[::-1], vals[::-1], color=[LARANJA if n != "Sem eleição" else CINZA for n in nomes[::-1]],
                alpha=0.8)
        for i, x in enumerate(vals[::-1]):
            ax.text(x, i, f" {br(x)}%", va="center", fontsize=7, color=CINZA)
        ax.set_xlabel("volatilidade prevista (% ao ano)", color=CINZA, fontsize=8)
        ax.grid(axis="x", color=CINZA, alpha=0.2)
        ax.grid(axis="y", visible=False)
        mostrar(fig)
        st.caption("Mesmo estado de mercado de hoje, com o calendário eleitoral simulado e uma disputa "
                   "acirrada nas pesquisas (sem lado definido). Útil para planejar o próximo ciclo.")


with abas[0]:
    painel()


# -----------------------------------------------------------------------------------
# 2. Agenda de eventos
# -----------------------------------------------------------------------------------
NOMES_TIPO = {"copom": "Copom (Selic)", "fomc": "FOMC (juros nos EUA)",
              "turno1": "1º turno das eleições", "turno2": "2º turno das eleições"}

with abas[1]:
    st.subheader("Próximos eventos que costumam mexer com o mercado")
    janela = st.slider("Mostrar os próximos (dias)", 30, 365, 120, step=15)
    proximos = A.proximos(dias=janela)
    if proximos.empty:
        st.info("Nenhum evento da agenda nesse período.")
    else:
        tab = proximos.rename(columns={"data": "Data", "evento": "Evento", "dias": "Faltam (dias)",
                                       "pregao_impacto": "Pregão em que o mercado reage"})
        st.dataframe(tab[["Data", "Evento", "Faltam (dias)", "Pregão em que o mercado reage"]],
                     hide_index=True, width="stretch",
                     column_config={"Data": st.column_config.DateColumn(format="DD/MM/YYYY"),
                                    "Pregão em que o mercado reage": st.column_config.DateColumn(format="DD/MM/YYYY")})
        st.caption("O Copom anuncia a Selic depois do fechamento da B3, então o mercado reage no pregão seguinte. "
                   "O FOMC anuncia às 14h de Washington, com a B3 aberta. Datas oficiais do Banco Central e do Fed; "
                   "reuniões extraordinárias não entram porque não são conhecidas de antemão.")

    st.subheader("Quanto o risco costuma subir no pregão do evento")
    ef = S.ler_resultado("agenda_efeitos.csv")
    if ef is None:
        st.info("Rode `python agenda.py` para medir o efeito de cada evento no histórico.")
    else:
        tipos = [t for t in NOMES_TIPO if t in set(ef["tipo"])]
        tipo = st.radio("Evento", tipos, horizontal=True, format_func=NOMES_TIPO.get)
        d = ef[ef["tipo"] == tipo].sort_values("efeito_pct", ascending=False)
        fig, ax = figura(10, 0.35 * len(d) + 0.8)
        y = np.arange(len(d))[::-1]
        sig = (d["p_valor"] < 0.05).to_numpy()
        ax.barh(y, d["efeito_pct"], color=np.where(sig, LARANJA, CINZA), alpha=0.85)
        for yi, x in zip(y, d["efeito_pct"]):
            ax.text(x, yi, f" {sinal(x)}% ", va="center", ha="left" if x >= 0 else "right",
                    fontsize=6.5, color=CINZA)
        ax.set_yticks(y, [f"{n} · {g}" for n, g in zip(d["nome"], d["grupo"])], fontsize=7)
        ax.axvline(0, color=CINZA, lw=0.8)
        ax.set_xlabel("volatilidade a mais no pregão do evento, em relação a um dia comum (%)",
                      color=CINZA, fontsize=8)
        ax.grid(axis="x", color=CINZA, alpha=0.2)
        ax.grid(axis="y", visible=False)
        mostrar(fig)
        st.caption(f"{NOMES_TIPO[tipo]}: de {int(d['eventos'].min())} a {int(d['eventos'].max())} eventos por ativo "
                   "desde 2010. Para cada pregão, o esperado vem de um HAR estimado só com os 250 pregões anteriores; "
                   "o evento é comparado com os dias comuns do mesmo dia da semana, para não confundir o efeito do "
                   "evento com o do dia (o Copom quase sempre cai numa quinta). Laranja = significativo a 5% (teste de Welch).")
        with st.expander("Tabela"):
            st.dataframe(d[["nome", "grupo", "eventos", "efeito_pct", "vol_anormal_pct", "placebo_pct",
                            "frac_acima", "p_valor"]]
                         .rename(columns={"nome": "Ativo", "grupo": "Grupo", "eventos": "Eventos",
                                          "efeito_pct": "Efeito do evento (%)",
                                          "vol_anormal_pct": "Vol. acima do HAR no evento (%)",
                                          "placebo_pct": "Vol. acima do HAR num dia comum (%)",
                                          "frac_acima": "Eventos acima do HAR",
                                          "p_valor": "p-valor"}).round(3),
                         hide_index=True, width="stretch")

# -----------------------------------------------------------------------------------
# 3. Ranking
# -----------------------------------------------------------------------------------
with abas[2]:
    st.subheader("Quais ativos ficam mais arriscados em eleições")
    r = ranking(camada, modelo, h, v)
    if r.empty:
        st.warning("Sem previsões disponíveis.")
    else:
        if "beta_eleitoral_pct" in r:
            r = r.sort_values("beta_eleitoral_pct", ascending=False)
            fig, ax = figura(10, 0.35 * len(r) + 0.8)
            y = np.arange(len(r))[::-1]
            sig = r["beta_p"] < 0.05
            ax.barh(y, r["beta_eleitoral_pct"], color=np.where(sig, LARANJA, CINZA), alpha=0.85)
            ax.errorbar(r["beta_eleitoral_pct"], y,
                        xerr=[r["beta_eleitoral_pct"] - r["beta_ic_inf"], r["beta_ic_sup"] - r["beta_eleitoral_pct"]],
                        fmt="none", ecolor=CINZA, lw=0.8, capsize=2)
            ax.set_yticks(y, [f"{n} · {g}" for n, g in zip(r["nome"], r["grupo"])], fontsize=7)
            ax.axvline(0, color=CINZA, lw=0.8)
            ax.set_xlabel("volatilidade a mais no período eleitoral (%), com intervalo de 95%", color=CINZA, fontsize=8)
            ax.grid(axis="x", color=CINZA, alpha=0.2)
            ax.grid(axis="y", visible=False)
            mostrar(fig)
            st.caption("Beta eleitoral: estimado em todas as eleições desde 2010, já descontando a volatilidade "
                       "que o HAR esperaria. Laranja = efeito significativo a 5% (Newey-West).")
        else:
            st.info("Rode `python estudo_eventos.py` para ver o beta eleitoral histórico.")
        tab = r.rename(columns={"nome": "Ativo", "grupo": "Grupo", "vol_prevista": "Vol. prevista (%)",
                                "parcela_eleitoral": "Parcela eleitoral hoje (p.p.)",
                                "estresse_campanha": "Se a próxima semana fosse de campanha (p.p.)",
                                "termometro": "Termômetro (0–100)", "beta_eleitoral_pct": "Beta eleitoral (%)"})
        cols = [c for c in ["Ativo", "Grupo", "Vol. prevista (%)", "Termômetro (0–100)",
                            "Parcela eleitoral hoje (p.p.)", "Se a próxima semana fosse de campanha (p.p.)",
                            "Beta eleitoral (%)"] if c in tab]
        st.dataframe(tab[cols].round(1), hide_index=True, width="stretch")

# -----------------------------------------------------------------------------------
# 4. Carteira
# -----------------------------------------------------------------------------------
with abas[3]:
    st.subheader("Risco eleitoral da sua carteira")
    padrao = pd.DataFrame({"Ativo": disponiveis, "Peso (%)": [0.0] * len(disponiveis)})
    for tk, w in (("PETR4.SA", 25), ("ITUB4.SA", 25), ("VALE3.SA", 25), ("WEGE3.SA", 25)):
        padrao.loc[padrao["Ativo"] == tk, "Peso (%)"] = w
    padrao["Nome"] = padrao["Ativo"].map(lambda x: ativos[x]["nome"])
    ed = st.data_editor(padrao[["Ativo", "Nome", "Peso (%)"]], hide_index=True, width="stretch",
                        disabled=["Ativo", "Nome"], key="pesos")
    pesos = dict(zip(ed["Ativo"], ed["Peso (%)"].astype(float)))
    if sum(pesos.values()) <= 0:
        st.info("Informe pelo menos um peso.")
    else:
        prev = {tk: previsao(tk, camada, modelo, h, v) for tk, w in pesos.items() if w > 0}
        prev = {k: x for k, x in prev.items() if x and "erro" not in x}
        res = S.risco_carteira(pesos, camada, modelo, h, prev=prev)
        c1, c2, c3 = st.columns(3)
        with c1:
            cartao("Volatilidade prevista da carteira", f"{br(res['vol'])}%",
                   f"próximos {h} pregões, anualizada; considera as correlações dos últimos 6 meses", AZUL)
        with c2:
            cartao("Parcela eleitoral", f"{sinal(res['parcela_eleitoral'])} p.p.",
                   f"sem eleição: {br(res['vol_sem_eleicao'])}%", LARANJA if res["parcela_eleitoral"] > 0.5 else CINZA)
        with c3:
            pior = max(res["cenarios"], key=res["cenarios"].get)
            cartao("Pior cenário eleitoral simulado", f"{br(res['cenarios'][pior])}%",
                   f"{pior} · {sinal(res['cenarios'][pior] - res['cenarios']['Sem eleição'])} p.p. sobre o cenário sem eleição",
                   VERMELHO)
        ct = res["contribuicao"].copy()
        ct["Nome"] = ct["ticker"].map(lambda x: ativos[x]["nome"])
        fig, ax = figura(10, 0.35 * len(ct) + 0.8)
        y = np.arange(len(ct))[::-1]
        ax.barh(y, ct["peso"] * 100, height=0.35, color=CINZA, alpha=0.6, label="peso")
        ax.barh(y - 0.35, ct["contribuicao"] * 100, height=0.35, color=AZUL, alpha=0.85, label="contribuição para o risco")
        ax.set_yticks(y - 0.17, ct["Nome"], fontsize=7)
        ax.set_xlabel("%", color=CINZA, fontsize=8)
        ax.legend(fontsize=7, frameon=False, labelcolor=CINZA)
        ax.grid(axis="x", color=CINZA, alpha=0.2)
        ax.grid(axis="y", visible=False)
        mostrar(fig)
        st.caption("Quando a barra azul é maior que a cinza, o ativo pesa mais no risco do que no capital. "
                   "É onde rebalancear reduz mais o risco antes de uma eleição.")

# -----------------------------------------------------------------------------------
# 5. Linha do tempo
# -----------------------------------------------------------------------------------
with abas[4]:
    st.subheader("O que costuma acontecer perto do voto")
    curva = S.ler_resultado("curva_eventos.csv")
    if curva is None:
        st.info("Rode `python estudo_eventos.py` para gerar a curva média ao redor dos turnos.")
    else:
        grupos = sorted(curva["grupo"].unique())
        sel = st.multiselect("Grupos", grupos, default=[g for g in grupos if g in
                                                        ("Índice", "Estatal federal", "Banco privado", "Exportadora")] or grupos[:3])
        fig, ax = figura(10, 3.0)
        paleta = [AZUL, LARANJA, VERDE, VERMELHO, "#6B5CA5", "#3A8F9B", "#9C6B30", CINZA]
        for i, g in enumerate(sel):
            d = curva[curva["grupo"] == g].sort_values("dia_rel")
            ax.plot(d["dia_rel"], d["vol_anormal_pct"].rolling(3, center=True, min_periods=1).mean(),
                    color=paleta[i % len(paleta)], lw=1.5, label=g)
        ax.axvline(0, color=CINZA, lw=0.8, ls="--")
        ax.axhline(0, color=CINZA, lw=0.6)
        ax.set_xlabel("pregões em relação ao turno (0 = primeiro pregão após o voto)", color=CINZA, fontsize=8)
        ax.set_ylabel("volatilidade acima do esperado (%)", color=CINZA, fontsize=8)
        ax.legend(fontsize=7, frameon=False, labelcolor=CINZA)
        mostrar(fig)
        st.caption("Média dos 1º e 2º turnos de todas as eleições da amostra. O esperado vem de um HAR "
                   "estimado antes de cada campanha (estudo de eventos).")
    ev = S.ler_resultado("eventos_turnos.csv")
    if ev is not None:
        with st.expander("Reação por eleição e turno"):
            ev = ev.copy()
            ev["Ativo"] = ev["ativo"].map(lambda x: ativos.get(x, {"nome": x})["nome"])
            st.dataframe(ev[["Ativo", "grupo", "ano", "turno", "vol_anormal_pct", "vol_dia0_pct", "car_pct"]]
                         .rename(columns={"grupo": "Grupo", "ano": "Ano", "turno": "Turno",
                                          "vol_anormal_pct": "Vol. anormal 5 pregões (%)",
                                          "vol_dia0_pct": "Vol. anormal no dia (%)",
                                          "car_pct": "Retorno anormal acumulado (%)"}).round(1),
                         hide_index=True, width="stretch")
    st.subheader("Calendário e pesquisas")
    b = base(disponiveis[0], v)
    anos = [e["ano"] for e in E.eleicoes() if pd.Timestamp(f"{e['ano']}-01-01") <= b.index[-1]
            and pd.Timestamp(f"{e['ano']}-12-31") >= b.index[0]]
    ano = st.select_slider("Eleição", anos, value=anos[-1])
    d = b.loc[f"{ano}-01-01":f"{ano}-11-30"]
    fig, ax = figura(10, 2.8)
    ax.plot(d.index, d["competitividade"], color=AZUL, lw=1.4, label="quão acirrada (0 a 1)")
    ax.bar(d.index, d["choque_pesquisa"] / max(d["choque_pesquisa"].max(), 1e-9), color=LARANJA, alpha=0.4,
           width=1.0, label="mudança nas pesquisas (relativa)")
    cal = S.calendario()
    for _, row in cal[cal["ano"] == ano].iterrows():
        ax.axvline(row["data"], color=CINZA, lw=0.8, ls=":")
        ax.text(row["data"], 1.02, row["evento"], rotation=90, fontsize=6, color=CINZA, va="bottom")
    ax.set_ylim(0, 1.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(fontsize=7, frameon=False, labelcolor=CINZA, loc="upper left")
    mostrar(fig)
    st.caption("Competitividade = exp(−diferença entre os dois primeiros / 5 p.p.). Só a distância conta, não quem lidera.")

# -----------------------------------------------------------------------------------
# 6. Notícias políticas
# -----------------------------------------------------------------------------------
with abas[5]:
    st.subheader("Manchetes sobre a eleição presidencial")
    n = S.noticias_politicas(limite=300)
    if n.empty:
        st.info("Nenhuma notícia política no banco. Clique em **Atualizar preços e notícias**.")
    else:
        n["data_efetiva"] = pd.to_datetime(n["data_efetiva"])
        diario = n.groupby("data_efetiva")["score"].agg(["mean", "count"])
        fig, ax = figura(10, 2.6)
        ax.bar(diario.index, diario["mean"], color=np.where(diario["mean"] >= 0, VERDE, VERMELHO), alpha=0.5, width=1.0)
        ax.axhline(0, color=CINZA, lw=0.6)
        ax.set_ylim(-1, 1)
        ax.set_ylabel("tom para o mercado", color=CINZA, fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
        mostrar(fig)
        st.caption("Tom de cada manchete pelo FinBERT-PT-BR ajustado (−1 negativa a +1 positiva para o mercado). "
                   "Mede o tom financeiro do texto, não a posição política de quem é citado.")
        tab = n.rename(columns={"data_efetiva": "Data", "veiculo": "Veículo", "titulo": "Manchete", "score": "Tom"})
        st.dataframe(tab[["Data", "Veículo", "Manchete", "Tom", "url"]].head(100), hide_index=True,
                     width="stretch",
                     column_config={"url": st.column_config.LinkColumn("Link", display_text="abrir"),
                                    "Data": st.column_config.DateColumn(format="DD/MM/YYYY"),
                                    "Tom": st.column_config.NumberColumn(format="%.2f")})

# -----------------------------------------------------------------------------------
# 7. Desempenho
# -----------------------------------------------------------------------------------
with abas[6]:
    st.subheader("Cada camada melhora o modelo anterior?")
    arquivos = sorted(f for f in os.listdir(S.RC["resultados"]) if f.startswith("resumo_")) \
        if os.path.isdir(S.RC["resultados"]) else []
    if not arquivos:
        st.info("Rode `python main_risco.py` para gerar a comparação em walk-forward.")
    else:
        rotulos = {"resumo_longo_h5.csv": "Teste 2013–2026, sem notícias (h = 5)",
                   "resumo_camadas_h5.csv": "Teste 2021–2026, todas as camadas (h = 5)",
                   "resumo_agenda_h5.csv": "Teste 2013–2026, agenda Copom e FOMC (h = 5)",
                   "resumo_longo_h20.csv": "Teste 2013–2026, sem notícias (h = 20)",
                   "resumo_camadas_h20.csv": "Teste 2021–2026, todas as camadas (h = 20)"}
        arq = st.selectbox("Experimento", arquivos, format_func=lambda f: rotulos.get(f, f))
        res = pd.read_csv(os.path.join(S.RC["resultados"], arq))
        escopo = st.radio("Período avaliado", ["total", "eleicoes"], horizontal=True,
                          format_func={"total": "Teste completo", "eleicoes": "Só janelas eleitorais"}.get)
        r = res[res["escopo"] == escopo]
        har = r.loc[r["combo"] == "har", "qlike"]
        if len(har):
            g = r[r["combo"] != "har"].copy()
            g["ganho"] = (1 - g["qlike"] / har.iloc[0]) * 100
            fig, ax = figura(10, 0.32 * len(g) + 0.8)
            y = np.arange(len(g))[::-1]
            ax.barh(y, g["ganho"], color=np.where(g["ganho"] >= 0, VERDE, VERMELHO), alpha=0.8)
            for yi, x in zip(y, g["ganho"]):
                ax.text(x, yi, f" {sinal(x)}% ", va="center", ha="left" if x >= 0 else "right",
                        fontsize=6.5, color=CINZA)
            ax.axvline(0, color=CINZA, lw=0.8)
            ax.set_yticks(y, g["rotulo"], fontsize=7)
            ax.set_xlabel("redução do erro (QLIKE) em relação ao HAR, %  (positivo = melhor que o HAR)",
                          color=CINZA, fontsize=8)
            ax.grid(axis="x", color=CINZA, alpha=0.2)
            ax.grid(axis="y", visible=False)
            mostrar(fig)
        cols = {"rotulo": "Modelo", "ativos": "Ativos", "rmse_vol_pp": "RMSE (p.p.)", "qlike": "QLIKE",
                "r2_log": "R² (log)", "acuracia_regime": "Acurácia de regime", "baseline_regime": "Base (classe maior)",
                "ganho_vs_anterior_pct": "Ganho sobre a camada anterior (%)",
                "ativos_melhor_que_anterior": "Ativos com melhora significativa"}
        st.dataframe(r[[c for c in cols if c in r]].rename(columns=cols).round(3), hide_index=True,
                     width="stretch")
        st.caption("Walk-forward com reajuste a cada 6 meses e purga de h pregões entre treino e teste. "
                   "Significância pelo teste de Diebold-Mariano (Newey-West). Acurácia de regime = acerto em "
                   "'volatilidade acima ou abaixo da mediana do último ano'.")

# -----------------------------------------------------------------------------------
# 8. Metodologia
# -----------------------------------------------------------------------------------
with abas[7]:
    st.markdown("""
**O que o termômetro mede.** A volatilidade (risco) prevista de cada ativo nos próximos pregões e
quanto dela se deve ao período eleitoral. Não prevê a direção do preço nem o resultado da eleição.

**Como o modelo foi construído, em camadas**
1. **HAR** (Corsi, 2009): volatilidade do último dia, semana e mês. É o modelo de referência da literatura.
2. **+ preço**: volatilidade do trimestre, defasagens, retorno do dia, quedas e volume.
3. **+ notícias**: sentimento das notícias de mercado pelo FinBERT-PT-BR ajustado.
4. **+ eleições**: calendário (campanha, entre turnos, pós-turno), número de pesquisas, quão acirrada está a
   disputa, tamanho das mudanças nas pesquisas e tom das notícias políticas.

5. **Modo automático**: o calendário eleitoral só é usado nos ativos em que o beta eleitoral, estimado
   apenas com o passado, é positivo e significativo. Nos demais, poucas eleições fariam o modelo
   aprender ruído.
6. **+ agenda**: reuniões do Copom e do FOMC nos próximos pregões. As datas são oficiais e conhecidas
   com meses de antecedência, como o calendário eleitoral, e valem também fora dos anos de eleição.

Cada camada só é mantida se melhorar a anterior fora da amostra (aba **Desempenho**).

**Neutralidade.** Nenhuma variável identifica candidato, partido ou quem lidera. O modelo responde
"quanto risco a disputa acrescenta", e não "quem é melhor para o mercado".

**Limites**
- Há poucas eleições na amostra (2010, 2014, 2018, 2022 e 2026): os intervalos de confiança são largos.
- Notícias só existem desde 2018; os modelos com notícias têm menos histórico.
- Privatizações (Eletrobras em 2022, Sabesp em 2024) mudam a exposição das empresas ao governo.
- A volatilidade prevista é uma estimativa; não é recomendação de investimento.
""")