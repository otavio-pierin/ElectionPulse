# Sismo

**Sismo prevê a volatilidade de cada ativo da bolsa, avisa quando vêm grandes oscilações e mede quanto desse risco vem de eventos com data marcada, a começar pelas eleições.**

Como um sismógrafo, o Sismo não diz para que lado o preço vai, e sim quanto ele deve tremer. O ponto de partida foram as eleições, mas o mesmo motor vale fora delas.

- **Fase 2 (atual): Sismo**, previsão de volatilidade por ativo e por carteira, com a parcela eleitoral destacada.
- **Fase 1: AlphaPulse**, monitor de sentimento de notícias financeiras do Ibovespa com IA, com avaliação rigorosa da capacidade de prever o mercado.

Projeto prático da disciplina **SIN 323 · Inteligência Artificial** (UFV, 2026/2), orientado pela Profa. Dra. Larissa Ferreira Rodrigues Moreira.

> ⚠️ **Projeto acadêmico. Nada neste repositório é recomendação de investimento.**

---

## Sumário

**Fase 2 · Sismo:** [ideia](#f21-ideia) · [dados](#f22-dados) · [camadas](#f23-variáveis-e-camadas) · [avaliação](#f24-avaliação) · [eventos](#f25-estudo-de-eventos-e-beta-eleitoral-estudo_eventospy) · [agenda](#f26-agenda-de-eventos-agendapy) · [resultados](#f27-resultados) · [aplicação](#f28-aplicação-app_riscopy) · [como executar](#f29-como-executar) · [limitações](#f210-limitações)

**Fase 1 · AlphaPulse:**

1. [Resumo e principais resultados](#1-resumo-e-principais-resultados)
2. [Problema](#2-problema)
3. [Visão geral da solução](#3-visão-geral-da-solução)
4. [Dados](#4-dados)
5. [Componente de linguagem: FinBERT-PT-BR](#5-componente-de-linguagem-finbert-pt-br)
6. [Previsão de mercado](#6-previsão-de-mercado)
7. [Resultados da previsão de mercado](#7-resultados-da-previsão-de-mercado)
8. [Discussão e análise crítica](#8-discussão-e-análise-crítica)
9. [Aplicação web (PoC)](#9-aplicação-web-poc)
10. [Estrutura do repositório](#10-estrutura-do-repositório)
11. [Como executar](#11-como-executar)
12. [Histórico do desenvolvimento](#12-histórico-do-desenvolvimento)
13. [Limitações e trabalhos futuros](#13-limitações-e-trabalhos-futuros)
14. [Referências](#14-referências)
15. [Licenças e uso de dados](#15-licenças-e-uso-de-dados)

---

## Fase 2 · Sismo

> A Fase 1 (seções 1 a 15, mais abaixo) mostrou que o sentimento das notícias não prevê a direção do preço de amanhã. Seguindo a orientação da professora, a Fase 2 (1) parte de um modelo sem notícias que já funciona bem, (2) acrescenta as notícias e outras técnicas em camadas, medindo o ganho de cada uma, e (3) mede a influência das eleições nos ativos da bolsa, num produto que possa ser vendido.

### F2.1 Ideia

O **Sismo** prevê a **volatilidade** (o risco) de cada ativo nos próximos 5 ou 20 pregões e separa quanto dela vem do período eleitoral. O nível de risco aparece numa escala de 0 a 100, o termômetro, que é o percentil da previsão no histórico do ativo desde 2009. A pergunta deixa de ser "a ação sobe ou cai?", que a Fase 1 mostrou ser imprevisível, e passa a ser "quanto risco a eleição acrescenta a esta ação ou carteira?".

A volatilidade é previsível: ela se agrupa no tempo (dias agitados vêm seguidos de dias agitados). Por isso o modelo base, o **HAR** (Corsi, 2009), já tem bom desempenho só com o histórico de preços, e as camadas seguintes precisam vencê-lo.

| Quem usa | Pergunta que o Sismo responde |
|---|---|
| Gestor ou assessor de investimentos | Quanto o risco da carteira do cliente sobe na campanha? Quais posições concentram esse risco? |
| Mesa de risco de uma corretora | Que ativos merecem margem de garantia ou limite maior perto do voto? |
| Investidor pessoa física | Minha carteira está mais exposta à eleição do que eu imagino? |
| Imprensa financeira | Qual setor costuma reagir mais em semana de eleição? |

**O que difere do que já existe.** O VIX Brasil (S&P/B3) e os índices de incerteza (como o IIE-Br, da FGV) medem o risco do mercado como um todo, não ativo por ativo, e não separam a parte eleitoral. Relatórios de corretoras são qualitativos. O Sismo dá um número por ativo e por carteira, com a parcela eleitoral destacada, um histórico medido em todas as eleições desde 2010 e o desempenho do modelo validado fora da amostra.

**Neutralidade política.** Nenhuma variável identifica candidato, partido ou quem lidera as pesquisas. Usamos só o calendário, a quantidade de pesquisas, quão acirrada está a disputa e o tamanho das mudanças nas pesquisas. O produto mede "quanto risco a disputa acrescenta", e não "quem é melhor para o mercado".

### F2.2 Dados

| Dado | Fonte | Período |
|---|---|---|
| Preços diários (abertura, máxima, mínima, fechamento) de 13 ativos | Yahoo Finance (`yfinance`) | 2009 a hoje |
| Notícias de mercado com sentimento (FinBERT-PT-BR ajustado) | Base da Fase 1 | 2018 a hoje |
| Notícias sobre a eleição presidencial, pontuadas pelo mesmo FinBERT | Google News e Suno (coletores da Fase 1) | Anos eleitorais, de janeiro até uma semana após o 2º turno |
| Pesquisas de intenção de voto para presidente (data, instituto, diferença entre os dois primeiros) | Wikipédia, páginas de pesquisas de cada eleição (`coletar_pesquisas.py`) | 2010, 2014, 2018, 2022 e 2026 |
| Calendário eleitoral (campanha a partir de 16/ago, 1º e 2º turnos) | TSE | 2010 a 2030 |

Os ativos foram escolhidos para comparar grupos com exposições diferentes ao governo:

| Grupo | Ativos |
|---|---|
| Índice e câmbio | Ibovespa, dólar (USD/BRL) |
| Estatais federais | Petrobras (PETR4), Banco do Brasil (BBAS3) |
| Estatal estadual | Cemig (CMIG4) |
| Regulados, privatizados no período | Axia, ex-Eletrobras (AXIA3, antigo ELET3, 2022), Sabesp (SBSP3, 2024) |
| Bancos privados | Itaú (ITUB4), Bradesco (BBDC4) |
| Exportadoras | Vale (VALE3), Suzano (SUZB3) |
| Industrial e consumo | WEG (WEGE3), Ambev (ABEV3) |

### F2.3 Variáveis e camadas

**Alvo.** Logaritmo da variância realizada média dos próximos *h* pregões. A variância de cada dia é estimada por Garman-Klass (usa máxima, mínima, abertura e fechamento) mais o salto da noite anterior.

| Camada | Variáveis acrescentadas |
|---|---|
| **HAR** (base) | Volatilidade do último dia, da última semana e do último mês |
| **+ preço** | Volatilidade do trimestre, 4 defasagens diárias, retorno do dia, quedas, variação do volume |
| **+ notícias** | Sentimento médio do dia e de 5 dias, quantidade de notícias, fração de negativas |
| **+ calendário eleitoral** | Fração dos próximos *h* pregões em campanha, entre turnos e na semana após um turno |
| **+ pesquisas e notícias políticas** | Proximidade do voto, pré-campanha, número de pesquisas divulgadas em 14 dias, competitividade = exp(−diferença/5 p.p.), choque = \|variação da diferença em 7 dias\|, tom e volume das notícias políticas |
| **+ agenda** (seção F2.6) | Fração dos próximos *h* pregões com reação a uma reunião do Copom e a uma do FOMC |

O calendário entra **para o período previsto**: como as datas da eleição são oficiais e conhecidas, na sexta-feira antes do 1º turno o modelo já sabe que a semana prevista contém o voto. As pesquisas entram só a partir da **data de divulgação** (fim do campo + 2 dias quando a data não é informada), para não usar informação futura.

**Modo seletivo (pré-teste).** Com poucas eleições na amostra, as variáveis eleitorais ajudam os ativos realmente sensíveis e atrapalham os demais, porque o modelo aprende ruído. Por isso há uma variante que, em cada reajuste do walk-forward, estima o beta eleitoral (seção F2.5) **só com os dados de treino** e usa a camada de calendário apenas se o efeito for positivo e significativo (p < 0,10); caso contrário, fica com a camada anterior. Com os dados reais (teste 2021–2026), o calendário aplicado a todos os ativos foi melhor que o modo seletivo, por isso é o padrão do app.

Como as notícias só existem desde 2018, cada camada eleitoral tem também uma versão **sem notícias de mercado**, que pode usar o histórico inteiro desde 2009 e cobrir as eleições de 2010, 2014 e 2018 no treino. Isso só acontece quando ela roda **sem** as camadas com notícias, como no teste longo; se rodarem juntas, todas treinam a partir de 2018, para que a comparação use os mesmos dias.

**Algoritmos** (`modelos_vol.py`): HAR por mínimos quadrados; regressão linear com regularização Ridge (HAR-X); gradient boosting de árvores; LSTM (opcional, `--lstm`). Os hiperparâmetros são escolhidos no último ano do treino, separado por uma purga de *h* pregões. Na volta do log para a variância, aplica-se a correção de viés do log-normal.

### F2.4 Avaliação

- **Walk-forward** com janela expansível, reajuste a cada 126 pregões (6 meses) e purga de *h* pregões entre treino e teste.
- **Referências**: persistência (a volatilidade futura igual à dos últimos *h* dias) e HAR.
- **Métricas**: QLIKE (perda padrão para volatilidade, Patton 2011), RMSE da volatilidade anualizada em pontos percentuais, R² do log, viés e **acurácia de regime** (acerto em "volatilidade acima ou abaixo da mediana do último ano", com p-valor binomial em dias não sobrepostos).
- **Significância**: teste de Diebold-Mariano com variância de Newey-West, comparando cada camada com a anterior e com o HAR.
- **Dois recortes**: o teste inteiro e só as **janelas eleitorais** (16/ago até uma semana após o 2º turno).
- **Parcela eleitoral**: a mesma previsão com as variáveis eleitorais zeradas ("como se não houvesse eleição"); a diferença é a parte atribuída à eleição.

### F2.5 Estudo de eventos e beta eleitoral (`estudo_eventos.py`)

- **Beta eleitoral**: regressão do log da variância diária no HAR mais um indicador do período eleitoral e o choque de pesquisas, com erros de Newey-West. O coeficiente é propagado pela dinâmica do HAR ao longo de um período eleitoral típico e vira "% de volatilidade a mais na campanha", com intervalo de 95% (método delta).
- **Eventos de turno** (MacKinlay, 1997): volatilidade anormal nos 5 pregões após cada turno, em relação a um HAR estimado antes da campanha, e retorno anormal acumulado pelo modelo de mercado contra o Ibovespa.
- **Curva média**: volatilidade anormal por dia, de 20 pregões antes a 20 depois do voto, por grupo de ativos.

### F2.6 Agenda de eventos (`agenda.py`)

Fora dos anos eleitorais, os eventos com data marcada que mais mexem com a bolsa são as decisões de juros. A agenda junta aos marcos eleitorais as reuniões ordinárias do **Copom** (Selic) e do **FOMC** (juros nos EUA), de 2009 a 2027, e é usada de três formas:

1. **No app**, a aba 📅 Agenda lista os próximos eventos com o pregão em que o mercado reage, e o Painel mostra o próximo evento. O Copom anuncia a decisão depois do fechamento da B3, então a reação vem no pregão seguinte; o FOMC anuncia às 14h de Washington, com a B3 aberta, então a reação é no mesmo dia.
2. **No estudo de eventos**, mede quanto a volatilidade sobe no pregão de cada evento. Para cada pregão, a volatilidade anormal é o log da variância do dia menos o esperado por um HAR estimado só com os 250 pregões anteriores. O pregão do evento é comparado com os pregões comuns do mesmo dia da semana (placebo), com teste de Welch unilateral. O placebo importa: no dólar, as quintas-feiras comuns já são mais agitadas, e o Copom quase sempre cai numa quinta.
3. **Na previsão**, duas camadas novas recebem a fração dos próximos *h* pregões com reação a cada reunião: `preco_agenda` (preço + Copom e FOMC) e `preco_calendario_agenda` (preço + calendário eleitoral + Copom e FOMC). Como as datas são divulgadas com meses de antecedência, não há vazamento, assim como no calendário eleitoral.

| Datas | Fonte |
|---|---|
| Copom, 2009 a nov/2026 | API de atas do Banco Central (`python agenda.py --conferir` compara a lista com a API: as 143 reuniões conferem) |
| Copom, dez/2026 e 2027 | Calendário divulgado pelo Banco Central em 23/06/2026 |
| FOMC, 2009 a 2027 | Calendário do Federal Reserve (`fomccalendars.htm` e páginas históricas de cada ano) |

**Quanto o risco sobe no pregão do evento** (em relação a um pregão comum do mesmo dia da semana; em negrito, p < 0,05; de 2010 a 2026):

| Ativo | Grupo | Copom | FOMC | 1º turno | 2º turno |
|---|---|---|---|---|---|
| Ibovespa | Índice | **+18,6%** | **+8,3%** | +115,5% | **+238,4%** |
| Dólar (USD/BRL) | Câmbio | +6,8% | −12,0% | **+176,2%** | **+143,7%** |
| Petrobras PN | Estatal federal | **+16,8%** | +1,7% | **+171,6%** | **+188,6%** |
| Banco do Brasil ON | Estatal federal | **+11,1%** | +4,1% | **+210,6%** | +175,1% |
| Cemig PN | Estatal estadual | +4,0% | +3,5% | **+164,3%** | **+202,3%** |
| Axia (ex-Eletrobras) ON | Regulado (privatizada em 2022) | **+12,1%** | +3,2% | **+162,8%** | **+221,9%** |
| Sabesp ON | Regulado (privatizada em 2024) | **+6,0%** | **+10,1%** | **+229,8%** | **+136,6%** |
| Itaú Unibanco PN | Banco privado | **+14,6%** | **+5,4%** | **+198,5%** | +79,4% |
| Bradesco PN | Banco privado | **+12,8%** | **+8,7%** | **+301,0%** | **+214,3%** |
| Vale ON | Exportadora | **+8,8%** | **+8,8%** | +61,4% | **+109,3%** |
| Suzano ON | Exportadora | **+8,4%** | +2,5% | – | – |
| WEG ON | Industrial privada | +2,9% | **+12,1%** | **+86,6%** | **+150,8%** |
| Ambev ON | Consumo | **+11,0%** | **+9,0%** | **+124,6%** | +48,7% |
| *Eventos por ativo (mediana)* | | 135 | 135 | 5 | 5 |
| *Ativos com efeito significativo* | | 10/13 | 7/13 | 10/13 | 9/13 |

Em média, o pregão após o Copom tem volatilidade 10,3% acima de um dia comum, e o efeito é significativo em 10 dos 13 ativos (o maior é no Ibovespa, +18,6%, e na Petrobras, +16,8%). O FOMC tem efeito menor (+5,0% em média, 7 de 13 ativos). No dólar, o FOMC aparece com sinal negativo, o que pode vir de o "dia" da cotação de câmbio no Yahoo não coincidir com o pregão da B3. O primeiro pregão após um turno eleitoral é muito mais agitado (+160% em média), mas há só 5 eleições por ativo. A Suzano não tem eleições suficientes com histórico para o HAR.

**A agenda melhora a previsão?** Teste longo 2013–2026, 13 ativos, h = 5 (mesmo protocolo e mesmas bases do teste longo da seção F2.7, por isso as linhas em comum são iguais):

| Modelo | QLIKE | Ganho sobre o HAR | RMSE (p.p.) | R² (log) | Acurácia de regime | Ganho sobre a base (p.p.) | Ativos com acurácia significativa | Melhor que o HAR (DM) | Melhor que a camada anterior (DM) |
|---|---|---|---|---|---|---|---|---|---|
| Persistência (sem IA) | 0,338 | −36,1% | 16,1 | 0,19 | 67,6% | +15,8 | 13/13 | 0/13 | – |
| HAR | 0,248 | – | 13,9 | 0,33 | 63,9% | +12,2 | 12/13 | – | – |
| + preço · Linear | 0,243 | +2,1% | 13,6 | 0,35 | 63,8% | +12,1 | 12/13 | 5/13 | 5/13 (+2,1%) |
| + preço · GBM | 0,274 | −10,6% | 14,8 | 0,25 | 61,7% | +10,0 | 12/13 | 0/13 | 0/13 (−12,9%) |
| + agenda Copom e FOMC · Linear | 0,242 | +2,3% | 13,6 | 0,36 | 63,9% | +12,2 | 12/13 | 5/13 | 2/13 (+0,4%) |
| + agenda Copom e FOMC · GBM | 0,273 | −10,0% | 14,8 | 0,26 | 62,1% | +10,4 | 12/13 | 0/13 | 2/13 (+0,6%) |
| + calendário eleitoral · Linear | 0,238 | +4,2% | 13,6 | 0,36 | 64,0% | +12,2 | 12/13 | 8/13 | 1/13 (+2,0%) |
| + calendário eleitoral · GBM | 0,269 | −8,4% | 14,8 | 0,26 | 62,0% | +10,2 | 12/13 | 0/13 | 1/13 (+1,9%) |
| **+ calendário eleitoral + agenda Copom e FOMC · Linear** | **0,237** | +4,3% | 13,6 | 0,36 | 64,1% | +12,4 | 12/13 | 7/13 | 2/13 (+0,2%) |
| + calendário eleitoral + agenda Copom e FOMC · GBM | 0,269 | −8,4% | 14,7 | 0,26 | 62,3% | +10,6 | 12/13 | 0/13 | 1/13 (+0,2%) |
| + calendário só se o ativo for sensível (pré-teste) · Linear | 0,240 | +3,0% | 13,6 | 0,36 | 63,9% | +12,1 | 12/13 | 6/13 | 0/13 (+0,7%) |
| + calendário só se o ativo for sensível (pré-teste) · GBM | 0,272 | −9,7% | 14,8 | 0,25 | 61,8% | +10,0 | 12/13 | 0/13 | 1/13 (+0,6%) |

A agenda melhora pouco a previsão de 5 pregões: +0,4% sobre a camada de preço, com melhora significativa só no Ibovespa e na Ambev. Juntando calendário eleitoral e agenda, o modelo tem o menor QLIKE de todos (0,237), mas a diferença para o calendário sozinho (0,238) é pequena. Isso é coerente com o estudo de eventos: um dia com 10% a mais de volatilidade muda pouco a média de uma semana inteira. O valor da agenda está mais em avisar quando vem o dia agitado (aba Agenda) do que em mudar a previsão semanal.

### F2.7 Resultados

Rodadas com dados reais em 28 e 29/11/2026 (a de 29/11 refez o teste 2021–2026 com as notícias de mercado; preços até 27/11/2026), 13 ativos, horizonte de 5 pregões. Todas as tabelas abaixo saem de `python tabelas_resultados.py` (veja [como executar](#f29-como-executar)).

**Como ler.** QLIKE é a perda principal (Patton, 2011): quanto menor, melhor. "Ganho sobre o HAR" compara o QLIKE médio com o do HAR. Acurácia de regime é o acerto em "a volatilidade dos próximos 5 pregões fica acima ou abaixo da mediana do último ano"; a base é chutar sempre a classe mais comum. As três últimas colunas contam em quantos ativos o resultado foi significativo a 5%: acurácia acima da base (teste binomial em dias não sobrepostos) e QLIKE menor que o do HAR ou da camada anterior (Diebold-Mariano com Newey-West). Entre parênteses, o ganho médio de QLIKE sobre a camada anterior. Em negrito, o menor QLIKE.

| Pergunta | Resultado | Referência | Conclusão |
|---|---|---|---|
| **A volatilidade é previsível?** (HAR, teste 2021–2026) | Acurácia de regime de 61,6%, significativa em 9 de 13 ativos | 53,9% chutando a classe mais comum | ✅ Sim |
| **O calendário eleitoral melhora a previsão?** (Linear sem notícias, teste 2021–2026) | QLIKE 0,204, 9,5% menor; melhor que o HAR com significância em 8 de 13 ativos | HAR: 0,226 | ✅ Sim |
| **E só nas campanhas?** (mesmo modelo, 2022 e 2026) | QLIKE 0,584, 26,0% menor | HAR: 0,789 | ⚠️ Ganho grande, mas significativo em só 1 de 13 ativos: há apenas duas campanhas no teste |
| **As notícias de mercado ajudam?** (Linear, teste 2021–2026) | QLIKE 0,226 (−0,4% de ganho médio); nenhum ativo com melhora significativa | + preço: 0,225 | ❌ Não |
| **Pesquisas e notícias políticas acrescentam algo ao calendário?** (Linear sem notícias de mercado) | QLIKE 0,199 (+1,6% de ganho médio), o menor da tabela; nenhum ativo com melhora significativa sobre o calendário | Calendário: 0,204 | ⚠️ Melhora pequena e não significativa; no teste longo, piora |
| **Que ativos ficam mais arriscados na campanha?** (beta eleitoral, 2010–2026) | Banco do Brasil +21,2% (p = 0,020); Petrobras +17,3% (p = 0,064) | 13 ativos, até 5 eleições | ⚠️ Só o Banco do Brasil é significativo a 5% |

#### Teste 2021–2026, todas as camadas, com e sem notícias de mercado (eleições de 2022 e 2026 no teste)

**Todos os modelos desta tabela treinam só a partir de 2018**, inclusive o HAR e as camadas "sem notícias". Para comparar todos nos mesmos dias, o `main_risco.py` usa apenas os pregões em que todas as camadas da rodada têm dados, e as notícias começam em 2018. Por isso, só a eleição de 2018 está no treino desde o começo do teste (a de 2022 entra nos reajustes seguintes). O treino com dados desde 2009 está no teste longo, mais abaixo.

Teste completo (cerca de 1.470 pregões por ativo):

| Modelo | QLIKE | Ganho sobre o HAR | RMSE (p.p.) | R² (log) | Acurácia de regime | Ganho sobre a base (p.p.) | Ativos com acurácia significativa | Melhor que o HAR (DM) | Melhor que a camada anterior (DM) |
|---|---|---|---|---|---|---|---|---|---|
| Persistência (sem IA) | 0,343 | −51,8% | 13,8 | −0,09 | 65,8% | +11,9 | 13/13 | 0/13 | – |
| HAR | 0,226 | – | 11,2 | 0,13 | 61,6% | +7,6 | 9/13 | – | – |
| + preço · Linear | 0,225 | +0,3% | 10,9 | 0,17 | 61,2% | +7,2 | 9/13 | 5/13 | 5/13 (+0,8%) |
| + preço · GBM | 0,248 | −10,0% | 12,0 | −0,03 | 56,6% | +2,7 | 7/13 | 0/13 | 0/13 (−9,4%) |
| + notícias · Linear | 0,226 | +0,0% | 11,0 | 0,16 | 60,3% | +6,4 | 9/13 | 3/13 | 0/13 (−0,4%) |
| + notícias · GBM | 0,251 | −11,0% | 12,1 | −0,05 | 56,4% | +2,5 | 5/13 | 0/13 | 0/13 (−1,1%) |
| + calendário eleitoral · Linear | 0,205 | +9,1% | 10,9 | 0,17 | 60,2% | +6,2 | 9/13 | 5/13 | 0/13 (+7,9%) |
| + calendário eleitoral · GBM | 0,240 | −6,2% | 12,1 | −0,04 | 56,8% | +2,9 | 7/13 | 0/13 | 2/13 (+3,5%) |
| + calendário, pesquisas e notícias políticas · Linear | 0,201 | +10,9% | 11,0 | 0,14 | 59,5% | +5,6 | 9/13 | 2/13 | 0/13 (+1,3%) |
| + calendário, pesquisas e notícias políticas · GBM | 0,280 | −23,9% | 13,6 | −0,40 | 53,9% | −0,0 | 2/13 | 0/13 | 0/13 (−18,2%) |
| + calendário eleitoral (sem notícias) · Linear | 0,204 | +9,5% | 10,8 | 0,19 | 61,1% | +7,1 | 9/13 | 8/13 | 1/13 (+8,2%) |
| + calendário eleitoral (sem notícias) · GBM | 0,238 | −5,3% | 11,9 | −0,02 | 56,9% | +2,9 | 6/13 | 0/13 | 3/13 (+3,7%) |
| **+ calendário, pesquisas e notícias políticas (sem notícias de mercado) · Linear** | **0,199** | +11,7% | 10,9 | 0,17 | 60,4% | +6,4 | 9/13 | 2/13 | 0/13 (+1,6%) |
| + calendário, pesquisas e notícias políticas (sem notícias de mercado) · GBM | 0,278 | −22,9% | 13,6 | −0,40 | 53,9% | −0,1 | 2/13 | 0/13 | 0/13 (−19,0%) |
| + calendário só se o ativo for sensível (pré-teste) · Linear | 0,217 | +4,0% | 10,9 | 0,16 | 60,4% | +6,4 | 9/13 | 2/13 | 0/13 (+2,9%) |
| + calendário só se o ativo for sensível (pré-teste) · GBM | 0,244 | −8,1% | 12,1 | −0,05 | 56,5% | +2,5 | 6/13 | 0/13 | 1/13 (+1,8%) |
| + calendário só se o ativo for sensível (pré-teste, sem notícias) · Linear | 0,216 | +4,2% | 10,9 | 0,18 | 61,2% | +7,2 | 9/13 | 5/13 | 0/13 (+2,9%) |
| + calendário só se o ativo for sensível (pré-teste, sem notícias) · GBM | 0,244 | −8,1% | 12,0 | −0,02 | 56,7% | +2,7 | 7/13 | 0/13 | 1/13 (+1,3%) |

Só nas janelas eleitorais (16/ago até uma semana após o 2º turno):

| Modelo | QLIKE | Ganho sobre o HAR | RMSE (p.p.) | R² (log) | Acurácia de regime | Ganho sobre a base (p.p.) | Ativos com acurácia significativa | Melhor que o HAR (DM) | Melhor que a camada anterior (DM) |
|---|---|---|---|---|---|---|---|---|---|
| Persistência (sem IA) | 1,280 | −62,2% | 30,6 | −0,84 | 66,6% | −3,6 | 1/13 | 0/13 | – |
| HAR | 0,789 | – | 23,0 | −0,15 | 70,5% | +0,4 | 0/13 | – | – |
| + preço · Linear | 0,846 | −7,1% | 22,4 | −0,06 | 69,9% | −0,2 | 0/13 | 0/13 | 0/13 (−4,7%) |
| + preço · GBM | 0,798 | −1,2% | 22,6 | −0,12 | 68,0% | −2,2 | 0/13 | 0/13 | 0/13 (−2,0%) |
| + notícias · Linear | 0,837 | −6,0% | 22,4 | −0,06 | 70,2% | +0,1 | 0/13 | 0/13 | 3/13 (+1,1%) |
| + notícias · GBM | 0,798 | −1,1% | 22,8 | −0,15 | 68,7% | −1,4 | 0/13 | 0/13 | 0/13 (−0,8%) |
| + calendário eleitoral · Linear | 0,573 | +27,4% | 21,7 | 0,02 | 69,7% | −0,5 | 0/13 | 0/13 | 0/13 (+27,2%) |
| + calendário eleitoral · GBM | 0,670 | +15,2% | 22,4 | −0,11 | 68,2% | −1,9 | 0/13 | 0/13 | 0/13 (+12,6%) |
| **+ calendário, pesquisas e notícias políticas · Linear** | **0,480** | +39,2% | 21,4 | 0,01 | 69,0% | −1,1 | 0/13 | 1/13 | 0/13 (+12,9%) |
| + calendário, pesquisas e notícias políticas · GBM | 0,614 | +22,1% | 22,8 | −0,22 | 68,1% | −2,0 | 0/13 | 0/13 | 0/13 (+6,3%) |
| + calendário eleitoral (sem notícias) · Linear | 0,584 | +26,0% | 21,8 | 0,01 | 68,9% | −1,2 | 0/13 | 1/13 | 0/13 (+26,7%) |
| + calendário eleitoral (sem notícias) · GBM | 0,680 | +13,9% | 22,2 | −0,09 | 68,3% | −1,8 | 1/13 | 0/13 | 1/13 (+12,4%) |
| + calendário, pesquisas e notícias políticas (sem notícias de mercado) · Linear | 0,484 | +38,7% | 21,3 | 0,02 | 69,2% | −0,9 | 0/13 | 1/13 | 0/13 (+14,2%) |
| + calendário, pesquisas e notícias políticas (sem notícias de mercado) · GBM | 0,594 | +24,7% | 22,6 | −0,20 | 67,5% | −2,6 | 0/13 | 0/13 | 0/13 (+8,2%) |
| + calendário só se o ativo for sensível (pré-teste) · Linear | 0,726 | +8,1% | 22,1 | −0,02 | 70,4% | +0,3 | 0/13 | 1/13 | 0/13 (+9,7%) |
| + calendário só se o ativo for sensível (pré-teste) · GBM | 0,717 | +9,2% | 22,6 | −0,13 | 68,9% | −1,2 | 0/13 | 0/13 | 0/13 (+6,5%) |
| + calendário só se o ativo for sensível (pré-teste, sem notícias) · Linear | 0,735 | +6,8% | 22,2 | −0,03 | 70,0% | −0,1 | 0/13 | 1/13 | 0/13 (+9,7%) |
| + calendário só se o ativo for sensível (pré-teste, sem notícias) · GBM | 0,743 | +5,9% | 22,5 | −0,10 | 68,2% | −1,9 | 0/13 | 0/13 | 0/13 (+5,3%) |

#### Teste longo 2013–2026 (eleições de 2014, 2018, 2022 e 2026 no teste)

Teste completo (cerca de 3.440 pregões por ativo; a Suzano só tem dados desde nov/2017, então o teste dela começa em 2020):

| Modelo | QLIKE | Ganho sobre o HAR | RMSE (p.p.) | R² (log) | Acurácia de regime | Ganho sobre a base (p.p.) | Ativos com acurácia significativa | Melhor que o HAR (DM) | Melhor que a camada anterior (DM) |
|---|---|---|---|---|---|---|---|---|---|
| Persistência (sem IA) | 0,338 | −36,1% | 16,1 | 0,19 | 67,6% | +15,8 | 13/13 | 0/13 | – |
| HAR | 0,248 | – | 13,9 | 0,33 | 63,9% | +12,2 | 12/13 | – | – |
| + preço · Linear | 0,243 | +2,1% | 13,6 | 0,35 | 63,8% | +12,1 | 12/13 | 5/13 | 5/13 (+2,1%) |
| + preço · GBM | 0,274 | −10,6% | 14,8 | 0,25 | 61,7% | +10,0 | 12/13 | 0/13 | 0/13 (−12,9%) |
| **+ calendário eleitoral · Linear** | **0,238** | +4,2% | 13,6 | 0,36 | 64,0% | +12,2 | 12/13 | 8/13 | 1/13 (+2,0%) |
| + calendário eleitoral · GBM | 0,269 | −8,4% | 14,8 | 0,26 | 62,0% | +10,2 | 12/13 | 0/13 | 1/13 (+1,9%) |
| + calendário, pesquisas e notícias políticas · Linear | 0,240 | +3,4% | 13,7 | 0,34 | 63,5% | +11,8 | 12/13 | 4/13 | 0/13 (−0,8%) |
| + calendário, pesquisas e notícias políticas · GBM | 0,289 | −16,6% | 15,5 | 0,11 | 59,5% | +7,8 | 12/13 | 0/13 | 0/13 (−8,8%) |
| + calendário só se o ativo for sensível (pré-teste) · Linear | 0,240 | +3,0% | 13,6 | 0,36 | 63,9% | +12,1 | 12/13 | 6/13 | 0/13 (+0,7%) |
| + calendário só se o ativo for sensível (pré-teste) · GBM | 0,272 | −9,7% | 14,8 | 0,25 | 61,8% | +10,0 | 12/13 | 0/13 | 1/13 (+0,6%) |

Só nas janelas eleitorais:

| Modelo | QLIKE | Ganho sobre o HAR | RMSE (p.p.) | R² (log) | Acurácia de regime | Ganho sobre a base (p.p.) | Ativos com acurácia significativa | Melhor que o HAR (DM) | Melhor que a camada anterior (DM) |
|---|---|---|---|---|---|---|---|---|---|
| Persistência (sem IA) | 0,828 | −41,6% | 26,5 | −0,43 | 71,6% | −2,1 | 2/13 | 0/13 | – |
| HAR | 0,584 | – | 21,0 | 0,03 | 76,1% | +2,5 | 0/13 | – | – |
| + preço · Linear | 0,615 | −5,2% | 20,7 | 0,07 | 75,2% | +1,5 | 0/13 | 1/13 | 1/13 (−3,8%) |
| + preço · GBM | 0,658 | −12,7% | 21,1 | 0,01 | 74,3% | +0,6 | 1/13 | 0/13 | 0/13 (−12,8%) |
| **+ calendário eleitoral · Linear** | **0,525** | +10,2% | 20,7 | 0,05 | 75,4% | +1,7 | 0/13 | 3/13 | 2/13 (+13,0%) |
| + calendário eleitoral · GBM | 0,555 | +4,9% | 20,7 | 0,05 | 75,6% | +1,9 | 0/13 | 3/13 | 4/13 (+13,9%) |
| + calendário, pesquisas e notícias políticas · Linear | 0,534 | +8,6% | 20,9 | 0,03 | 74,9% | +1,2 | 0/13 | 1/13 | 0/13 (−1,4%) |
| + calendário, pesquisas e notícias políticas · GBM | 0,598 | −2,3% | 21,5 | −0,11 | 74,4% | +0,7 | 0/13 | 1/13 | 0/13 (−9,1%) |
| + calendário só se o ativo for sensível (pré-teste) · Linear | 0,576 | +1,4% | 20,7 | 0,08 | 75,1% | +1,5 | 0/13 | 2/13 | 0/13 (+4,3%) |
| + calendário só se o ativo for sensível (pré-teste) · GBM | 0,627 | −7,3% | 21,0 | 0,02 | 74,4% | +0,8 | 1/13 | 2/13 | 1/13 (+3,4%) |

#### Beta eleitoral (`estudo_eventos.py`, eleições de 2010 a 2026)

Quanto a volatilidade sobe, em média, durante o período eleitoral (16/ago até 5 pregões após o 2º turno), já descontado o que o HAR esperaria. Em negrito, os efeitos significativos a 5%. A última coluna é o coeficiente do choque de pesquisas (mudança na diferença entre os dois primeiros colocados), com o p-valor entre parênteses.

| # | Ativo | Grupo | Volatilidade a mais na campanha | IC 95% | p-valor | Choque de pesquisa (p-valor) |
|---|---|---|---|---|---|---|
| 1 | Banco do Brasil ON | Estatal federal | **+21,2%** | +3,6% a +41,7% | **0,020** | +0,009 (0,309) |
| 2 | Petrobras PN | Estatal federal | +17,3% | −0,5% a +38,4% | 0,064 | +0,008 (0,361) |
| 3 | Vale ON | Exportadora | +12,7% | −4,9% a +33,5% | 0,169 | +0,005 (0,483) |
| 4 | Ambev ON | Consumo | +10,7% | −1,1% a +23,8% | 0,080 | +0,007 (0,416) |
| 5 | Cemig PN | Estatal estadual | +9,0% | −5,4% a +25,5% | 0,238 | +0,009 (0,270) |
| 6 | Ibovespa | Índice | +8,8% | −7,6% a +28,0% | 0,314 | +0,002 (0,769) |
| 7 | Suzano ON | Exportadora | +8,6% | −8,0% a +28,2% | 0,343 | +0,012 (0,250) |
| 8 | Bradesco PN | Banco privado | +7,5% | −7,8% a +25,3% | 0,359 | −0,008 (0,301) |
| 9 | Axia (ex-Eletrobras) ON | Regulado (privatizada em 2022) | +6,6% | −11,8% a +28,8% | 0,512 | +0,012 (0,253) |
| 10 | WEG ON | Industrial privada | +4,3% | −8,7% a +19,1% | 0,535 | +0,008 (0,337) |
| 11 | Itaú Unibanco PN | Banco privado | −0,2% | −13,2% a +14,7% | 0,975 | +0,009 (0,281) |
| 12 | Dólar (USD/BRL) | Câmbio | −1,0% | −21,7% a +25,1% | 0,933 | +0,018 (0,097) |
| 13 | Sabesp ON | Regulado (privatizada em 2024) | −3,1% | −16,4% a +12,4% | 0,679 | +0,019 (0,019) |

A Suzano entra com 3 eleições (2018, 2022 e 2026), porque o papel só é negociado desde o fim de 2017. Nos 5 pregões após cada turno, a volatilidade ficou em média 19,9% (1º turno) e 21,7% (2º turno) acima do esperado, e ficou acima do esperado em 71% dos 122 eventos de turno; as estatais federais tiveram a maior reação ao 1º turno (+34,2%). Os detalhes por eleição estão em `resultados/risco/eventos_turnos.csv`.

#### O que os números mostram

- **O calendário eleitoral é a camada com o ganho mais consistente.** Sem notícias de mercado, a regressão linear com o calendário vence o HAR com significância em 8 de 13 ativos nos dois testes. No teste longo, ela tem o menor QLIKE. O ganho é maior nas campanhas, onde o erro cai 26% no teste 2021–2026 e 10% no teste longo, mas poucos ativos têm ganho significativo nesse recorte.
- **Pesquisas e notícias políticas ainda não se confirmam.** No teste 2021–2026, elas têm o menor QLIKE (0,199; 0,480 nas campanhas, com notícias de mercado), mas nenhum ativo melhora com significância sobre o calendário e só 2 de 13 vencem o HAR no teste completo. No teste longo, com quatro eleições no teste, elas pioram a previsão. Com tão poucas eleições, o ganho pode ser acaso.
- **O gradient boosting fica atrás da regressão linear** em quase todas as camadas, como é comum em volatilidade (o HAR é difícil de vencer com poucos dados).
- **O modo seletivo (pré-teste) não compensou** com os dados reais: ficou entre o HAR e o calendário aplicado a todos os ativos. Por isso o padrão do app continua sendo o calendário para todos.
- **Acurácia de regime:** a regra de persistência (sem IA) acerta mais o regime (65,8%, contra 61,1% do calendário sem notícias), mas erra muito mais o tamanho do risco (QLIKE 0,343 contra 0,204). Como o limiar é a mediana da própria volatilidade passada, repetir o último valor favorece essa métrica; a métrica principal é o QLIKE. As camadas com menor QLIKE não são as de maior acurácia: o HAR sozinho chega a 61,6%.
- **As notícias de mercado não melhoram a previsão.** No teste completo, a camada de notícias fica praticamente empatada com a de preço, sem nenhum ativo com melhora significativa, e o calendário tem quase o mesmo erro com e sem elas (0,205 e 0,204). Nas campanhas, há melhora significativa sobre a camada de preço em 3 de 13 ativos (Axia, Sabesp e WEG), mas o modelo continua pior que o HAR. Isso combina com a Fase 1, em que as notícias também não anteciparam o mercado.
- **O histórico menor afeta mais o gradient boosting.** Na rodada de 28/11, sem notícias e com treino desde 2009 (commit `9298b6c`), o GBM com preço teve QLIKE 0,235; com treino desde 2018, foi a 0,248. Os modelos lineares quase não mudaram (HAR: de 0,225 para 0,226; calendário: de 0,207 para 0,204).

> **Correção dos dados (28/11/2026).** Os resultados anteriores desta seção usavam preços com dias sem negociação. O Yahoo repete o último preço em feriados da B3 (como 25/01 e 09/07) e em períodos sem negócio (a Suzano aparece congelada de 2009 a 2017, e o Bradesco tem preços sem volume em 2009 e congelados de março a julho de 2010). Esses dias viravam variância quase zero, ou seja, outliers enormes no log da variância. Agora `pregoes.py` os remove. A limpeza mudou principalmente o beta eleitoral: na Petrobras, por exemplo, o mesmo cálculo dá +29,6% sem o filtro e +17,3% com ele, e o R² da regressão sobe de 0,29 para 0,43. As pesquisas e as notícias políticas também foram recoletadas nesta rodada.

**Teste com dados sintéticos.** Antes dos dados reais, o pipeline foi testado com séries simuladas de 13 ativos em que plantamos um efeito eleitoral conhecido, maior nas estatais e quase nulo nas exportadoras, industrial e consumo. O estudo de eventos recuperou a ordem dos grupos (estatais federais, câmbio e índice com o maior efeito, significativo; exportadoras, industrial e consumo perto de zero). Na previsão (teste de 2013 a 2026, só nas janelas eleitorais), o QLIKE médio foi 0,360 no HAR, 0,356 com preço, 0,329 com o calendário eleitoral e **0,324 no modo seletivo**, que também teve o menor RMSE entre as versões eleitorais. A camada de calendário sozinha melhorou muito os ativos com efeito forte (Petrobras: 0,38 contra 0,70) e piorou os ativos sem efeito; o pré-teste resolveu isso. As variáveis de pesquisa, com poucas eleições para aprender, pioraram o resultado. É o comportamento esperado com dados reais, e mostra por que cada camada precisa ser medida.

### F2.8 Aplicação (`app_risco.py`)

![Painel do Sismo (dados sintéticos de teste)](docs/app_risco_painel.png)

![Aba Carteira (dados sintéticos de teste)](docs/app_risco_carteira.png)

| Aba | Conteúdo |
|---|---|
| 🌡️ **Painel** | Volatilidade prevista do ativo, termômetro de 0 a 100 (percentil no histórico desde 2009), parcela eleitoral, próximo evento da agenda (Copom, FOMC ou eleição), previsto × realizado com as campanhas destacadas e simulação de cenários (campanha, semana após o 1º turno, entre turnos, semana após o 2º turno) |
| 📅 **Agenda** | Próximos eventos com data marcada e o pregão em que o mercado reage, e quanto o risco de cada ativo costuma subir no pregão de cada tipo de evento |
| 🏆 **Ranking** | Beta eleitoral de cada ativo com intervalo de confiança, e tabela com volatilidade prevista, parcela eleitoral e acréscimo numa campanha |
| 💼 **Carteira** | O usuário informa os pesos; o app calcula a volatilidade da carteira (com correlações dos últimos 6 meses), a parcela eleitoral, o pior cenário eleitoral e a contribuição de cada ativo para o risco |
| 🗓️ **Linha do tempo** | Curva média ao redor dos turnos por grupo, reação por eleição, competitividade e choques de pesquisa ao longo de cada ano eleitoral |
| 🗞️ **Notícias políticas** | Manchetes sobre a eleição com o tom financeiro medido pelo FinBERT |
| ✅ **Desempenho** | Comparação das camadas em walk-forward, no teste inteiro e só nas janelas eleitorais |
| 📘 **Metodologia** | Como o modelo funciona, neutralidade e limites |

**Modelo de negócio sugerido.** Assinatura para assessores e gestores independentes (painel, carteira e alertas por e-mail quando o termômetro de uma carteira passa de um nível), licença de dados (API com a volatilidade prevista e o beta eleitoral por ativo) para corretoras e plataformas, e relatórios para a imprensa em anos eleitorais. Entre eleições, o mesmo motor já cobre as reuniões do Copom e do FOMC (seção F2.6) e pode receber outros eventos com data marcada, como a divulgação de resultados das empresas.

> ⚠️ **Licença para uso comercial.** O FinBERT ajustado foi treinado com uma base CC BY-NC 4.0 (uso não comercial). Numa versão vendida, use o FinBERT-PT-BR original (Apache 2.0) ou ajuste o modelo com manchetes rotuladas pela própria equipe.

### F2.9 Como executar

```bash
pip install -r requirements.txt          # inclui lxml, beautifulsoup4 e html5lib para as pesquisas

# 0. Base de notícias de mercado da Fase 1 (se ainda não existir)
python gerar_base.py

# 1. Pesquisas eleitorais (Wikipédia, 2010 a 2026)
python coletar_pesquisas.py              # gera dados/pesquisas.csv; confira e complete se preciso

# 2. Base de cada ativo: preços, variância, notícias, calendário, pesquisas e notícias políticas
python gerar_base_risco.py               # primeira vez: a coleta de notícias políticas leva alguns minutos
python gerar_base_risco.py --sem-politica    # reaproveita as notícias políticas já salvas

# 3. Previsão em camadas, teste de 2021 a hoje (todas as camadas)
python main_risco.py
python main_risco.py --horizonte 20

# 4. Amostra longa, sem notícias: teste de 2013 a hoje (eleições de 2014, 2018, 2022 e 2026)
python main_risco.py --camadas har preco preco_calendario preco_eleicoes --inicio-teste 2013-01-01 --tag longo

# 5. Estudo de eventos e beta eleitoral
python estudo_eventos.py

# 6. Agenda de eventos: efeito de Copom, FOMC e turnos, e camadas com a agenda (teste de 2013 a hoje)
python agenda.py
python agenda.py --conferir              # confere as datas do Copom com a API do Banco Central
python main_risco.py --camadas har preco preco_agenda preco_calendario preco_calendario_agenda --inicio-teste 2013-01-01 --tag agenda

# 7. Tabelas da seção de resultados (Markdown, a partir dos CSVs)
python tabelas_resultados.py                     # teste 2021–2026
python tabelas_resultados.py --tag longo         # teste 2013–2026
python tabelas_resultados.py --tag agenda        # camadas com Copom e FOMC
python tabelas_resultados.py --beta              # beta eleitoral
python tabelas_resultados.py --agenda            # efeito de cada evento da agenda

# 8. Aplicação
streamlit run app_risco.py
```

| Opção do `main_risco.py` | Valores | Padrão |
|---|---|---|
| `--camadas` | `har`, `preco`, `noticias`, `calendario`, `eleicoes`, `preco_calendario`, `preco_eleicoes`, `preco_agenda`, `preco_calendario_agenda` (as variantes seletivas `sel_*` entram sozinhas quando a camada de calendário e a anterior rodam juntas) | todas |
| `--modelos` | `linear`, `gbm`, `lstm` (ou `--lstm`) | `linear gbm` |
| `--horizonte` | pregões | 5 |
| `--inicio-teste` | data | 2021-01-01 |
| `--passo` | pregões entre reajustes | 126 |
| `--ativos` | tickers | os 13 de `config.py` |
| `--tag` | nome do experimento | `camadas` |

**Arquivos gerados em `resultados/risco/`:** `resumo_<tag>_h<h>.csv` (média entre ativos), `metricas_<tag>_h<h>.csv` (por ativo, teste inteiro e janelas eleitorais), `previsoes_<ativo>_h<h>_<tag>.csv` (previsões fora da amostra, com a versão sem eleição), `beta_eleitoral.csv`, `eventos_turnos.csv`, `curva_eventos.csv` e `agenda_efeitos.csv`.

**Arquivos da Fase 2:**

```
├── app_risco.py            # aplicação do Sismo (Streamlit)
├── servico_risco.py        # previsão atual, ranking, carteira, cenários, linha do tempo
├── coletar_pesquisas.py    # pesquisas eleitorais da Wikipédia
├── eleicoes.py             # calendário eleitoral e variáveis de pesquisa (neutras)
├── agenda.py               # agenda Copom e FOMC, variáveis da agenda e estudo de eventos
├── volatilidade.py         # variância realizada (Garman-Klass), variáveis HAR e alvos
├── gerar_base_risco.py     # base por ativo
├── modelos_vol.py          # HAR, Ridge, gradient boosting e LSTM para volatilidade
├── avaliacao_vol.py        # QLIKE, RMSE, acurácia de regime, Diebold-Mariano
├── main_risco.py           # walk-forward em camadas
├── estudo_eventos.py       # beta eleitoral, eventos de turno e curva média
└── tabelas_resultados.py   # tabelas da seção de resultados, em Markdown
```

### F2.10 Limitações

- Poucas eleições na amostra (2010 a 2026): os intervalos de confiança do beta eleitoral são largos, e um modelo com muitas variáveis eleitorais tende a se ajustar ao ruído.
- As notícias de mercado só existem desde 2018, então as camadas com notícias têm só as eleições de 2018 e 2022 no treino.
- Cada eleição tem um contexto próprio (pandemia, crise fiscal, privatizações); o modelo mede um efeito médio.
- As pesquisas vêm da Wikipédia, mantida por voluntários; vale conferir os dados com os institutos.
- Os preços vêm do Yahoo Finance, que repete o último preço em dias sem negócio; esses dias são removidos em `pregoes.py`, mas outras falhas da fonte podem passar.
- A agenda só tem reuniões ordinárias do Copom e do FOMC; reuniões extraordinárias, divulgação de resultados das empresas e dados de inflação ainda não entram. Para datas futuras, os pregões são aproximados por dias úteis, sem os feriados da B3.
- O Sismo estima risco, não direção, e não é recomendação de investimento.

**Referências da Fase 2**

- CORSI, F. A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics*, v. 7, n. 2, p. 174–196, 2009.
- GARMAN, M. B.; KLASS, M. J. On the Estimation of Security Price Volatilities from Historical Data. *The Journal of Business*, v. 53, n. 1, p. 67–78, 1980.
- PATTON, A. J. Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, v. 160, n. 1, p. 246–256, 2011.
- DIEBOLD, F. X.; MARIANO, R. S. Comparing Predictive Accuracy. *Journal of Business & Economic Statistics*, v. 13, n. 3, p. 253–263, 1995.
- HARVEY, D.; LEYBOURNE, S.; NEWBOLD, P. Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, v. 13, n. 2, p. 281–291, 1997.
- NEWEY, W. K.; WEST, K. D. A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica*, v. 55, n. 3, p. 703–708, 1987.
- MACKINLAY, A. C. Event Studies in Economics and Finance. *Journal of Economic Literature*, v. 35, n. 1, p. 13–39, 1997.
- BIALKOWSKI, J.; GOTTSCHALK, K.; WISNIEWSKI, T. P. Stock market volatility around national elections. *Journal of Banking & Finance*, v. 32, n. 9, p. 1941–1953, 2008.

---

## 1. Resumo e principais resultados

O AlphaPulse coleta notícias financeiras reais, mede o sentimento de cada manchete com um modelo de linguagem especializado em finanças (FinBERT-PT-BR, ajustado neste projeto) e combina esse sentimento com o histórico de preços do Ibovespa para tentar antecipar o próximo pregão.

O projeto tem duas conclusões, ambas medidas sem vazamento de dados:

1. **A IA lê notícias financeiras brasileiras com 88,4% de acerto.** O fine-tuning do FinBERT-PT-BR elevou a acurácia de 77,1% para 88,4% em notícias rotuladas por especialistas, nunca vistas no treino.
2. **Notícia não vira previsão confiável do preço de amanhã.** Com validação walk-forward em 630 pregões (abr/2024 a nov/2026), nenhuma das 17 configurações testadas superou o acaso com significância estatística, nem para a direção nem para o risco do próximo pregão. O resultado é coerente com a hipótese de mercados eficientes.

| Componente | Métrica | Resultado | Referência | Conclusão |
|---|---|---|---|---|
| **Sentimento** (FinBERT-PT-BR ajustado) | Acurácia, validação cruzada em 5 divisões | **88,4% ± 1,1%** | 77,1% do modelo original; 57,5% chutando a classe mais comum | ✅ Validado |
| **Direção do próximo pregão** (melhor: Transformer, early fusion) | Acurácia walk-forward, 630 pregões | 52,9% ± 0,4% | 51,1% (chute constante); p = 0,20 | ❌ Não significativo |
| **Risco do próximo pregão** (melhor: LSTM) | Acurácia walk-forward, 630 pregões | 54,1% ± 0,8% | 51,0% (chute constante); p = 0,074 | ❌ Não significativo |

---

## 2. Problema

**Quem enfrenta:** o investidor pessoa física, que não consegue acompanhar o volume diário de notícias sobre a bolsa nem separar o que é relevante do que é ruído.

**O que se propõe melhorar:** transformar o noticiário em um indicador objetivo (o "termômetro de sentimento") e verificar, com rigor, se esse indicador ajuda a antecipar o comportamento do mercado.

**Papel da IA:**

| Tarefa | Entrada | Saída | Decisão apoiada |
|---|---|---|---|
| Classificar o sentimento de cada notícia | Manchete em português | P(positiva), P(negativa), P(neutra) | Leitura rápida do humor do noticiário |
| Prever a direção do próximo pregão | Preços dos últimos 30 pregões + sentimento | P(alta) | Experimental (ver resultados) |
| Prever o risco do próximo pregão | Volatilidade recente + volume e tom das notícias | P(oscilação acima do normal) | Experimental (ver resultados) |

---

## 3. Visão geral da solução

```mermaid
flowchart LR
    A["Preços diários<br/>yfinance (^BVSP)"] --> D["Base diária<br/>preços + sentimento"]
    B["Notícias<br/>Google News RSS<br/>Suno Notícias (WordPress)"] --> C["FinBERT-PT-BR<br/>ajustado"]
    C --> D
    D --> E["Ramo temporal<br/>LSTM, Bi-LSTM, CNN,<br/>Transformer, MLP, SVM,<br/>regressão logística"]
    D --> F["Ramo de texto<br/>calibração do sentimento"]
    E --> G["Late fusion<br/>média das probabilidades"]
    F --> G
    D --> H["Early fusion<br/>preço + texto por dia<br/>Transformer ou LSTM"]
    G --> I["Avaliação walk-forward<br/>5 folds, p-valor"]
    H --> I
    I --> J["Aplicação web<br/>Streamlit"]
    C --> J
```

O pipeline tem três etapas, cada uma com um script próprio:

| Etapa | Script | O que faz |
|---|---|---|
| 1. Dados | `gerar_base.py` | Baixa os pregões, coleta notícias, pontua o sentimento e gera a base diária |
| 2. Linguagem | `avaliar_finbert.py`, `finetune_finbert.py` | Valida e ajusta o FinBERT-PT-BR com notícias rotuladas |
| 3. Mercado | `main_ensemble.py` | Treina e avalia os modelos de previsão com walk-forward |
| PoC | `app.py` | Interface web com sentimento, análise de manchetes, sinais e validação |

---

## 4. Dados

### 4.1 Preços

| Item | Detalhe |
|---|---|
| Fonte | Yahoo Finance, via biblioteca `yfinance` (gratuita) |
| Ativo | Ibovespa (`^BVSP`) |
| Período | mar/2018 a nov/2026 (2.095 pregões com alvo definido) |
| Campos | Abertura, máxima, mínima, fechamento, fechamento ajustado e volume |

Durante o horário de negociação, o candle do dia ainda está incompleto; ele é descartado até as 18h (Brasília).

### 4.2 Notícias

| Fonte | Acesso | Como é coletada |
|---|---|---|
| Google News RSS | Gratuito, sem chave | Busca semanal por `Ibovespa OR "Bolsa brasileira"`. Quando uma semana atinge o limite de 100 itens, a janela é dividida ao meio recursivamente (janelas adaptativas) |
| Suno Notícias | API pública do WordPress, sem chave | Busca mensal por termo, paginada de 100 em 100 |

A coleta usada nos experimentos reuniu mais de 11 mil manchetes únicas. Cada janela concluída é registrada em um banco SQLite: se a coleta for interrompida, ela recomeça de onde parou. O GDELT foi testado e descartado, porque bloqueava as requisições com frequência (HTTP 429).

### 4.3 Base rotulada para o componente de linguagem

| Item | Detalhe |
|---|---|
| Base | `Labeled.zip` de Carosia, Silva e Coelho (2022), Repositório de Dados de Pesquisa da Unicamp |
| DOI | [10.25824/redu/GFJHFK](https://doi.org/10.25824/redu/GFJHFK) |
| Licença | CC BY-NC 4.0 |
| Notícias únicas usadas | 1.579 (66 duplicadas ou com rótulos conflitantes removidas) |
| Classes | 632 negativas, 856 positivas, 91 neutras |

A base tem dois formatos: manchetes com rótulo binário (`1|manchete`) e notícias do Bradesco com duas anotações no cabeçalho (−1, 0 ou 1). No segundo formato, interpretamos as anotações como dois anotadores e usamos só as 315 notícias em que eles concordam; as 103 com discordância foram descartadas. Essa interpretação não está documentada pelos autores da base.

### 4.4 Prevenção de vazamento de dados

| Risco | Salvaguarda |
|---|---|
| Notícia publicada depois do fechamento ser usada no mesmo dia | Notícias a partir das 17h (Brasília) contam para o pregão seguinte |
| Notícia de fim de semana ou feriado | Associada ao próximo pregão (`merge_asof` para frente) |
| Mesma manchete em vários veículos | Deduplicação por hash do título normalizado; fica a ocorrência mais antiga |
| Embaralhar a série temporal | Divisões sempre cronológicas |
| Normalização "conhecer" o futuro | `StandardScaler` ajustado só nos dados de treino de cada fold |
| Alvo cruzar a fronteira entre blocos | Purga de *h* pregões entre treino, validação, meta e teste (*h* = horizonte) |
| Escolher hiperparâmetros ou limiares no teste | Tudo é escolhido na validação ou no bloco meta; o teste é usado uma única vez |
| Avaliar o FinBERT ajustado com notícias do treino | Conjunto de teste separado e validação cruzada |

---

## 5. Componente de linguagem: FinBERT-PT-BR

### 5.1 Modelo base

O [FinBERT-PT-BR](https://huggingface.co/lucas-leme/FinBERT-PT-BR) (Santos, Bianchi e Costa, 2023) é um BERT derivado do BERTimbau, adaptado a textos do mercado financeiro brasileiro e treinado para classificar sentimento em três classes: positivo, negativo e neutro.

O score de cada manchete é:

```
score = P(positivo) − P(negativo)        intervalo: [−1, 1]
```

O sentimento diário de cada pregão é a média dos scores ponderada pela confiança do modelo (1 − P(neutro)), para que manchetes ambíguas pesem menos.

### 5.2 Validação do modelo original

Antes de usar o modelo, medimos seu desempenho na base rotulada da Unicamp (`avaliar_finbert.py`):

| Conjunto | Notícias | Acurácia | Baseline | F1 macro | ROC-AUC |
|---|---|---|---|---|---|
| Positivas × negativas, todas as fontes | 1.488 | 77,1% | 57,5% | 0,770 | 0,906 |
| Somente manchetes rotuladas | 1.264 | 77,5% | 56,5% | 0,774 | 0,902 |
| Somente notícias com 2 anotadores | 224 | 75,0% | 63,4% | 0,749 | 0,926 |
| Três classes (com neutras) | 315 | 54,6% | 45,1% | 0,548 | — |

Dois problemas apareceram:

- **Viés pessimista:** recall de 95,7% nas notícias negativas, mas só 63,3% nas positivas. O score médio de uma notícia positiva era +0,12, quase neutro.
- **Falta de contexto de mercado:** em "Dólar volta a cair e vai a R$ 4,01", o modelo reagia à palavra "cair" e respondia negativo, embora dólar em queda costume ser positivo para a bolsa brasileira.

**Onde o modelo original errava:**

| Padrão | Exemplo | Taxa de erro |
|---|---|---|
| Manchetes com movimentos opostos | "Petrobras salta 4% e BRF cai 3,5%" | 35,7% (contra 21,7% nas demais) |
| Direção do dólar | "Dólar volta a cair e vai a R$ 4,01" | 26,7% |
| Vocabulário jurídico ou político | Manchetes positivas com "condenação" ou "denúncia" | Score perto de zero |

### 5.3 Fine-tuning

Foi feito um **ajuste completo** (*full fine-tuning*): todos os pesos do modelo, cerca de 110 milhões de parâmetros, foram atualizados. As três saídas originais (positivo, negativo, neutro) foram mantidas; nenhuma camada nova foi criada.

**Divisão dos dados** (estratificada por fonte e classe):

| Conjunto | Notícias | Uso |
|---|---|---|
| Treino | 1.105 (70%) | Ajuste dos pesos |
| Validação | 158 (10%) | Escolha da melhor época |
| Teste | 316 (20%) | Avaliação final; nunca entra no treino |

**Configuração do treino** (`finetune_finbert.py`):

| Componente | Valor | Motivo |
|---|---|---|
| Otimizador | AdamW, taxa de aprendizado 2×10⁻⁵ | Taxa baixa, padrão para BERT: ajusta sem apagar o conhecimento prévio |
| Weight decay | 0,01 (exceto bias e LayerNorm) | Regularização |
| Agenda da taxa | Warmup linear em 10% dos passos e decaimento linear | Evita que os primeiros lotes desestabilizem o modelo |
| Função de perda | Entropia cruzada com pesos de classe | Compensa a classe neutra rara (peso ≈ 5,8 contra ≈ 0,6 a 0,8 das demais) |
| Lote / tamanho máximo do texto | 16 manchetes / 96 tokens | Cabe nos 4 GB da GPU usada |
| Precisão mista | float16 com GradScaler | Metade da memória |
| Limite de gradiente | Norma máxima 1,0 | Estabilidade |
| Épocas | Até 5, parada antecipada com paciência 2 pelo F1 macro de validação | Com poucos dados, mais épocas levam a overfitting |

**Curva de treino** (execução que gerou o modelo salvo):

| Época | Perda no treino | Acurácia na validação | F1 macro na validação |
|---|---|---|---|
| 1 | 0,733 | 84,6% | 0,845 |
| 2 | 0,365 | 84,6% | 0,842 |
| **3** | **0,159** | **87,3%** | **0,869** |
| 4 | 0,094 | 87,3% | 0,868 |
| 5 | 0,044 | 86,6% | 0,861 |

A perda de treino continuou caindo, mas a validação parou de melhorar depois da época 3, início do overfitting. Os pesos da época 3 foram restaurados e salvos.

### 5.4 Resultados do fine-tuning

**Validação cruzada em 5 divisões** (média ± desvio no teste de cada divisão; cada notícia foi usada como teste uma vez):

| Versão | Acurácia | F1 macro | ROC-AUC | Recall negativas | Recall positivas | 3 classes |
|---|---|---|---|---|---|---|
| FinBERT original | 77,1% ± 2,8 | 0,770 | 0,906 | 95,7% | 63,3% | 61,9% |
| Original + limiar calibrado | 83,1% ± 1,3 | 0,827 | 0,906 | 80,5% | 84,9% | 61,9% |
| **FinBERT ajustado** | **88,4% ± 1,1** | **0,881** | **0,958** | **88,0%** | **88,7%** | **86,6%** |
| Ajustado + limiar calibrado | 88,9% ± 1,0 | 0,886 | 0,958 | 85,8% | 91,2% | 86,6% |

Baseline (classe majoritária): 57,5%.

**Leitura dos resultados:**

- O ajustado supera em 5,3 pontos a melhor versão do original (a de limiar calibrado), uma diferença bem maior que a variação entre divisões.
- A ROC-AUC subiu de 0,906 para 0,958: o modelo passou a ordenar melhor as notícias, e não apenas a cortar no ponto certo.
- O viés pessimista desapareceu: os dois recalls ficaram em torno de 88%.
- Calibrar o limiar do modelo ajustado não traz ganho significativo; o app usa o limiar padrão.

Em uma divisão única (teste de 316 notícias), o modelo salvo atingiu 91,6% de acurácia, com 12 negativas e 13 positivas classificadas incorretamente. O número de referência é o da validação cruzada (88,4%), mais robusto.

---

## 6. Previsão de mercado

### 6.1 Alvos

| Alvo | Definição | Classe 1 no período |
|---|---|---|
| **Direção** (`--alvo direcao`) | Fechamento(t+h) > Fechamento(t) | 51,5% de altas |
| **Risco** (`--alvo risco`) | Oscilação média dos próximos *h* pregões acima da mediana dessa mesma medida nos 60 pregões anteriores | 50,2% de dias de risco alto |

O horizonte *h* padrão é 1 pregão; também foi testado *h* = 5 para o risco.

### 6.2 Features

| Ramo | Features |
|---|---|
| Preço | Retorno logarítmico, amplitude intradiária, corpo do candle, distância do preço às médias móveis de 5, 10, 20 e 50 pregões, volatilidade de 20 pregões, RSI de 14 períodos e variação do volume |
| Preço (modelos tabulares) | As anteriores + retornos dos 5 pregões anteriores |
| Texto | Sentimento ponderado do pregão e sua média de 5 pregões |
| Extras do alvo de risco | Retorno absoluto, volatilidade de 5 pregões, razão entre as volatilidades de 5 e 20 pregões, volume de notícias e proporção de notícias negativas |

Todas as features usam só informação disponível até o fechamento do dia *t*.

### 6.3 Modelos

| Modelo | Tipo | Entrada | Configuração principal |
|---|---|---|---|
| LSTM | Rede recorrente (PyTorch) | Janela de 30 pregões | 32 unidades, dropout 0,3 |
| Bi-LSTM | Rede recorrente bidirecional | Janela de 30 pregões | 32 unidades por sentido, dropout 0,3 |
| CNN 1D | Rede convolucional | Janela de 30 pregões | 2 camadas de 32 filtros (kernel 3), Global Average Pooling |
| Transformer | Encoder com autoatenção | Janela de 30 pregões | d_model 32, 4 cabeças, 2 camadas, ~25 mil parâmetros |
| MLP | Perceptron multicamadas | Dia *t* + 5 lags | Camadas (64, 32), BatchNorm, dropout 0,3 |
| SVM | Clássico (scikit-learn) | Dia *t* + 5 lags | Kernel RBF; C escolhido pela AUC de validação; calibração de Platt |
| Regressão logística | Estatístico clássico | Dia *t* + 5 lags | C escolhido pela AUC de validação |
| Ramo de texto | Regressão logística | Sentimento do FinBERT | Converte o sentimento em P(classe 1) |

As redes PyTorch usam Adam (taxa 10⁻³; 5×10⁻⁴ no Transformer), perda BCE com peso de classe, limite de gradiente 1,0 e parada antecipada pela perda de validação. Modelos estocásticos foram treinados com 3 sementes (42, 43, 44), e as tabelas mostram média ± desvio.

### 6.4 Estratégias de fusão

| Estratégia | Como funciona |
|---|---|
| **Late fusion** | Cada ramo é treinado sozinho; as probabilidades de saída são combinadas por média simples (padrão), média ponderada pela AUC no bloco meta, ou *stacking* (regressão logística com pesos não negativos sobre os logits) |
| **Early fusion** | Preço e sentimento são concatenados em cada dia da janela, e um único modelo sequencial (Transformer ou LSTM) aprende com os dois |

Uma versão anterior com *joint fusion* (ramos unidos nas camadas intermediárias) teve desempenho pior e foi substituída.

### 6.5 Protocolo de avaliação: walk-forward

```
fold 1: [ treino ............ ][val][meta][teste 1]
fold 2: [ treino ................... ][val][meta][teste 2]
fold 3: [ treino .......................... ][val][meta][teste 3]
fold 4: [ treino ................................. ][val][meta][teste 4]
fold 5: [ treino ........................................ ][val][meta][teste 5]
```

| Bloco | Tamanho | Uso |
|---|---|---|
| Treino | 1.183 a 1.687 pregões (cresce a cada fold) | Ajuste dos modelos |
| Validação | ~126 pregões | Parada antecipada e hiperparâmetros |
| Meta | ~126 pregões | Ajuste da fusão e do limiar da previsão seletiva |
| Teste | 126 pregões por fold (630 no total) | Avaliação; de 29/04/2024 a 10/11/2026 |

Em cada fold os modelos são treinados do zero só com o passado daquele período.

### 6.6 Métricas

| Métrica | O que mede |
|---|---|
| Acurácia | Percentual de pregões com a classe correta |
| Baseline | Acurácia de sempre prever a classe mais comum no teste |
| Ganho (p.p.) | Acurácia − baseline |
| p-valor | Teste binomial unilateral: chance de acertar tanto ou mais chutando. Com *h* > 1, usa só um dia a cada *h* para não contar alvos sobrepostos |
| ROC-AUC | Capacidade de ordenar dias da classe 1 acima dos da classe 0, independente do limiar |
| F1 macro | Equilíbrio entre as duas classes |
| Folds acima do baseline | Em quantos dos 5 períodos o modelo superou o chute; indica estabilidade |
| Backtest | Retorno de ficar comprado só nos dias sinalizados, contra o buy & hold. Sem custos de corretagem |

Um modelo só é considerado melhor que o acaso com **ganho positivo, p < 0,05 e acerto acima do baseline na maioria dos folds**.

---

## 7. Resultados da previsão de mercado

### 7.1 Direção do próximo pregão

630 pregões fora da amostra; baseline 51,1%; buy & hold +32,1% no período.

| Configuração | Acurácia | Ganho (p.p.) | p-valor | ROC-AUC | Folds acima |
|---|---|---|---|---|---|
| **Transformer, early fusion** | **52,9% ± 0,4** | +1,8 | 0,199 | 0,523 | 1/5 |
| LSTM, early fusion | 52,3% ± 0,7 | +1,2 | 0,305 | 0,526 | 2/5 |
| Texto sozinho | 51,9% | +0,8 | 0,360 | 0,494 | 2/5 |
| CNN | 50,8% ± 2,0 | −0,3 | 0,542 | 0,495 | 1/5 |
| Regressão logística | 50,8% | −0,3 | 0,579 | 0,534 | 3/5 |
| Transformer | 50,3% ± 1,1 | −0,8 | 0,652 | 0,496 | 1/5 |
| SVM | 50,2% | −1,0 | 0,698 | 0,483 | 1/5 |
| Transformer + texto (late) | 50,1% ± 0,4 | −1,1 | 0,712 | 0,489 | 1/5 |
| Regressão logística + texto (late) | 49,5% | −1,6 | 0,799 | 0,523 | 0/5 |
| CNN + texto (late) | 49,3% ± 1,6 | −1,9 | 0,763 | 0,495 | 0/5 |
| LSTM + texto (late) | 48,8% ± 0,9 | −2,3 | 0,861 | 0,484 | 0/5 |
| MLP + texto (late) | 48,7% ± 0,6 | −2,4 | 0,882 | 0,490 | 1/5 |
| MLP | 48,3% ± 0,3 | −2,9 | 0,927 | 0,492 | 1/5 |
| Bi-LSTM | 47,9% ± 1,2 | −3,2 | 0,920 | 0,479 | 1/5 |
| LSTM | 47,8% ± 1,1 | −3,3 | 0,933 | 0,486 | 0/5 |
| SVM + texto (late) | 47,8% | −3,3 | 0,957 | 0,483 | 0/5 |
| Bi-LSTM + texto (late) | 46,9% ± 1,5 | −4,2 | 0,955 | 0,471 | 1/5 |

O fold 5 (mai a nov/2026) teve só 42,9% de dias de alta, contra 50% a 58% nos anteriores, e quase todos os modelos tiveram o pior desempenho nele.

### 7.2 Risco do próximo pregão (h = 1)

Baseline 51,0%. A regra de **persistência** (sem IA) prevê risco alto quando a oscilação dos últimos 5 pregões está acima da sua mediana de 60 pregões.

| Configuração | Acurácia | Ganho (p.p.) | p-valor | ROC-AUC | Folds acima |
|---|---|---|---|---|---|
| SVM | 54,3% | +3,3 | 0,051 | 0,541 | 3/5 |
| **LSTM** | **54,1% ± 0,8** | +3,2 | 0,074 | 0,544 | **4/5** |
| Bi-LSTM | 53,6% ± 0,8 | +2,6 | 0,118 | 0,543 | 3/5 |
| LSTM, early fusion | 52,9% ± 0,1 | +1,9 | 0,180 | 0,528 | 3/5 |
| Bi-LSTM + texto (late) | 52,4% ± 0,6 | +1,5 | 0,250 | 0,520 | 2/5 |
| Transformer, early fusion | 51,9% ± 0,8 | +1,0 | 0,341 | 0,509 | 2/5 |
| LSTM + texto (late) | 51,6% ± 0,5 | +0,6 | 0,394 | 0,518 | 3/5 |
| MLP | 51,5% ± 0,8 | +0,5 | 0,415 | 0,529 | 3/5 |
| Transformer | 50,7% ± 0,7 | −0,2 | 0,554 | 0,495 | 2/5 |
| **Persistência (regra, sem IA)** | 50,2% | −0,8 | 0,669 | 0,507 | 2/5 |
| CNN | 50,0% ± 0,7 | −1,0 | 0,687 | 0,493 | 2/5 |
| Texto sozinho | 50,0% | −1,0 | 0,698 | 0,505 | 2/5 |
| Regressão logística | 50,0% | −1,0 | 0,698 | 0,519 | 1/5 |

As demais combinações com late fusion ficaram entre 50,2% e 51,0%.

### 7.3 Risco em 5 pregões (h = 5)

Baseline 52,4%. Os p-valores usam ~126 períodos independentes (um a cada 5 dias).

| Configuração | Acurácia | p-valor | ROC-AUC | Folds acima |
|---|---|---|---|---|
| LSTM + texto (late) | 54,7% ± 1,2 | 0,787 | 0,534 | 2/5 |
| **Persistência (regra, sem IA)** | 54,4% | 0,163 | 0,559 | 1/5 |
| LSTM, early fusion | 54,3% ± 1,5 | 0,636 | 0,528 | 2/5 |
| LSTM | 54,1% ± 1,0 | 0,535 | 0,548 | 2/5 |
| Bi-LSTM | 53,9% ± 0,7 | 0,314 | 0,521 | 2/5 |
| Transformer, early fusion | 47,4% ± 2,0 | 0,866 | 0,430 | 1/5 |

No horizonte de 5 dias, a regra de persistência empatou com os melhores modelos.

### 7.4 Previsão seletiva

O modelo só emite sinal nos dias de maior confiança. O limiar de confiança é escolhido no bloco meta de cada fold e aplicado ao teste. Exemplo para o risco (h = 1):

| Configuração | 100% dos dias | 50% | 30% | 20% |
|---|---|---|---|---|
| LSTM | 54,1% (p = 0,074) | 55,1% (p = 0,038) | 55,6% (p = 0,057) | 54,4% (p = 0,189) |
| Texto sozinho | 50,0% (p = 0,698) | 51,4% (p = 0,396) | 53,0% (p = 0,197) | 57,5% (p = 0,034) |
| Persistência | 50,2% (p = 0,669) | 50,6% (p = 0,830) | 52,1% (p = 0,846) | 54,7% (p = 0,819) |

Foram testadas cerca de 70 combinações de modelo e cobertura. Com tantos testes, 3 a 4 resultados com p < 0,05 são esperados por acaso, então os dois valores abaixo de 0,05 **não são tratados como evidência**.

> Observação: o arquivo `resultados/seletiva_comparacao_risco_h5.csv` foi gerado antes da correção do p-valor seletivo para alvos sobrepostos e superestima a significância. Para h = 5, use a tabela principal (seção 7.3).

---

## 8. Discussão e análise crítica

### O que funciona

- **Leitura de notícias:** o FinBERT-PT-BR ajustado atinge 88,4% de acerto e corrigiu o viés pessimista do modelo original. A acurácia sobe ainda mais nas notícias em que o modelo está confiante.
- **Early fusion acima de late fusion:** na direção, as duas configurações de early fusion ficaram à frente de todas as de late fusion. A explicação provável é que o modelo aprende interações entre preço e sentimento (por exemplo, notícia negativa em dia de queda forte), enquanto o late fusion só combina duas probabilidades independentes. O ganho, porém, não é significativo.
- **Modelos simples são competitivos:** com cerca de 1.200 a 1.700 amostras de treino por fold, SVM e regressão logística igualaram ou superaram redes profundas em vários cenários.

### O que não funciona, e por quê

- **Sentimento melhor não virou previsão melhor.** O FinBERT ajustado acerta 88% das notícias, mas o sentimento diário tem ROC-AUC de 0,49 para prever a direção do dia seguinte. O gargalo está na relação entre notícia e preço, não na leitura da notícia.
- **Eficiência de mercado.** Informação pública tende a ser incorporada ao preço rapidamente (Fama, 1970). Prever a direção diária de um índice amplo e líquido com dados públicos é, por isso, próximo do acaso.
- **Mudança de regime.** Modelos aprendem padrões de um período (treino com o crash de 2020 e anos laterais) que se invertem em outro (teste com alta de 32%). Isso explica as LSTMs sistematicamente abaixo de 50% na direção.
- **Teto natural do alvo de risco diário.** A volatilidade se agrupa no tempo (Cont, 2001), mas a oscilação de um único dia tem muito ruído próprio. Mesmo conhecendo a volatilidade, não dá para saber se um dia específico ficará acima da mediana.
- **Late fusion pode atrapalhar.** O ramo de texto sozinho gera probabilidades quase constantes, perto de 50%. Na média com o modelo temporal, ele puxa as previsões para 0,5 e inverte decisões perto do limiar.

### Vieses e uso responsável

| Ponto | Descrição |
|---|---|
| Viés de cobertura | O noticiário dá mais destaque a quedas e riscos |
| Viés de fonte | Duas fontes (Google News e Suno); o agregador do Google tem sua própria seleção |
| Viés temporal da base rotulada | As notícias rotuladas são de anos anteriores ao período de teste |
| Comparações múltiplas | Muitas configurações testadas; resultados isolados com p < 0,05 podem ser acaso |
| Backtest | Sem custos de corretagem, impostos e *slippage*; centenas de operações no período |
| Privacidade | Só dados públicos de mercado e notícias; nenhum dado pessoal é coletado |
| Uso | Ferramenta de apoio à leitura do noticiário. **Não é recomendação de investimento** |

---

## 9. Aplicação web (PoC)

Construída em Streamlit (`app.py`), lê os resultados gerados pelos scripts, sem números fixos no código.

| Aba | Conteúdo |
|---|---|
| 📰 **Sentimento** (principal) | Último fechamento do Ibovespa, termômetro de sentimento do pregão e dos últimos 5 pregões, gráfico de 120 pregões com sentimento e preço, e cards das manchetes com filtro por classe |
| 🔎 **Analisar manchete** | O usuário digita qualquer manchete e o FinBERT ajustado mostra a classe e as três probabilidades |
| 📈 **Sinais experimentais** | Direção (Transformer, early fusion) e risco (LSTM) do próximo pregão, sempre ao lado do desempenho medido em walk-forward |
| ✅ **Validação** | Tabelas do fine-tuning e do walk-forward, lidas da pasta `resultados/` |
| ⚠️ **Limitações** | Análise crítica e uso responsável |

O botão **Atualizar preços e notícias** roda o `gerar_base.py`: baixa o último pregão, coleta notícias novas e pontua só as inéditas.

---

## 10. Estrutura do repositório

```
AlphaPulse/
├── app.py                  # aplicação web (Streamlit)
├── servico_app.py          # lógica do app, separada da interface
├── config.py               # parâmetros centrais (ativo, período, fontes, modelo)
│
├── gerar_base.py           # etapa 1: pregões + notícias + sentimento
├── pregoes.py              # download dos preços (yfinance)
├── noticias.py             # coleta: Google News RSS e API WordPress (Suno)
├── sentimento.py           # FinBERT e agregação do sentimento por pregão
├── banco.py                # armazenamento em SQLite (notícias e checkpoints)
│
├── avaliar_finbert.py      # etapa 2: validação do FinBERT na base rotulada
├── finetune_finbert.py     # etapa 2: fine-tuning e validação cruzada
├── publicar_modelo.py      # publica o modelo ajustado no Hugging Face Hub
│
├── main_ensemble.py        # etapa 3: experimentos (direção, risco, fusões)
├── dados_modelo.py         # features, alvos e folds walk-forward
├── ensemble.py             # estratégias de late fusion
├── avaliacao.py            # métricas, p-valor e previsão seletiva
├── modelos/
│   ├── treino_torch.py     # treino comum às redes PyTorch
│   ├── modelo_lstm.py
│   ├── modelo_bilstm.py
│   ├── modelo_cnn.py
│   ├── modelo_transformer.py
│   ├── modelo_mlp.py
│   ├── modelo_svm.py
│   ├── modelo_regressao.py
│   └── modelo_texto.py     # ramo de texto
│
├── resultados/             # métricas (CSV), matrizes de confusão e modelos dos sinais
└── requirements.txt
```

**Não versionados** (ver `.gitignore`):

| Pasta ou arquivo | Como obter |
|---|---|
| `dados/` | `python gerar_base.py` |
| `modelos_finbert/` (415 MB) | Hugging Face Hub (seção 11.2) ou `python finetune_finbert.py` |
| `Labeled.zip` | [Repositório da Unicamp](https://doi.org/10.25824/redu/GFJHFK) |

---

## 11. Como executar

### 11.1 Ambiente

Testado com Python 3.11 no Windows, com GPU NVIDIA GeForce RTX 3050 (4 GB). Funciona em CPU, mais devagar.

```bash
conda create -n deep_env python=3.11
conda activate deep_env
pip install -r requirements.txt

# PyTorch com GPU (ajuste cu126 à versão de CUDA do seu driver)
pip install --upgrade "torch>=2.6" --index-url https://download.pytorch.org/whl/cu126
```

Use PyTorch 2.6 ou superior: o `transformers` bloqueia versões anteriores ao carregar modelos no formato `.bin` (vulnerabilidade CVE-2025-32434).

### 11.2 Modelo de sentimento

Use o modelo ajustado publicado no Hugging Face, definindo em `config.py`:

```python
"modelo": "<usuario-hf>/finbert-pt-br-ft",
```

Ou treine o seu (cerca de 1 minuto em GPU) e aponte para a pasta local:

```bash
python finetune_finbert.py --arquivo Labeled.zip          # treina, avalia e salva
python finetune_finbert.py --arquivo Labeled.zip --cv 5   # validação cruzada (opcional)
```

```python
"modelo": "modelos_finbert/finbert-pt-br-ft",
```

### 11.3 Passo a passo

```bash
# 1. Base de dados (primeira vez: 20 a 40 minutos, por causa da coleta de notícias)
python gerar_base.py

# 2. Validação do FinBERT original (opcional)
python avaliar_finbert.py --arquivo Labeled.zip

# 3. Comparação completa (30 a 60 minutos em GPU cada)
python main_ensemble.py --comparar
python main_ensemble.py --alvo risco --comparar
python main_ensemble.py --alvo risco --comparar --horizonte 5

# 4. Modelos usados pelos sinais do app
python main_ensemble.py --temporal transformer --modo early
python main_ensemble.py --alvo risco --temporal lstm

# 5. Aplicação web
streamlit run app.py
```

**Opções úteis do `main_ensemble.py`:**

| Opção | Valores | Padrão |
|---|---|---|
| `--alvo` | `direcao`, `risco` | `direcao` |
| `--temporal` | `lstm`, `bilstm`, `cnn`, `transformer`, `mlp`, `svm`, `logistica` | `lstm` |
| `--modo` | `late`, `early` | `late` |
| `--fusao` | `media`, `ponderada`, `stacking` | `media` |
| `--horizonte` | inteiro (pregões) | 1 |
| `--folds` / `--tam-teste` | número de folds / pregões por fold | 5 / 126 |
| `--sementes` | número de sementes | 3 |

### 11.4 Arquivos gerados em `resultados/`

| Arquivo | Conteúdo |
|---|---|
| `finetune_finbert_cv.csv` | Validação cruzada do fine-tuning |
| `validacao_finbert.csv` | Cada notícia rotulada com as probabilidades do FinBERT original |
| `metricas_comparacao_*.csv` | Tabelas da seção 7 |
| `folds_comparacao_*.csv` | Acurácia por fold |
| `seletiva_comparacao_*.csv` | Previsão seletiva |
| `<alvo>_<modelo>_<modo>_h<h>_*` | Previsões do teste, matrizes de confusão e modelo salvo de uma configuração |

Arquivos sem o sufixo `_direcao_` ou `_risco_` (como `metricas_comparacao.csv` e `metricas_lstm_media.csv`) são de uma versão anterior com divisão única treino/teste (ver seção 12).

---

## 12. Histórico do desenvolvimento

| Etapa | O que foi feito | Resultado | Lição |
|---|---|---|---|
| 1 | CNN-LSTM com dois ramos unidos nas camadas internas (*joint fusion*), Keras, divisão única | Perto de 50% | Coleta real exigiu tratar limites de API (GDELT), datas e CSVs corrompidos |
| 2 | OS-CNN, melhor modelo em Moreira et al. (2025) para a Selic, reimplementada em PyTorch | 45,1% (baseline 51,8%) | Arquitetura boa para séries suaves não se transfere para a direção diária de ações |
| 3 | Reestruturação: módulos, SQLite, nova fonte (Suno), late fusion com 6 modelos | Melhor: SVM + texto, 53,4% (p = 0,26) | Um único período de teste não basta para comparar modelos |
| 4 | Walk-forward com 5 folds, Transformer, early fusion e ramo de texto simplificado | Melhor: Transformer early, 52,9% (p = 0,20) | Ganhos pequenos e instáveis entre folds |
| 5 | Validação e fine-tuning do FinBERT | 77,1% → 88,4% | O componente de linguagem é a parte da IA que comprovadamente funciona |
| 6 | Alvo de risco, baseline de persistência e previsão seletiva | Melhor: LSTM, 54,1% (p = 0,074) | Nem o risco diário chegou à significância |
| 7 | Aplicação reconstruída em torno dos resultados validados | PoC funcional | Mostrar o desempenho medido ao lado de cada sinal |

---

## 13. Limitações e trabalhos futuros

**Limitações**

- A acurácia de 88,4% vale para notícias semelhantes às da base rotulada. As manchetes de 2024 a 2026 usadas no app não foram rotuladas, então o desempenho nelas não foi medido diretamente.
- Manchetes com movimentos opostos ("Petrobras sobe e BRF cai") recebem um único score.
- Apenas um ativo (Ibovespa) e duas fontes de notícias.
- Um único período de mercado (2024 a 2026) para o teste walk-forward.

**Trabalhos futuros**

1. Rotular algumas centenas de manchetes recentes para medir o FinBERT no período do app.
2. Sentimento por entidade (empresa citada), para tratar manchetes mistas.
3. Usar os *embeddings* do FinBERT, e não só o score, como entrada dos modelos.
4. Ações individuais, em que notícias específicas podem ter efeito mais direto que no índice.
5. Variáveis externas defasadas (dólar, S&P 500, VIX, juros futuros).
6. Backtest com custos de transação e métricas de risco (Sharpe, drawdown).

---

## 14. Referências

**Dados e modelos usados**

- CAROSIA, A. E. de O.; SILVA, A. E. A. da; COELHO, G. P. *Replication data for: predicting the Brazilian stock market using sentiment analysis, technical indicators, and stock prices*. Repositório de Dados de Pesquisa da Unicamp (REDU), 2022. DOI: [10.25824/redu/GFJHFK](https://doi.org/10.25824/redu/GFJHFK).
- CAROSIA, A. E. de O.; JANUÁRIO, B. A.; SILVA, A. E. A. da; COELHO, G. P. Sentiment Analysis Applied to News from the Brazilian Stock Market. *IEEE Latin America Transactions*, 2021.
- SANTOS, L. L.; BIANCHI, R. A. C.; COSTA, A. H. R. FinBERT-PT-BR: Análise de Sentimentos de Textos em Português do Mercado Financeiro. In: *Anais do II Brazilian Workshop on Artificial Intelligence in Finance (BWAIF)*. SBC, 2023. [Artigo](https://sol.sbc.org.br/index.php/bwaif/article/view/24960) · [Modelo](https://huggingface.co/lucas-leme/FinBERT-PT-BR).
- SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: Pretrained BERT Models for Brazilian Portuguese. In: *Brazilian Conference on Intelligent Systems (BRACIS)*, 2020.

**Previsão de séries financeiras**

- MOREIRA, R.; MOREIRA, L. F. R.; SILVA, F. de O. Brazilian Selic Rate Forecasting with Deep Neural Networks. *Computational Economics*, v. 65, p. 1319–1339, 2025. DOI: [10.1007/s10614-024-10597-2](https://doi.org/10.1007/s10614-024-10597-2).
- FAMA, E. F. Efficient Capital Markets: A Review of Theory and Empirical Work. *The Journal of Finance*, v. 25, n. 2, p. 383–417, 1970.
- CONT, R. Empirical properties of asset returns: stylized facts and statistical issues. *Quantitative Finance*, v. 1, n. 2, p. 223–236, 2001.
- LÓPEZ DE PRADO, M. *Advances in Financial Machine Learning*. Wiley, 2018.

**Métodos**

- DEVLIN, J.; CHANG, M.-W.; LEE, K.; TOUTANOVA, K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In: *NAACL-HLT*, 2019.
- ARACI, D. FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. arXiv:1908.10063, 2019.
- VASWANI, A. et al. Attention Is All You Need. In: *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
- HOCHREITER, S.; SCHMIDHUBER, J. Long Short-Term Memory. *Neural Computation*, v. 9, n. 8, p. 1735–1780, 1997.
- SCHUSTER, M.; PALIWAL, K. K. Bidirectional Recurrent Neural Networks. *IEEE Transactions on Signal Processing*, v. 45, n. 11, p. 2673–2681, 1997.
- LOSHCHILOV, I.; HUTTER, F. Decoupled Weight Decay Regularization. In: *ICLR*, 2019.
- WOLPERT, D. H. Stacked Generalization. *Neural Networks*, v. 5, n. 2, p. 241–259, 1992.
- PLATT, J. Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In: *Advances in Large Margin Classifiers*. MIT Press, 1999.

**Ferramentas**

- PASZKE, A. et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In: *NeurIPS*, 2019.
- WOLF, T. et al. Transformers: State-of-the-Art Natural Language Processing. In: *EMNLP: System Demonstrations*, 2020.
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011.
- Bibliotecas: [yfinance](https://github.com/ranaroussi/yfinance), [pandas](https://pandas.pydata.org/), [Streamlit](https://streamlit.io/), [Hugging Face Hub](https://huggingface.co/).

---

## 15. Licenças e uso de dados

| Item | Licença ou condição |
|---|---|
| Base rotulada (`Labeled.zip`) | CC BY-NC 4.0: uso não comercial, com atribuição aos autores |
| FinBERT-PT-BR original | Apache 2.0 |
| FinBERT-PT-BR ajustado neste projeto | Treinado com dados CC BY-NC 4.0, portanto disponibilizado só para uso não comercial |
| Notícias coletadas | Usamos apenas título, data, veículo e link, para pesquisa acadêmica; os direitos pertencem aos veículos |
| Preços | Dados públicos do Yahoo Finance, via `yfinance` |

---

**Autores:** _Otavio Pierin, Lucas Brasil, Gustavo Camargo_ · Sistemas de Informação, Universidade Federal de Viçosa (UFV)