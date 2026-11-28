"""
Configuração central do Sismo (Fase 2) e do AlphaPulse (Fase 1). Todos os módulos leem daqui.
"""

CONFIG = {
    # --- Ativo e período ---
    "ticker": "^BVSP",                 # Ibovespa. Ações: "PETR4.SA", "VALE3.SA"...
    "inicio": "2018-01-01",
    "fim": None,                       # None = até hoje

    # --- Armazenamento ---
    "pasta_dados": "dados",
    "banco": "dados/alphapulse.db",    # SQLite: notícias, sentimento e checkpoints

    # --- Regras de tempo (prevenção de vazamento) ---
    "fuso": "America/Sao_Paulo",
    "hora_corte": 17,                  # notícia publicada a partir das 17h conta para o dia seguinte

    # --- Fonte 1: Google News RSS (histórico por janelas de data) ---
    "google_news": {
        "ativo": True,
        "consulta": 'Ibovespa OR "Bolsa brasileira"',
        "passo_dias": 7,               # janela inicial; é dividida se atingir o limite
        "limite": 100,                 # máximo de itens por consulta do Google News
        "pausa": 1.5,                  # segundos entre requisições
    },

    # --- Fonte 2: portais com API pública do WordPress ---
    # Para adicionar outro portal, teste no navegador: <site>/wp-json/wp/v2/posts
    "wordpress": {
        "ativo": True,
        "passo_dias": 31,              # uma janela por mês, paginada de 100 em 100
        "pausa": 0.5,
        "sites": [
            {
                "nome": "Suno Notícias",
                "api": "https://www.suno.com.br/noticias/wp-json/wp/v2/posts",
                "termos": ["Ibovespa", "bolsa brasileira"],
            },
        ],
    },

    # --- Sentimento ---
    "finbert": {
        "modelo": "lucas-leme/FinBERT-PT-BR",   # FinBERT em português (Hugging Face)
        # Depois de rodar finetune_finbert.py, troque pela versão ajustada:
        # "modelo": "modelos_finbert/finbert-pt-br-ft",
        "batch": 32,
        "max_tokens": 128,
        "usar_resumo": False,          # True = título + resumo; False = só o título
    },

    # --- Sismo (Fase 2): previsão de volatilidade por ativo e risco eleitoral ---
    "risco": {
        "inicio": "2009-01-01",        # cobre as eleições gerais de 2010 a 2026
        "pasta": "dados/risco",
        "resultados": "resultados/risco",
        "pesquisas": "dados/pesquisas.csv",
        "banco_politica": "dados/alphapulse_politica.db",
        # Ativos escolhidos para comparar grupos com exposições diferentes ao governo
        "ativos": {
            "^BVSP":    {"nome": "Ibovespa",              "grupo": "Índice"},
            "BRL=X":    {"nome": "Dólar (USD/BRL)",       "grupo": "Câmbio"},
            "PETR4.SA": {"nome": "Petrobras PN",          "grupo": "Estatal federal"},
            "BBAS3.SA": {"nome": "Banco do Brasil ON",    "grupo": "Estatal federal"},
            "CMIG4.SA": {"nome": "Cemig PN",              "grupo": "Estatal estadual"},
            # Eletrobras passou a se chamar Axia Energia em 10/11/2025 (ELET3 -> AXIA3)
            "AXIA3.SA": {"nome": "Axia (ex-Eletrobras) ON", "grupo": "Regulado (privatizada em 2022)"},
            "SBSP3.SA": {"nome": "Sabesp ON",             "grupo": "Regulado (privatizada em 2024)"},
            "ITUB4.SA": {"nome": "Itaú Unibanco PN",      "grupo": "Banco privado"},
            "BBDC4.SA": {"nome": "Bradesco PN",           "grupo": "Banco privado"},
            "VALE3.SA": {"nome": "Vale ON",               "grupo": "Exportadora"},
            "SUZB3.SA": {"nome": "Suzano ON",             "grupo": "Exportadora"},
            "WEGE3.SA": {"nome": "WEG ON",                "grupo": "Industrial privada"},
            "ABEV3.SA": {"nome": "Ambev ON",              "grupo": "Consumo"},
        },
        # Notícias políticas (mesmos coletores do AlphaPulse, banco separado)
        "consulta_politica": '"eleição presidencial" OR "pesquisa eleitoral" OR "pesquisa Datafolha" OR "pesquisa Quaest"',
        "termos_politica": ["eleição presidencial", "pesquisa eleitoral"],
    },
}