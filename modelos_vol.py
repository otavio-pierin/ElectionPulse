"""
Modelos de previsão de volatilidade (regressão do log da variância futura).

Interface comum, que recebe a matriz completa de variáveis F (linhas em ordem temporal)
e índices de linhas, para que o LSTM possa montar janelas com o histórico anterior:
    modelo.fit(F, y, idx_treino, idx_val)
    modelo.predict(F, idx) -> previsão de ln(variância média dos próximos h dias)

Modelos:
  HAR      regressão linear (MQO) do modelo HAR de Corsi (2009): dia, semana, mês
  Linear   regressão linear com regularização (Ridge) sobre todas as variáveis da camada (HAR-X)
  GBM      gradient boosting de árvores (HistGradientBoosting, scikit-learn)
  LSTM     rede recorrente sobre as últimas 22 linhas de variáveis (PyTorch, opcional)

Hiperparâmetros são escolhidos no bloco de validação (final do treino, nunca no teste);
depois o modelo é reajustado com todo o treino (exceto o LSTM, que usa parada antecipada).
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def _mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


class Base:
    nome = "base"

    def __init__(self, seed=42):
        self.seed = seed
        self.s2 = 0.0                     # variância do erro na validação (correção de viés)

    purga = 0                             # definido por main_risco.py (= horizonte h)

    def _sub(self, tr, va):
        """Parte do treino usada para escolher hiperparâmetros, separada da validação pela purga."""
        if len(va) == 0:
            return tr
        return tr[tr < va.min() - self.purga]

    def prever_variancia(self, F, idx):
        """Volta para a escala da variância com a correção de viés do log-normal."""
        return np.exp(self.predict(F, idx) + self.s2 / 2)


class HAR(Base):
    nome = "HAR"

    def fit(self, F, y, tr, va):
        X = np.column_stack([np.ones(len(tr)), F[tr]])
        self.coef, *_ = np.linalg.lstsq(X, y[tr], rcond=None)
        Xv = np.column_stack([np.ones(len(va)), F[va]])
        self.s2 = float(np.var(y[va] - Xv @ self.coef)) if len(va) else 0.0
        return self

    def predict(self, F, idx):
        return np.column_stack([np.ones(len(idx)), F[idx]]) @ self.coef


class Linear(Base):
    nome = "Linear (HAR-X)"
    GRADE = (0.1, 1.0, 10.0, 100.0, 1000.0)

    def fit(self, F, y, tr, va):
        sub = self._sub(tr, va)
        melhor = None
        for alpha in self.GRADE:
            esc = StandardScaler().fit(F[sub])
            m = Ridge(alpha=alpha).fit(esc.transform(F[sub]), y[sub])
            erro = _mse(y[va], m.predict(esc.transform(F[va])))
            if melhor is None or erro < melhor[0]:
                melhor = (erro, alpha)
        self.alpha = melhor[1]
        self.s2 = melhor[0]
        self.esc = StandardScaler().fit(F[tr])
        self.m = Ridge(alpha=self.alpha).fit(self.esc.transform(F[tr]), y[tr])
        return self

    def predict(self, F, idx):
        return self.m.predict(self.esc.transform(F[idx]))


class GBM(Base):
    nome = "GBM"
    GRADE = (150, 400)

    def _novo(self, n):
        return HistGradientBoostingRegressor(max_iter=n, learning_rate=0.03, max_leaf_nodes=15,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             early_stopping=False, random_state=self.seed)

    def fit(self, F, y, tr, va):
        sub = self._sub(tr, va)
        melhor = None
        for n in self.GRADE:
            m = self._novo(n).fit(F[sub], y[sub])
            erro = _mse(y[va], m.predict(F[va]))
            if melhor is None or erro < melhor[0]:
                melhor = (erro, n)
        self.n_iter = melhor[1]
        self.s2 = melhor[0]
        self.m = self._novo(self.n_iter).fit(F[tr], y[tr])
        return self

    def predict(self, F, idx):
        return self.m.predict(F[idx])


class LSTM(Base):
    nome = "LSTM"
    JANELA = 22

    def __init__(self, seed=42, oculto=32, epocas=80, paciencia=10, lr=1e-3):
        super().__init__(seed)
        self.oculto, self.epocas, self.paciencia, self.lr = oculto, epocas, paciencia, lr

    def _janelas(self, Fz, idx):
        J = self.JANELA
        saida = np.zeros((len(idx), J, Fz.shape[1]), dtype="float32")
        for k, t in enumerate(idx):
            ini = max(0, t - J + 1)
            bloco = Fz[ini:t + 1]
            saida[k, J - len(bloco):] = bloco
        return saida

    def fit(self, F, y, tr, va):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        sub = self._sub(tr, va)
        self.esc = StandardScaler().fit(F[sub])
        Fz = np.nan_to_num(self.esc.transform(F)).astype("float32")
        self.y_med, self.y_dp = float(y[sub].mean()), float(y[sub].std() + 1e-9)

        class Rede(nn.Module):
            def __init__(s, f, h):
                super().__init__()
                s.lstm = nn.LSTM(f, h, batch_first=True)
                s.saida = nn.Sequential(nn.Dropout(0.2), nn.Linear(h, 1))

            def forward(s, x):
                _, (hh, _) = s.lstm(x)
                return s.saida(hh[-1]).squeeze(-1)

        self.rede = Rede(F.shape[1], self.oculto)
        otim = torch.optim.Adam(self.rede.parameters(), lr=self.lr, weight_decay=1e-4)
        Xtr = torch.from_numpy(self._janelas(Fz, sub))
        ytr = torch.from_numpy(((y[sub] - self.y_med) / self.y_dp).astype("float32"))
        Xva = torch.from_numpy(self._janelas(Fz, va))
        yva = (y[va] - self.y_med) / self.y_dp
        melhor, estado, sem = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epocas):
            self.rede.train()
            ordem = torch.randperm(len(Xtr), generator=g)
            for i in range(0, len(ordem), 64):
                b = ordem[i:i + 64]
                otim.zero_grad()
                perda = ((self.rede(Xtr[b]) - ytr[b]) ** 2).mean()
                perda.backward()
                nn.utils.clip_grad_norm_(self.rede.parameters(), 1.0)
                otim.step()
            self.rede.eval()
            with torch.no_grad():
                erro = _mse(yva, self.rede(Xva).numpy())
            if erro < melhor - 1e-5:
                melhor, sem = erro, 0
                estado = {k: v.clone() for k, v in self.rede.state_dict().items()}
            else:
                sem += 1
                if sem >= self.paciencia:
                    break
        self.rede.load_state_dict(estado)
        self.rede.eval()
        self._Fz = Fz
        self.s2 = melhor * self.y_dp ** 2
        return self

    def predict(self, F, idx):
        import torch
        Fz = np.nan_to_num(self.esc.transform(F)).astype("float32")
        with torch.no_grad():
            p = self.rede(torch.from_numpy(self._janelas(Fz, idx))).numpy()
        return p * self.y_dp + self.y_med


MODELOS = {"har": HAR, "linear": Linear, "gbm": GBM, "lstm": LSTM}
