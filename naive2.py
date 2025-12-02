import numpy as np
from sklearn.datasets import load_diabetes  # apenas para obter o dataset
import math

# --------------------------------------------------------
# 1) Carregar o dataset
# --------------------------------------------------------
# Carrega o dataset diabetes do scikit-learn; X são as features e y_cont é o alvo contínuo
diabetes = load_diabetes()
X = diabetes.data           # features (contínuas)
y_cont = diabetes.target    # target contínuo (progressão da doença)

# --------------------------------------------------------
# 2) Transformar o problema em classificação binária
#    1 -> acima da média
#    0 -> abaixo ou igual à média
# --------------------------------------------------------
# Converte o problema de regressão em classificação binária usando a média do target
media_target = y_cont.mean()
y = (y_cont > media_target).astype(int)

print(f"Média do target: {media_target:.3f}")

# --------------------------------------------------------
# 3) Separar treino e teste (80% / 20%)
# --------------------------------------------------------
# Embaralha índices e divide em 80% treino / 20% teste, garantindo reprodutibilidade
np.random.seed(42)  # para reprodutibilidade

n_amostras = X.shape[0]
indices = np.random.permutation(n_amostras)

tamanho_treino = int(0.8 * n_amostras)
idx_treino = indices[:tamanho_treino]
idx_teste  = indices[tamanho_treino:]

X_treino, X_teste = X[idx_treino], X[idx_teste]
y_treino, y_teste = y[idx_treino], y[idx_teste]

print(f"Amostras treino: {X_treino.shape[0]}")
print(f"Amostras teste : {X_teste.shape[0]}")

# --------------------------------------------------------
# 4) Implementar Naive Bayes Gaussiano "na mão"
# --------------------------------------------------------
# Classe que implementa Gaussian Naive Bayes sem usar sklearn.
# - Estima média, variância (por atributo e por classe) e prior de cada classe.
# - Assume independência condicional entre atributos (Naive Bayes).
# - Trabalha com log-probabilidades para estabilidade numérica.
class GaussianNaiveBayes:
    def __init__(self):
        # atributos que serão preenchidos em fit()
        self.classes_ = None   # rótulos únicos das classes
        self.means_ = None     # médias por classe e por feature
        self.vars_ = None      # variâncias por classe e por feature
        self.priors_ = None    # probabilidades a priori das classes

    def fit(self, X, y, epsilon=1e-9):
        """
        Treina o modelo estimando média, variância e prior de cada classe.
        X: matriz (n_amostras, n_atributos)
        y: vetor de rótulos (0 ou 1)
        epsilon: pequeno valor adicionado à variância para evitar divisão por zero
        """
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        # inicializa arrays para médias, variâncias e priors
        self.means_ = np.zeros((n_classes, n_features))
        self.vars_  = np.zeros((n_classes, n_features))
        self.priors_ = np.zeros(n_classes)

        # para cada classe, calcula média, variância e prior
        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.means_[idx, :] = X_c.mean(axis=0)
            self.vars_[idx, :]  = X_c.var(axis=0) + epsilon  # evita var=0
            self.priors_[idx]   = X_c.shape[0] / X.shape[0]

    def _log_gaussian_prob(self, class_idx, x):
        """
        Calcula o log da probabilidade (densidade) Gaussiana de uma amostra x
        dado que ela pertence à classe class_idx.
        Usa a soma dos logs das densidades univariadas (assumindo independência).
        """
        mean = self.means_[class_idx]
        var  = self.vars_[class_idx]

        # termo da normalização e termo exponencial (ambos em log)
        log_prob = -0.5 * np.sum(np.log(2.0 * math.pi * var))
        log_prob -= 0.5 * np.sum(((x - mean) ** 2) / var)
        return log_prob

    def predict_proba(self, X):
        """
        Para cada amostra em X, calcula as probabilidades a posteriori P(classe | x).
        Faz soma de log(prior) + log(likelihood) e transforma para probabilidades
        com softmax numérico estável (subtrai max antes da exponenciação).
        Retorna array (n_amostras, n_classes) com as probabilidades.
        """
        proba = []
        for x in X:
            log_posteriors = []
            for idx, c in enumerate(self.classes_):
                log_prior = math.log(self.priors_[idx])
                log_likelihood = self._log_gaussian_prob(idx, x)
                log_posteriors.append(log_prior + log_likelihood)
            # normaliza log-probs -> probs (estabilidade numérica)
            max_log = max(log_posteriors)
            exp_vals = np.exp(np.array(log_posteriors) - max_log)
            probs = exp_vals / exp_vals.sum()
            proba.append(probs)
        return np.array(proba)

    def predict(self, X):
        """
        Retorna a classe com maior probabilidade a posteriori para cada amostra.
        """
        proba = self.predict_proba(X)
        class_indices = np.argmax(proba, axis=1)
        return self.classes_[class_indices]


# --------------------------------------------------------
# 5) Treinar e avaliar o modelo
# --------------------------------------------------------
# Cria o modelo, treina com os dados de treino e avalia no conjunto de teste.
modelo = GaussianNaiveBayes()
modelo.fit(X_treino, y_treino)

# Previsões no conjunto de teste
y_pred = modelo.predict(X_teste)

# Acurácia (fração de previsões corretas)
accuracy = (y_pred == y_teste).mean()

# Matriz de confusão (contagem de TN, FP, FN, TP)
TN = np.sum((y_teste == 0) & (y_pred == 0))
FP = np.sum((y_teste == 0) & (y_pred == 1))
FN = np.sum((y_teste == 1) & (y_pred == 0))
TP = np.sum((y_teste == 1) & (y_pred == 1))

conf_matrix = np.array([[TN, FP],
                        [FN, TP]])

print("\nResultados no conjunto de teste:")
print(f"Acurácia: {accuracy:.4f}")
print("Matriz de confusão (linhas = classe real, colunas = classe prevista):")
print(conf_matrix)
