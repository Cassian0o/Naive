from collections import Counter, defaultdict
import math

# Conjunto de dados de exemplo (problema clássico "PlayGolf")
# Cada item é um dicionário com atributos categóricos e a classe alvo "PlayGolf".
dataset = [
    {"Outlook": "Rainy",    "Temperature": "Hot",  "Humidity": "High",   "Windy": "Weak",   "PlayGolf": "No"},
    {"Outlook": "Rainy",    "Temperature": "Hot",  "Humidity": "High",   "Windy": "Strong", "PlayGolf": "No"},
    {"Outlook": "Overcast", "Temperature": "Hot",  "Humidity": "High",   "Windy": "Weak",   "PlayGolf": "Yes"},
    {"Outlook": "Sunny",    "Temperature": "Mild", "Humidity": "High",   "Windy": "Weak",   "PlayGolf": "Yes"},
    {"Outlook": "Sunny",    "Temperature": "Cool", "Humidity": "Normal", "Windy": "Weak",   "PlayGolf": "Yes"},
    {"Outlook": "Sunny",    "Temperature": "Cool", "Humidity": "Normal", "Windy": "Strong", "PlayGolf": "No"},
    {"Outlook": "Overcast", "Temperature": "Cool", "Humidity": "Normal", "Windy": "Strong", "PlayGolf": "Yes"},
    {"Outlook": "Rainy",    "Temperature": "Mild", "Humidity": "High",   "Windy": "Weak",   "PlayGolf": "No"},
    {"Outlook": "Rainy",    "Temperature": "Cool", "Humidity": "Normal", "Windy": "Weak",   "PlayGolf": "Yes"},
    {"Outlook": "Sunny",    "Temperature": "Mild", "Humidity": "Normal", "Windy": "Weak",   "PlayGolf": "Yes"},
    {"Outlook": "Rainy",    "Temperature": "Mild", "Humidity": "Normal", "Windy": "Strong", "PlayGolf": "Yes"},
    {"Outlook": "Overcast", "Temperature": "Mild", "Humidity": "High",   "Windy": "Strong", "PlayGolf": "Yes"},
    {"Outlook": "Overcast", "Temperature": "Hot",  "Humidity": "Normal", "Windy": "Weak",   "PlayGolf": "Yes"},
    {"Outlook": "Sunny",    "Temperature": "Mild", "Humidity": "High",   "Windy": "Strong", "PlayGolf": "No"},
]

# Lista de atributos e nome do alvo
features = ["Outlook", "Temperature", "Humidity", "Windy"]
target = "PlayGolf"


# ------------------ Treinamento ------------------ #

def treinar_naive_bayes(data, features, target, alpha=1.0):
    """
    Treina um Naive Bayes categórico com suavização de Laplace.
    Retorna um dicionário com:
      - priors: P(classe)
      - cond_probs: P(atributo=valor | classe)
      - feat_values: valores observados por atributo
      - label_counts: contagem de cada classe
      - alpha: parâmetro de Laplace
    Passos:
      1. Conta ocorrências das classes.
      2. Conta ocorrências de cada valor de atributo por classe.
      3. Calcula probabilidades condicionais com Laplace (evita zeros).
    """
    n = len(data)
    label_counts = Counter()  # contagem de cada rótulo (Yes/No)
    # feat_val_counts[y][f] é um Counter de valores do atributo f para a classe y
    feat_val_counts = defaultdict(lambda: {f: Counter() for f in features})
    # conjunto de valores possíveis por atributo (usado para Laplace)
    feat_values = {f: set() for f in features}

    for row in data:
        y = row[target]
        label_counts[y] += 1
        for f in features:
            v = row[f]
            feat_values[f].add(v)
            feat_val_counts[y][f][v] += 1

    # Probabilidade a priori P(classe) = contagem_classe / n
    priors = {y: count / n for y, count in label_counts.items()}

    # Probabilidades condicionais P(Atributo = valor | Classe) com Laplace smoothing
    cond_probs = {y: {f: {} for f in features} for y in label_counts}
    for y in label_counts:
        for f in features:
            k = len(feat_values[f])               # número de valores distintos do atributo f
            denom = label_counts[y] + alpha * k  # denominador com Laplace
            for v in feat_values[f]:
                num = feat_val_counts[y][f][v] + alpha  # numerador com Laplace
                cond_probs[y][f][v] = num / denom

    modelo = {
        "priors": priors,
        "cond_probs": cond_probs,
        "feat_values": feat_values,
        "label_counts": label_counts,
        "features": features,
        "target": target,
        "alpha": alpha,
    }
    return modelo


def prever_proba(modelo, x):
    """
    Dado um modelo treinado e uma instância x (dicionário de atributos),
    calcula P(classe | x) para cada classe usando a regra de Bayes.
    Implementação usa log-probabilidades para estabilidade numérica:
      log P(classe) + sum(log P(attrib=valor | classe))
    Em seguida aplica softmax (normalização exponenciando).
    """
    priors = modelo["priors"]
    cond_probs = modelo["cond_probs"]
    feat_values = modelo["feat_values"]
    label_counts = modelo["label_counts"]
    alpha = modelo["alpha"]
    features = modelo["features"]

    log_scores = {}

    # Para cada classe, soma log(prior) + logs das probabilidades condicionais
    for y in priors:
        log_p = math.log(priors[y])  # log P(classe)
        for f in features:
            v = x[f]
            # Se o valor v nunca apareceu em treino para essa classe,
            # calcula prob com Laplace manualmente para evitar KeyError.
            if v in cond_probs[y][f]:
                p = cond_probs[y][f][v]
            else:
                # k = número de valores possíveis do atributo (observados no treino)
                k = len(feat_values[f])
                # probabilidade de Laplace para um valor novo
                p = alpha / (label_counts[y] + alpha * k)
            log_p += math.log(p)
        log_scores[y] = log_p

    # Softmax numérico: subtrai max antes de exp para estabilidade
    max_log = max(log_scores.values())
    exp_scores = {y: math.exp(lp - max_log) for y, lp in log_scores.items()}
    soma = sum(exp_scores.values())
    probs = {y: s / soma for y, s in exp_scores.items()}
    return probs


# ------------------ Uso / teste ------------------ #
if __name__ == "__main__":
    # Treina o modelo com Laplace alpha=1 (suavização padrão)
    modelo = treinar_naive_bayes(dataset, features, target, alpha=1.0)

    # Exemplo de instância a classificar
    exemplo = {
        "Outlook": "Sunny",      # possiveis valores: Sunny/Overcast/Rainy
        "Temperature": "Cool",   # Hot/Mild/Cool
        "Humidity": "High",      # High/Normal
        "Windy": "Strong"        # Weak/Strong
    }

    # Calcula probabilidades P(Yes|x) e P(No|x)
    probs = prever_proba(modelo, exemplo)

    print("Condições:", exemplo)
    print(f"P(jogar golfe = SIM) = {probs['Yes']:.4f}")
    print(f"P(jogar golfe = NÃO) = {probs['No']:.4f}")

    # Decide pela classe de maior probabilidade
    if probs["Yes"] > probs["No"]:
        print("Decisão: JOGAR GOLFE")
    else:
        print("Decisão: NÃO JOGAR GOLFE")
