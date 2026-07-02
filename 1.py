"""
=============================================================================
Atividade Prática XI - Tópicos em Computação - UFPI/CSHNB
Comparativo de classificação: Statlog (German Credit Data)

Algoritmos:      Random Forest, KNN, SVM, MLP
Cenários:        (1) PCA com 3 componentes   (2) dados normais (sem PCA)
Validação:       StratifiedKFold k=5, split 80/20 treino/teste
Otimizadores:    Grid Search, Random Search, Bayesiana (skopt), Genética (sklearn-genetic-opt)
Balanceamento:   SMOTE (aplicado só dentro do treino, via imblearn Pipeline,
                 para não vazar informação do teste)

INSTALAÇÃO (rode antes no seu terminal):
    pip install pandas numpy scikit-learn imbalanced-learn scikit-optimize sklearn-genetic-opt

SAÍDA:
    resultados_final.json  -> tudo, aninhado por cenário/algoritmo/otimizador
    resultados_resumo.csv  -> tabela achatada, fácil de jogar numa planilha/LaTeX

DE ONDE VÊM AS MÉTRICAS (import explícito do sklearn.metrics):
    accuracy_score(y_true, y_pred)
        -> proporção de acertos totais (TP+TN)/(TP+TN+FP+FN)
    precision_score(y_true, y_pred, average='macro')
        -> média não ponderada da precisão (TP/(TP+FP)) das duas classes.
           Uso 'macro' (e não 'binary') porque o dataset é desbalanceado
           (700 bons / 300 maus pagadores) e macro trata as duas classes
           com peso igual, evitando que a classe majoritária domine o número.
    recall_score(y_true, y_pred, average='macro')
        -> idem, para recall (TP/(TP+FN)) médio macro.
    f1_score(y_true, y_pred, average='macro')
        -> média harmônica de precisão e recall, macro.
    roc_auc_score(y_true, y_proba[:, 1])
        -> calculada a partir da probabilidade prevista da classe positiva
           (predict_proba), não da classe discreta prevista. Mede a
           capacidade do modelo de ranquear "mau pagador" acima de "bom
           pagador" em qualquer limiar de decisão.
    cohen_kappa_score(y_true, y_pred)
        -> concordância entre predição e rótulo real, descontando o acerto
           esperado por chance. Útil justamente porque o dataset é
           desbalanceado (acurácia sozinha infla o desempenho).

Todas essas funções vêm do módulo sklearn.metrics. As médias e desvios-padrão
de CV vêm do cross_validate(...) do sklearn.model_selection, que roda o
pipeline em cada um dos 5 folds e devolve um vetor de 5 valores por métrica
(usamos .mean() e .std() sobre esse vetor).
=============================================================================
"""

import json
import time
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV, cross_validate
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, cohen_kappa_score, make_scorer
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

try:
    from skopt import BayesSearchCV
    from skopt.space import Real, Integer, Categorical
    HAS_SKOPT = True
except ImportError:
    HAS_SKOPT = False
    print("[AVISO] scikit-optimize não instalado (pip install scikit-optimize). "
          "A otimização Bayesiana será pulada.")

try:
    from sklearn_genetic import GASearchCV
    from sklearn_genetic.space import Continuous, Categorical as GCategorical, Integer as GInteger
    HAS_GA = True
except ImportError:
    HAS_GA = False
    print("[AVISO] sklearn-genetic-opt não instalado (pip install sklearn-genetic-opt). "
          "A otimização Genética será pulada.")

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
N_JOBS = -1

# Reduza esses números se o tempo de execução ficar alto na sua máquina.
RANDOM_ITER = 20     # nº de amostragens no Random Search
BAYES_ITER = 20       # nº de iterações na busca Bayesiana
GA_GENERATIONS = 10   # nº de gerações no Algoritmo Genético
GA_POP_SIZE = 12       # tamanho da população no AG

# =============================================================================
# 1) CARGA DOS DADOS
# =============================================================================

COLUMN_NAMES = [
    "status_conta_corrente", "duracao_meses", "historico_credito", "proposito",
    "valor_credito", "poupanca", "tempo_emprego_atual", "taxa_prestacao",
    "estado_civil_sexo", "outros_devedores", "tempo_residencia_atual",
    "propriedade", "idade", "outros_planos_prestacao", "moradia",
    "num_creditos_existentes", "profissao", "num_dependentes",
    "telefone", "trabalhador_estrangeiro", "classe"
]

NUMERIC_COLS = [
    "duracao_meses", "valor_credito", "taxa_prestacao", "tempo_residencia_atual",
    "idade", "num_creditos_existentes", "num_dependentes"
]
CATEGORICAL_COLS = [c for c in COLUMN_NAMES[:-1] if c not in NUMERIC_COLS]


def carregar_dados():
    """
    Baixa o arquivo original german.data do repositório UCI (Statlog German
    Credit Data). O arquivo não tem cabeçalho e é separado por espaço.
    Classe original: 1 = bom pagador, 2 = mau pagador -> convertido para 0/1
    (1 = mau pagador = classe positiva de interesse).
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
    df = pd.read_csv(url, sep=r"\s+", header=None, names=COLUMN_NAMES)
    df["classe"] = df["classe"].map({1: 0, 2: 1})  # 1 = mau pagador (positivo)
    return df


# =============================================================================
# 2) PRÉ-PROCESSAMENTO
# =============================================================================

def tratar_outliers_iqr(df, colunas, fator=1.5):
    """
    Winsoriza (capa) outliers das colunas numéricas usando a regra do IQR.
    Em vez de remover as linhas (o que perderia dados de um dataset já
    pequeno, 1000 instâncias), os valores extremos são "empurrados" para o
    limite aceitável. Isso atenua o efeito de outliers sem descartar
    informação das demais variáveis daquela instância.
    """
    df = df.copy()
    for col in colunas:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        limite_inf = q1 - fator * iqr
        limite_sup = q3 + fator * iqr
        df[col] = df[col].clip(lower=limite_inf, upper=limite_sup)
    return df


def checar_dados_faltantes(df):
    """
    O dataset original não tem valores nulos, mas este passo é mantido por
    robustez metodológica (exigido no enunciado). Preenche eventuais NaN:
    mediana para numéricas, moda para categóricas.
    """
    faltantes = df.isnull().sum().sum()
    print(f"Valores faltantes encontrados: {faltantes}")
    for col in NUMERIC_COLS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_COLS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


def montar_preprocessador():
    """
    ColumnTransformer: padroniza (z-score) as variáveis numéricas e faz
    one-hot encoding das categóricas. Isso "atenua os efeitos negativos das
    variáveis complexas" (categorias com muitos níveis, escalas diferentes)
    citado no enunciado.
    """
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])


# =============================================================================
# 3) ESPAÇOS DE HIPERPARÂMETROS POR ALGORITMO E POR TIPO DE BUSCA
# =============================================================================

def espacos_hiperparametros(algo):
    """
    Retorna 3 dicionários de espaço de busca para o mesmo algoritmo, em 3
    formatos diferentes exigidos pelas respectivas bibliotecas:
      - grid/random: dict simples (GridSearchCV / RandomizedSearchCV)
      - bayes: skopt.space (Real/Integer/Categorical)
      - genetic: sklearn_genetic.space (Continuous/Integer/Categorical)
    Prefixo "clf__" porque o classificador é a última etapa do Pipeline.
    """
    if algo == "RandomForest":
        grid = {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [None, 5, 10, 20],
            "clf__min_samples_split": [2, 5, 10],
            "clf__max_features": ["sqrt", "log2"],
        }
        bayes = {
            "clf__n_estimators": Integer(50, 400),
            "clf__max_depth": Integer(2, 30),
            "clf__min_samples_split": Integer(2, 10),
            "clf__max_features": Categorical(["sqrt", "log2"]),
        } if HAS_SKOPT else None
        genetic = {
            "clf__n_estimators": GInteger(50, 400),
            "clf__max_depth": GInteger(2, 30),
            "clf__min_samples_split": GInteger(2, 10),
            "clf__max_features": GCategorical(["sqrt", "log2"]),
        } if HAS_GA else None

    elif algo == "KNN":
        grid = {
            "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],
        }
        bayes = {
            "clf__n_neighbors": Integer(3, 25),
            "clf__weights": Categorical(["uniform", "distance"]),
            "clf__p": Integer(1, 2),
        } if HAS_SKOPT else None
        genetic = {
            "clf__n_neighbors": GInteger(3, 25),
            "clf__weights": GCategorical(["uniform", "distance"]),
            "clf__p": GInteger(1, 2),
        } if HAS_GA else None

    elif algo == "SVM":
        grid = {
            "clf__C": [0.1, 1, 10, 100],
            "clf__kernel": ["rbf", "linear"],
            "clf__gamma": ["scale", "auto"],
        }
        bayes = {
            "clf__C": Real(0.01, 200, prior="log-uniform"),
            "clf__kernel": Categorical(["rbf", "linear"]),
            "clf__gamma": Categorical(["scale", "auto"]),
        } if HAS_SKOPT else None
        genetic = {
            "clf__C": Continuous(0.01, 200),
            "clf__kernel": GCategorical(["rbf", "linear"]),
            "clf__gamma": GCategorical(["scale", "auto"]),
        } if HAS_GA else None

    elif algo == "MLP":
        grid = {
            "clf__hidden_layer_sizes": [(50,), (100,), (50, 25)],
            "clf__alpha": [0.0001, 0.001, 0.01],
            "clf__learning_rate_init": [0.001, 0.01],
            "clf__activation": ["relu", "tanh"],
        }
        bayes = {
            "clf__alpha": Real(1e-5, 1e-1, prior="log-uniform"),
            "clf__learning_rate_init": Real(1e-4, 1e-1, prior="log-uniform"),
            "clf__activation": Categorical(["relu", "tanh"]),
        } if HAS_SKOPT else None
        genetic = {
            "clf__alpha": Continuous(1e-5, 1e-1),
            "clf__learning_rate_init": Continuous(1e-4, 1e-1),
            "clf__activation": GCategorical(["relu", "tanh"]),
        } if HAS_GA else None

    else:
        raise ValueError(algo)

    return {"grid": grid, "bayes": bayes, "genetic": genetic}


def instanciar_classificador(algo):
    if algo == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_STATE)
    if algo == "KNN":
        return KNeighborsClassifier()
    if algo == "SVM":
        return SVC(probability=True, random_state=RANDOM_STATE)
    if algo == "MLP":
        return MLPClassifier(max_iter=500, random_state=RANDOM_STATE)
    raise ValueError(algo)


# =============================================================================
# 4) MONTAGEM DO PIPELINE (por cenário)
# =============================================================================

def montar_pipeline(algo, cenario):
    """
    cenario = 'pca'    -> preprocessador -> PCA(3) -> SMOTE -> classificador
    cenario = 'normal' -> preprocessador -> SMOTE -> classificador
    SMOTE entra DEPOIS do PCA/encoding e é recalculado a cada fold do CV
    (garantido pelo imblearn.Pipeline), evitando vazamento de dados de teste
    para o balanceamento.
    """
    passos = [("prep", montar_preprocessador())]
    if cenario == "pca":
        passos.append(("pca", PCA(n_components=3, random_state=RANDOM_STATE)))
    passos.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    passos.append(("clf", instanciar_classificador(algo)))
    return ImbPipeline(steps=passos)


# =============================================================================
# 5) EXECUÇÃO DE UM EXPERIMENTO (cenário x algoritmo x otimizador)
# =============================================================================

SCORING = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score, average="macro", zero_division=0),
    "recall": make_scorer(recall_score, average="macro", zero_division=0),
    "f1": make_scorer(f1_score, average="macro", zero_division=0),
    "roc_auc": "roc_auc",
    "kappa": make_scorer(cohen_kappa_score),
}


def rodar_busca(pipeline, espaco, tipo_otimizador, cv, X_train, y_train):
    """
    Executa o otimizador escolhido. Métrica-alvo da otimização: roc_auc
    (robusta a desbalanceamento, adequada para o problema de crédito).
    Retorna (best_estimator_, best_params_, tempo_gasto).
    """
    t0 = time.time()

    if tipo_otimizador == "grid":
        busca = GridSearchCV(pipeline, espaco, scoring="roc_auc", cv=cv, n_jobs=N_JOBS)
    elif tipo_otimizador == "random":
        busca = RandomizedSearchCV(pipeline, espaco, n_iter=RANDOM_ITER, scoring="roc_auc",
                                    cv=cv, n_jobs=N_JOBS, random_state=RANDOM_STATE)
    elif tipo_otimizador == "bayes":
        if not HAS_SKOPT or espaco is None:
            return None, None, None
        busca = BayesSearchCV(pipeline, espaco, n_iter=BAYES_ITER, scoring="roc_auc",
                               cv=cv, n_jobs=N_JOBS, random_state=RANDOM_STATE)
    elif tipo_otimizador == "genetic":
        if not HAS_GA or espaco is None:
            return None, None, None
        busca = GASearchCV(pipeline, param_grid=espaco, scoring="roc_auc", cv=cv,
                            population_size=GA_POP_SIZE, generations=GA_GENERATIONS,
                            n_jobs=N_JOBS, random_state=RANDOM_STATE, verbose=False)
    else:
        raise ValueError(tipo_otimizador)

    busca.fit(X_train, y_train)
    tempo = time.time() - t0
    return busca.best_estimator_, dict(busca.best_params_), tempo


def avaliar_final(estimator, X_train, y_train, X_test, y_test, cv):
    """
    1) cross_validate no treino com o estimator já otimizado -> média/desvio
       das 6 métricas nos 5 folds (mede estabilidade do modelo).
    2) fit no treino inteiro + predição no teste (holdout 20%) -> desempenho
       final "real" reportado no relatório.
    """
    cv_res = cross_validate(estimator, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=N_JOBS)
    cv_resumo = {
        metrica: {"media": float(np.mean(cv_res[f"test_{metrica}"])),
                  "desvio": float(np.std(cv_res[f"test_{metrica}"]))}
        for metrica in SCORING.keys()
    }

    estimator.fit(X_train, y_train)
    y_pred = estimator.predict(X_test)
    y_proba = estimator.predict_proba(X_test)[:, 1]

    teste_resumo = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "kappa": float(cohen_kappa_score(y_test, y_pred)),
    }
    return cv_resumo, teste_resumo


# =============================================================================
# 6) LOOP PRINCIPAL
# =============================================================================

def main():
    print("Carregando dados...")
    df = carregar_dados()
    df = checar_dados_faltantes(df)
    df = tratar_outliers_iqr(df, NUMERIC_COLS)

    X = df.drop(columns=["classe"])
    y = df["classe"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    algoritmos = ["RandomForest", "KNN", "SVM", "MLP"]
    cenarios = ["pca", "normal"]
    otimizadores = ["grid", "random", "bayes", "genetic"]

    resultados = {}

    for cenario in cenarios:
        resultados[cenario] = {}
        for algo in algoritmos:
            resultados[cenario][algo] = {}
            espacos = espacos_hiperparametros(algo)
            for otim in otimizadores:
                chave_espaco = otim if otim != "random" else "grid"  # random usa o mesmo dict do grid
                espaco = espacos[chave_espaco]
                print(f"\n>>> Cenário={cenario} | Algoritmo={algo} | Otimizador={otim}")

                pipeline = montar_pipeline(algo, cenario)
                best_est, best_params, tempo_busca = rodar_busca(
                    pipeline, espaco, otim, cv, X_train, y_train
                )

                if best_est is None:
                    print("    (pulado: biblioteca não instalada ou espaço indisponível)")
                    resultados[cenario][algo][otim] = None
                    continue

                cv_resumo, teste_resumo = avaliar_final(best_est, X_train, y_train, X_test, y_test, cv)

                resultados[cenario][algo][otim] = {
                    "melhores_parametros": best_params,
                    "tempo_busca_segundos": tempo_busca,
                    "cv_treino": cv_resumo,
                    "teste_final": teste_resumo,
                }
                print(f"    tempo={tempo_busca:.1f}s | "
                      f"AUC teste={teste_resumo['roc_auc']:.4f} | "
                      f"F1 teste={teste_resumo['f1']:.4f}")

    with open("resultados_final.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    linhas = []
    for cenario, algos in resultados.items():
        for algo, otims in algos.items():
            for otim, res in otims.items():
                if res is None:
                    continue
                linha = {
                    "cenario": cenario, "algoritmo": algo, "otimizador": otim,
                    "tempo_busca_s": res["tempo_busca_segundos"],
                    "melhores_parametros": json.dumps(res["melhores_parametros"], ensure_ascii=False),
                }
                for m, v in res["cv_treino"].items():
                    linha[f"cv_{m}_media"] = v["media"]
                    linha[f"cv_{m}_desvio"] = v["desvio"]
                for m, v in res["teste_final"].items():
                    linha[f"teste_{m}"] = v
                linhas.append(linha)

    # utf-8-sig: garante acentuação correta ao abrir o CSV no Excel do Windows
    pd.DataFrame(linhas).to_csv("resultados_resumo.csv", index=False, encoding="utf-8-sig")
    print("\nConcluído! Arquivos gerados: resultados_final.json e resultados_resumo.csv")


if __name__ == "__main__":
    main()