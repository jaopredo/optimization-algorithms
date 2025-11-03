# Importação de módulos necesserários:

import matplotlib
import numpy as np
import scipy
import seaborn as sns
import matplotlib.pyplot as plt
import numpy.linalg as la
from sklearn.datasets import load_svmlight_file
from sklearn.utils.extmath import safe_sparse_dot

# Lendo os dados do arquivo covtype e guardando na matriz de dados X e vetor de labels y:
data = load_svmlight_file('data/covtype.bz2')
X, y = data[0].toarray(), data[1]
if (np.unique(y) == [1, 2]).all():
    # Devemos garantir que os labels estão em {0, 1}
    y -= 1
    
n, d = X.shape # tamanho da amostra, número de features    


def smoothness(X: np.ndarray) -> float:
    n = X.shape[0]

    maxeigval = max(la.eigvalsh(X.T @ X))/n

    return 1/4 * maxeigval


def sigmoid(z: np.ndarray):
    return 1 / (1 + np.exp(-z))


def f(w: np.ndarray, X: np.ndarray, y: np.ndarray, l2: float) -> float:
    n = X.shape[0]

    z = sigmoid(X @ w)

    return -(y.T @ np.log(z) + (1 - y.T) @ np.log(1 - z))/n + l2 / 2 * la.norm(w, ord=2)**2


def df(w: np.ndarray, X: np.ndarray, y: np.ndarray, l2: float) -> float:
    n = X.shape[0]
    return l2 * w + (X.T @ (sigmoid(X @ w) - y))/n


L0 = smoothness(X)
l2 = L0 / n
L = L0 + l2
w0 = np.zeros(d)        # ponto inicial
it_max = 10000         # número de iterações

#Função de desempenho é a norma de Frobenius:
J = lambda w: la.norm(w)

#Função que retorna gradiente (para X,y,l2) já declarados.
def Df(w):
    return df(w, X, y, l2)


def adam(J, Df, w0, alpha, beta1, beta2, epsilon, numb_iter):
    w = w0.copy()
    d = w.shape[0]
    m = np.zeros(d)
    v = np.zeros(d)
    vhat = np.zeros(d)
    mhat = np.zeros(d)

    grad_norm_hist = []

    for k in range(numb_iter):
        g = Df(w)
        
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2

        mhat = m/(1-beta1**(k+1))
        vhat = v/(1-beta2**(k+1))

        w -= alpha * mhat / (np.sqrt(vhat) + epsilon)

        grad_norm_hist.append(J(g))
    
    return grad_norm_hist, w


from joblib import Parallel, delayed


def test_hyperparameters(alpha, beta1, beta2, epsilon):
    f5 = adam(J, Df, w0, alpha=alpha, beta1=beta1, beta2=beta2, epsilon=epsilon, numb_iter=it_max)
    return f5


parameters = []

n = 10
epsilon = 10**(-8)
alphas = np.random.uniform(10**(-5), 10**(-2), size=n)
betas1 = np.random.uniform(0.8, 0.99, size=n)
betas2 = np.random.uniform(0.99, 0.999, size=n)

for a in alphas:
    for b1 in betas1:
        for b2 in betas2:
            parameters.append((a, b1, b2, epsilon))

results = Parallel(n_jobs=-1)(delayed(test_hyperparameters)(a, b1, b2, epsilon) for a, b1, b2, epsilon in parameters)


with open("adam_results_with_params.txt", "w") as f:
    for (a, b1, b2, eps), res in zip(parameters, results):
        f.write(f"alpha={a}, beta1={b1}, beta2={b2}, epsilon={eps}, grad_norm_hist={res}\n")
