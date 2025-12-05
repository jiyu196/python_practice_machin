import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler  # 이게 정규화. 이걸쓰게되면 -1과 1 사이에 가둔다라는


if __name__ == '__main__':
    iris = load_iris()
    X = iris.data  # X 값을 끌어내야함. 행렬.
    y = iris.target # 라벨링을 해주는거.
    # print(X)
    # 정규화 (통계적 거리, 마할리로비스 거리)

    X_normalized = StandardScaler().fit_transform(X) # 정규화하는거.
    # print(X_normalized)

    # pca 기법
    pca = PCA(n_components=2) # 차원은 2차원으로
    X_pca = pca.fit_transform(X_normalized)  # 적용을 시키려면 fit를 사용. 그리고 숫자를 뽑아야하니까 transform

    # print(X_pca)

    plt.figure(figsize=(5, 5))  # 사이즈 정해주는거.
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', edgecolor='k', s=100)
    # c가 색깔 말하는거임. 지금은 yellow로 나올거
    plt.xlabel("First Principal Component")
    plt.ylabel("Second Principal Component")
    plt.title("Pca Component Analysis")
    plt.show()