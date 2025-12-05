import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
# 선형분석..?? 뭐랬는데

from sklearn.preprocessing import StandardScaler  # 이게 정규화. 이걸쓰게되면 -1과 1 사이에 가둔다라는


if __name__ == '__main__':
    iris = load_iris()
    X = iris.data  # X 값을 끌어내야함. 행렬.
    y = iris.target # 라벨링을 해주는거.
    # print(X)
    # 정규화 (통계적 거리, 마할리로비스 거리)

    X_normalized = StandardScaler().fit_transform(X) # 정규화하는거.

    # lda 기법
    lda = LDA(n_components=2) # 차원은 2차원으로
    X_lda = lda.fit_transform(X_normalized, y)   # 여기서는 y값을 넣어줘야함.
    # 적용을 시키려면 fit를 사용. 그리고 숫자를 뽑아야하니까 transform


    plt.figure(figsize=(5, 5))  # 사이즈 정해주는거.
    plt.scatter(X_lda[:, 0], X_lda[:, 1], c=y, cmap='viridis', edgecolor='k', s=100)
    # c가 색깔 말하는거임. 지금은 yellow로 나올거
    plt.xlabel("First Linear Discriminant Component")
    plt.ylabel("Second Linear Discriminant Component")
    plt.title("LDA on Iris dataset")
    plt.show()