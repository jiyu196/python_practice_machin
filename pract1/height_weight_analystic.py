# 임포트하기
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 함수, 클래스 짜기
def visualize_height_weight(df):
    plt.figure(figsize=(10, 10))
    plt.scatter(df["Weight(Pounds)"], df["Height(Inches)"])
    plt.xlabel("Weight")
    plt.ylabel("Height")
    plt.show()

# 지금 하는게 PCA 기법(주성분 분석)
def eigen_values_vectors(df):
    X = df[["Weight(Pounds)", "Height(Inches)"]].to_numpy()
    # 필드를 없애고 행렬로 만들었음
    # 이제 먼저 공분산 구할거임. (공분산 = covariaunce)
    cov_pivot = np.cov(X.T)

    # 저 공분산을 가지고 아이젠 벨로, 아이젠 백터 구할거임
    # eigen_values, eigenvectors = np.linalg.eig(cov_pivot)
    return np.linalg.eig(cov_pivot)

# 실행.
if __name__ == "__main__":
    filename = "data/SOCR-HeightWeight.csv"
    df = pd.read_csv(filename) # 데이터프레임 불러옴
    # table = df[df["Weight(Pounds)"] >= 150] #dataframe에서 조건걸기
    # print(table)

    lists = [1,2,3,4,5,6,7,8,9,10]
    Tf = 10 in lists
    print(Tf)
    exit()

    visualize_height_weight(df)
    eigen_values, eigenvectors = eigen_values_vectors(df)
    print(eigen_values)
    print(eigenvectors)