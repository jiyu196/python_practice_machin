import numpy as np  # 계산할 때 사용
import pandas as pd  # 정제할때 사용
import pickle  # 저장할때 사용

from sklearn.decomposition import TruncatedSVD
from scipy.sparse.linalg import svds
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# # 컬럼 만들기
    # df.columns = ['user_id', 'movie_id', 'rating', 'timestamp']  # 이거 잘 맞춰 써야함.
    # df.drop(columns=['timestamp'], inplace=True) # timestamp는 필요없어서 드랍하는거.
    # # 근데 이대로 실행시키면 또 느리니까 pickle을 실행할거임.
    # df.to_pickle('data/ratings.pkl')  # 'data/ratings.pickle' 이렇게 풀네임 다 써도 되고, 줄여서 써도됨.

# # 피봇테이블 만들기
    # pivot_df = pd.pivot_table(df, index='user_id', columns='movie_id', values='rating', aggfunc='mean')
    # # 피봇 저장하기 (pickle에 넣어놔야 빠르게 들고오니까)
    # pivot_df.to_pickle("data/ratings_pivot.pkl")
    # exit()

if __name__ == "__main__":


    # # df = pd.read_csv('data/ratings.dat', sep='::', engine='python')
    # # print(df)
    #
    # df = pd.read_pickle('data/ratings.pkl')
    # # print(df)
    #
    # # pandas다룰 때 먼저 projection해라(컬럼 읽을 때 [] 이 조건에 집어넣어라), 그리고 fancy Indexing해라
    # # 그리고 iloc, loc 인지
    #
    # # 그래서 먼저 projection할거임
    # users = df["user_id"].value_counts().reset_index().iloc[:200, :] # row를 200을 가져온다 iloc은 0부터 시작해서 200맞음
    # movies = df["movie_id"].value_counts().reset_index().iloc[:, :]
    # # 중복이 일어나서 그룹바이를 함. value_counts는 이 사람이 몇번 시청을 했냐? => 이 사람이 중복이 몇번 됐냐를 나타내는거.
    #
    # # 조건식.
    # data = df[(df['user_id'].isin(users['user_id'])) & (df['rating'] >= 4)] # 4점대 이상인것만 뽑음
    # # print(data)  # 랭킹 찍어보기
    #
    # df.to_pickle("data/ratings_pivot.pkl")
    # # print(df.shape)
    # # exit()
    # # 평균구하기
    # means = df.mean(axis=0) # 밑에 row로 들어가기때문에 0을 줘야함
    # df.fillna(means, inplace=True)
    # df.to_pickle('data/ratings_pivot_means.pkl') # 이제 평균 구했던걸 피클에 넣기.

    X = pd.read_pickle('data/ratings_pivot_means.pkl').values
    # 트랜스포즈 해주기. U, S, VT
    U, S, VT = np.linalg.svd(X, full_matrices=False)

    svd = TruncatedSVD(n_components=2)
    A_reduced = svd.fit_transform(X) # 얘가 차원축소니까 reduce를 사용하는거
    print(A_reduced.shape)

    U, S, VT = svds(X, k=5) # 차원을 5로 만들거임
    D = np.diag(S)

    X_new_ratings = U@D@VT   # 이렇게하면 새로운 피봇팅이 만들어짐. @는 곱임.
    print(X_new_ratings.shape)

    print(D)