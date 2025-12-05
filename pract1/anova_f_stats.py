import pandas as pd
import numpy as np
import scipy.stats as stats

critical_value = np.array([
    [0.05, 3.841],
    [0.01, 6.635],
    [0.001, 10.828]
])

critical_df = pd.DataFrame(critical_value,columns=["유의수준", "임계값"])


if __name__ == "__main__":
    df = pd.read_csv("data/amazon_data.csv")
    df = df[["평점", "할인율"]]
    df['할인율'] = df["할인율"].str.replace("%", "", regex=False).astype(float)
    df['평점'] = pd.to_numeric(df['평점'], errors='coerce')
    df['할인율그룹'] = pd.cut(
        df['할인율'],
        bins=[0, 20, 40, 60, 80, 100],
        labels=["0~20", "20~40", "40~60", "60~80", "80~100"],
        include_lowest=True,
    )
    df.dropna(subset=["평점", "할인율그룹"], inplace=True)

    # groups = df.groupby("할인율그룹")
    # for group_name, group_table in groups:
    #     # 그룹바이는 제네릭으로 되어있음.
    #     print(group_name)
    #     print(group_table)
    # # print(groups)
    # exit()

    dsct_groups = [
        group["평점"].values
        for name, group in df.groupby("할인율그룹", observed=False)]
    f_stat, p_val = stats.f_oneway(*dsct_groups)
    # * 붙인 이유는 한번에 끝내려고

    print(critical_df)
    print("-----------------------------")
    print("f-statistic:" , p_val)