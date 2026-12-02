"""使用 seaborn 內建 Titanic 資料集，清理並輸出模型用 CSV。"""

from pathlib import Path

import pandas as pd
import seaborn as sns


def main() -> None:
    # 第一次執行時 seaborn 會下載內建資料集；之後可直接讀取快取。
    data = sns.load_dataset("titanic")

    # 只保留預測時能由使用者提供的欄位與生存標籤，避免資料洩漏。
    columns = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    data = data[columns].copy()

    # 年齡、票價以中位數補值；登船港口以眾數補值。
    data["age"] = data["age"].fillna(data["age"].median())
    data["fare"] = data["fare"].fillna(data["fare"].median())
    data["embarked"] = data["embarked"].fillna(data["embarked"].mode().iloc[0])

    output = Path(__file__).with_name("titanic_clean.csv")
    data.to_csv(output, index=False)
    print(f"已輸出 {len(data)} 筆資料至 {output}")


if __name__ == "__main__":
    main()
