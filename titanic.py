"""以隨機森林預測 Titanic 乘客生存機率的 Streamlit 網頁。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(__file__).with_name("titanic_clean.csv")
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]


@st.cache_resource
def train_model() -> Pipeline:
    """讀取清理後的 CSV，建立並訓練隨機森林分類器。"""
    data = pd.read_csv(DATA_PATH)
    transformer = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocess", transformer),
            ("classifier", RandomForestClassifier(
                n_estimators=300, random_state=42, class_weight="balanced"
            )),
        ]
    )
    model.fit(data[FEATURES], data["survived"])
    return model


st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
st.title("🚢 Titanic 乘客生存預測")
st.write("請輸入乘客資料，模型會根據 seaborn Titanic 資料集訓練的隨機森林提供預測。")

if not DATA_PATH.exists():
    st.error("找不到 titanic_clean.csv。請先執行 `python prepare_data.py` 產生資料檔。")
    st.stop()

with st.form("passenger_form"):
    st.subheader("乘客資料")
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("艙等", [1, 2, 3], format_func=lambda x: f"{x} 等艙")
        sex = st.selectbox("性別", ["female", "male"], format_func=lambda x: "女性" if x == "female" else "男性")
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
    with right:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked = st.selectbox(
            "登船港口", ["S", "C", "Q"],
            format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x],
        )
    submitted = st.form_submit_button("預測生存機率", type="primary")

if submitted:
    model = train_model()
    passenger = pd.DataFrame([{
        "pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
        "parch": parch, "fare": fare, "embarked": embarked,
    }], columns=FEATURES)
    survival_probability = model.predict_proba(passenger)[0][1]
    if survival_probability >= 0.5:
        st.success(f"模型預測：較可能生存（機率 {survival_probability:.1%}）")
    else:
        st.warning(f"模型預測：較可能未生存（生存機率 {survival_probability:.1%}）")
    st.caption("這是依歷史資料建立的教學示範模型，預測不代表個人實際結果。")
