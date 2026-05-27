import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Random Forest Regressor",
    page_icon="🚗",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================

def load_css(file_name):

    with open(file_name) as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# ======================================
# LOAD DATA
# ======================================

df = pd.read_csv(
    "data/car.csv"
)

# ======================================
# HANDLE MISSING VALUES
# ======================================

# Numerical columns
num_cols = df.select_dtypes(
    include=np.number
).columns

df[num_cols] = df[num_cols].fillna(
    df[num_cols].median()
)

# Categorical columns
cat_cols = df.select_dtypes(
    exclude=np.number
).columns

for col in cat_cols:

    df[col] = df[col].fillna(
        df[col].mode()[0]
    )

# ======================================
# FEATURES & TARGET
# ======================================

X = df.drop(
    "Price",
    axis=1
)

y = df["Price"]

# ======================================
# ENCODING
# ======================================

X = pd.get_dummies(
    X,
    drop_first=True
)

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# LOAD SAVED SCALER
# ======================================

scaler = joblib.load(
    "models/scaler.pkl"
)

# ======================================
# SCALE DATA
# ======================================

X_train = scaler.transform(X_train)

X_test = scaler.transform(X_test)

# ======================================
# HEADER
# ======================================

st.markdown("""
<div class="main-header">

<h1>🚗 Random Forest Regressor</h1>

<p>
Car Price Prediction using Machine Learning
</p>

</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("⚙️ Hyperparameters")

n_estimators = st.sidebar.slider(
    "Number of Trees",
    10,
    500,
    100
)

max_depth = st.sidebar.slider(
    "Max Depth",
    1,
    50,
    10
)

min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    2,
    20,
    2
)

min_samples_leaf = st.sidebar.slider(
    "Min Samples Leaf",
    1,
    20,
    1
)

max_features = st.sidebar.selectbox(
    "Max Features",
    [
        "sqrt",
        "log2",
        None
    ]
)

bootstrap = st.sidebar.selectbox(
    "Bootstrap",
    [
        True,
        False
    ]
)

# ======================================
# MODEL
# ======================================

model = RandomForestRegressor(
    n_estimators=n_estimators,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    max_features=max_features,
    bootstrap=bootstrap,
    random_state=42
)

# ======================================
# TRAIN MODEL
# ======================================

model.fit(
    X_train,
    y_train
)

# ======================================
# PREDICTIONS
# ======================================

y_pred = model.predict(X_test)

# ======================================
# METRICS
# ======================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)

# ======================================
# SIDEBAR PREDICTION
# ======================================

st.sidebar.markdown("---")

st.sidebar.title("🚘 Car Price Prediction")

feature_inputs = []

for col in X.columns:

    value = st.sidebar.slider(
        col,
        0.0,
        1.0,
        0.0
    )

    feature_inputs.append(value)

# ======================================
# PREDICT BUTTON
# ======================================

if st.sidebar.button("Predict Price"):

    input_data = np.array([feature_inputs])

    input_scaled = scaler.transform(
        input_data
    )

    prediction = model.predict(
        input_scaled
    )[0]

    st.sidebar.markdown(
        f"""
        <div class="prediction-box">

        Predicted Car Price

        <br><br>

        <h1>💲 {prediction:.2f}</h1>

        </div>
        """,
        unsafe_allow_html=True
    )

# ======================================
# DASHBOARD
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📊 Dataset Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Rows",
    df.shape[0]
)

c2.metric(
    "Columns",
    df.shape[1]
)

c3.metric(
    "Average Price",
    f"{df['Price'].mean():.2f}"
)

c4.metric(
    "R² Score",
    f"{r2:.2f}"
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# DATASET PREVIEW
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📋 Dataset Preview")

st.dataframe(
    df.head(10)
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# NULL VALUES
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("🧹 Missing Values")

st.dataframe(
    df.isnull().sum().reset_index().rename(
        columns={
            "index": "Column",
            0: "Missing Values"
        }
    )
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# STATISTICS
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📈 Statistical Summary")

st.dataframe(
    df.describe()
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# HEATMAP
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("🔥 Correlation Heatmap")

fig, ax = plt.subplots(figsize=(12,8))

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    cmap="YlGn"
)

st.pyplot(fig)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# PRICE DISTRIBUTION
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("🚗 Price Distribution")

fig, ax = plt.subplots(figsize=(8,5))

sns.histplot(
    df["Price"],
    kde=True,
    color="olive"
)

st.pyplot(fig)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# ACTUAL VS PREDICTED
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📈 Actual vs Predicted")

fig, ax = plt.subplots(figsize=(8,5))

ax.scatter(
    y_test,
    y_pred,
    color="darkgreen"
)

ax.set_xlabel("Actual")
ax.set_ylabel("Predicted")

st.pyplot(fig)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ======================================
# EVALUATION METRICS
# ======================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📊 Evaluation Metrics")

m1, m2, m3 = st.columns(3)

m1.metric(
    "MAE",
    f"{mae:.2f}"
)

m2.metric(
    "RMSE",
    f"{rmse:.2f}"
)

m3.metric(
    "R² Score",
    f"{r2:.2f}"
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)