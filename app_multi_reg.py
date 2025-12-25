import streamlit as st
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#  page config #
st.set_page_config("Multiple Linear Regression",layout="centered")

# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# Title
st.markdown("""
    <div class="card">
    <h1> Multiple Linear Regression </h1>
    <p> Predict <b>Sales</b> using <b>TV, Radio & Newspaper</b> advertising budgets </p>
    </div>
""", unsafe_allow_html=True)

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("advertising.csv")
    return df
df = load_data()

# Dataset Preview
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

# Prepare Data
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
adj_r2 = (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1)

# Visualization
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Actual vs Predicted Sales")
fig, ax = plt.subplots()
ax.scatter(y_test, y_pred, alpha=0.7)
ax.set_xlabel("Actual Sales")
ax.set_ylabel("Predicted Sales")
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# Performance
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("RMSE", f"{rmse:.2f}")

c3, c4 = st.columns(2)
c3.metric("R2 Score", f"{r2:.3f}")
c4.metric("Adjusted R2 Score", f"{adj_r2:.3f}")

st.markdown('</div>', unsafe_allow_html=True)

# Coefficients
st.markdown(f"""
<div class="card">
<h3> Model Intercept & Co-efficients </h3>
<p>
<b>Intercept :</b> {model.intercept_:.3f}<br>
<b>TV :</b> {model.coef_[0]:.3f}<br>
<b>Radio :</b> {model.coef_[1]:.3f}<br>
<b>Newspaper :</b> {model.coef_[2]:.3f}
</p>
</div>
""", unsafe_allow_html=True)

# Prediction
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict Sales")

tv = st.slider("TV Advertising Budget", float(df.TV.min()), float(df.TV.max()), 150.0)
radio = st.slider("Radio Advertising Budget", float(df.Radio.min()), float(df.Radio.max()), 25.0)
newspaper = st.slider("Newspaper Advertising Budget", float(df.Newspaper.min()), float(df.Newspaper.max()), 20.0)

input_data = scaler.transform([[tv, radio, newspaper]])
sales_pred = model.predict(input_data)[0]

st.markdown(
    f'<div class="prediction-box">Predicted Sales: {sales_pred:.2f}</div>',
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)