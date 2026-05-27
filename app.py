# ==========================================
# HOUSE PRICE PREDICTION APP
# Decision Tree Regression
# ==========================================

import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# ==========================================
# LOAD MODEL
# ==========================================

model = pickle.load(
    open("models/decision_tree_regressor.pkl", "rb")
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    color: white;
    text-align: center;
}

.stButton>button {
    width: 100%;
    background-color: #FF4B4B;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
    border: none;
}

.stButton>button:hover {
    background-color: #ff1e1e;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# TITLE
# ==========================================

st.title("🏠 House Price Prediction")

st.write(
    "Predict house prices using Decision Tree Regression."
)

st.markdown("---")

# ==========================================
# USER INPUTS
# ==========================================

st.subheader("Enter House Details")

area = st.number_input(
    "Area",
    min_value=500,
    max_value=20000,
    value=5000
)

bedrooms = st.slider(
    "Bedrooms",
    1,
    10,
    3
)

bathrooms = st.slider(
    "Bathrooms",
    1,
    10,
    2
)

stories = st.slider(
    "Stories",
    1,
    5,
    2
)

mainroad = st.selectbox(
    "Main Road Access",
    ["yes", "no"]
)

guestroom = st.selectbox(
    "Guest Room",
    ["yes", "no"]
)

basement = st.selectbox(
    "Basement",
    ["yes", "no"]
)

hotwaterheating = st.selectbox(
    "Hot Water Heating",
    ["yes", "no"]
)

airconditioning = st.selectbox(
    "Air Conditioning",
    ["yes", "no"]
)

parking = st.slider(
    "Parking Spaces",
    0,
    5,
    1
)

prefarea = st.selectbox(
    "Preferred Area",
    ["yes", "no"]
)

furnishingstatus = st.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)

# ==========================================
# ENCODING
# ==========================================

yes_no_map = {
    "yes": 1,
    "no": 0
}

furnishing_map = {
    "furnished": 0,
    "semi-furnished": 1,
    "unfurnished": 2
}

# ==========================================
# CREATE INPUT DATAFRAME
# ==========================================

input_data = pd.DataFrame({

    'area': [area],

    'bedrooms': [bedrooms],

    'bathrooms': [bathrooms],

    'stories': [stories],

    'mainroad': [yes_no_map[mainroad]],

    'guestroom': [yes_no_map[guestroom]],

    'basement': [yes_no_map[basement]],

    'hotwaterheating': [yes_no_map[hotwaterheating]],

    'airconditioning': [yes_no_map[airconditioning]],

    'parking': [parking],

    'prefarea': [yes_no_map[prefarea]],

    'furnishingstatus': [furnishing_map[furnishingstatus]]

})

# ==========================================
# PREDICTION
# ==========================================

if st.button("Predict House Price"):

    prediction = model.predict(input_data)

    st.markdown("---")

    st.success(
        f"🏡 Predicted House Price: ₹ {prediction[0]:,.2f}"
    )

    st.balloons()

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

st.markdown("---")

st.subheader("Feature Importance")

feature_names = input_data.columns

importance = model.feature_importances_

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

st.dataframe(importance_df)

# ==========================================
# FEATURE IMPORTANCE CHART
# ==========================================

fig, ax = plt.subplots(figsize=(10,5))

ax.bar(
    importance_df['Feature'],
    importance_df['Importance']
)

plt.xticks(rotation=45)

plt.title("Feature Importance")

st.pyplot(fig)

# ==========================================
# DECISION TREE VISUALIZATION
# ==========================================

st.markdown("---")

st.subheader("Decision Tree Visualization")

fig2, ax2 = plt.subplots(figsize=(20,10))

plot_tree(
    model,
    feature_names=feature_names,
    filled=True
)

st.pyplot(fig2)
