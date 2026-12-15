import streamlit as st
import pandas as pd
import numpy as np
import joblib
st.set_page_config(
    page_title="House Price Prediction",
    layout="wide"
)

st.title("House Price Prediction")
st.write("Predict house prices using Machine Learning.")

model = joblib.load('models/ridge_model.pkl')

df = pd.read_csv(
    'data/house_prices_clean.csv',
    keep_default_na=False,
    na_values=['']
)

X = df.drop(columns=['SalePrice', 'Id'])

X['MSSubClass'] = X['MSSubClass'].astype(str)

st.success("Model loaded successfully!")
defaults = {}

for column in X.columns:
    if pd.api.types.is_numeric_dtype(X[column]):
        defaults[column] = X[column].median()
    else:
        defaults[column] = X[column].mode()[0]

neighborhoods = sorted(X['Neighborhood'].unique())

st.header("Enter House Details")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider(
        "Overall Quality",
        1, 10, 5
    )

    gr_liv_area = st.number_input(
        "Living Area (sq ft)",
        min_value=0,
        max_value=6000,
        value=int(defaults['GrLivArea'])
    )

    garage_cars = st.number_input(
        "Garage Capacity (Cars)",
        min_value=0,
        max_value=4,
        value=int(defaults['GarageCars'])
    )

    garage_area = st.number_input(
        "Garage Area (sq ft)",
        min_value=0,
        max_value=1500,
        value=int(defaults['GarageArea'])
    )

with col2:
    basement_area = st.number_input(
        "Basement Area (sq ft)",
        min_value=0,
        max_value=3000,
        value=int(defaults['TotalBsmtSF'])
    )

    year_built = st.number_input(
        "Year Built",
        min_value=1872,
        max_value=2010,
        value=int(defaults['YearBuilt'])
    )

    full_bath = st.number_input(
        "Full Bathrooms",
        min_value=0,
        max_value=3,
        value=int(defaults['FullBath'])
    )

    neighborhood = st.selectbox(
        "Neighborhood",
        neighborhoods
    )

if st.button("Predict House Price"):

    input_data = defaults.copy()

    input_data['OverallQual'] = overall_qual
    input_data['GrLivArea'] = gr_liv_area
    input_data['GarageCars'] = garage_cars
    input_data['GarageArea'] = garage_area
    input_data['TotalBsmtSF'] = basement_area
    input_data['YearBuilt'] = year_built
    input_data['FullBath'] = full_bath
    input_data['Neighborhood'] = neighborhood

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]

    st.success("Prediction Generated Successfully!")

    st.metric(
        label="Estimated House Price",
        value=f"₹{prediction:,.2f}"
    )

