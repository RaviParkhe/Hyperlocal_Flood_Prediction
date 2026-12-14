import os, json, pickle
import pandas as pd
import streamlit as st
from config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, RISK_TAGS
st.set_page_config(page_title="Hyperlocal Flood Risk",page_icon="🌧️",layout="wide")
st.title("🌧️ Hyperlocal Flood Risk Prediction")
st.caption("Multi-label flood-risk screening using Logistic Regression, KNN, or Decision Tree.")
model_path="models/best_model.pkl"
if not os.path.exists(model_path):
    st.warning("No trained model found. Add the project CSV to data/raw and run: python -m src.train")
    st.stop()
with open(model_path,"rb") as f: model=pickle.load(f)
with open("models/metadata.json") as f: meta=json.load(f)
st.info(f"Selected model: {meta['best_model']}. This is a data-driven screening aid, not an official warning system.")
with st.form("prediction"):
    st.subheader("Location and environmental inputs")
    c1,c2=st.columns(2); values={}
    numeric_defaults={"latitude":18.5204,"longitude":73.8567,"elevation_m":560.0,"drainage_density_km_per_km2":1.0,"storm_drain_proximity_m":100.0,"historical_rainfall_intensity_mm_hr":50.0,"return_period_years":10.0}
    categorical_options={"city_name":["Pune","Mumbai","Other"],"admin_ward":["Unknown","Ward 1","Ward 2"],"catchment_id":["Unknown","Catchment 1"],"dem_source":["Unknown","DEM"],"land_use":["Residential","Commercial","Industrial","Green space","Unknown"],"soil_group":["Unknown","A","B","C","D"],"storm_drain_type":["Unknown","Open","Closed","Mixed"],"rainfall_source":["Unknown","Weather station","Satellite"]}
    for i,col in enumerate(NUMERIC_FEATURES):
        with (c1 if i%2==0 else c2): values[col]=st.number_input(col.replace("_"," ").title(),value=float(numeric_defaults[col]))
    st.subheader("Categorical inputs")
    a,b=st.columns(2)
    for i,col in enumerate(CATEGORICAL_FEATURES):
        with (a if i%2==0 else b): values[col]=st.selectbox(col.replace("_"," ").title(),categorical_options[col])
    submitted=st.form_submit_button("Predict flood-risk indicators",type="primary")
if submitted:
    X=pd.DataFrame([values])[NUMERIC_FEATURES+CATEGORICAL_FEATURES]
    pred=model.predict(X)[0]
    st.subheader("Predicted risk indicators")
    cols=st.columns(len(RISK_TAGS))
    for col,tag,val in zip(cols,RISK_TAGS,pred):
        col.metric(tag.replace("_"," ").title(),"Flagged" if int(val)==1 else "Not flagged")
    st.write("**Interpretation:** Each indicator is predicted independently as present (1) or absent (0). These outputs are not a calibrated probability or a single overall flood-risk score.")
    if "latitude" in values and "longitude" in values:
        st.map(pd.DataFrame({"lat":[values["latitude"]],"lon":[values["longitude"]]}))
