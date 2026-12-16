import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Risk Scoring", page_icon="🏦")

@st.cache_resource
def load_model():
    return joblib.load("meilleur_modele.joblib")

model = load_model()

st.title("Credit risk scoring")
st.caption("Academic project: SVM trained on the German Credit dataset (1,000 customers). "
           "Not a real credit decision tool.")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 19, 75, 35)
    sex = st.selectbox("Sex", ["male", "female"])
    job = st.selectbox("Job (skill level 0 to 3)", [0, 1, 2, 3], index=2)
    housing = st.selectbox("Housing", ["own", "rent", "free"])
    purpose = st.selectbox("Purpose", ["car", "radio/TV", "furniture/equipment", "business",
                                       "education", "repairs", "domestic appliances", "vacation/others"])
with col2:
    saving = st.selectbox("Saving accounts", ["no_account", "little", "moderate", "quite rich", "rich"])
    checking = st.selectbox("Checking account", ["no_account", "little", "moderate", "rich"])
    amount = st.number_input("Credit amount (DM)", 250, 20000, 2000, step=50)
    duration = st.number_input("Duration (months)", 4, 72, 18)

if st.button("Predict"):
    client = pd.DataFrame([{
        "Age": age, "Sex": sex, "Job": str(job), "Housing": housing,
        "Saving accounts": saving, "Checking account": checking,
        "Credit amount": amount, "Duration": duration, "Purpose": purpose,
        "credit_per_month": amount / duration,   # created outside the pipeline in the notebook
    }])
    proba = model.predict_proba(client)[0, 1]
    refuse = model.predict(client)[0] == 1       # same rule as the evaluated model
    st.metric("Probability of being a bad borrower", f"{proba:.1%}")
    if refuse:
        st.error("Decision: REFUSE")
    else:
        st.success("Decision: ACCEPT")