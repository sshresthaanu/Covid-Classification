import streamlit as st
import pandas as pd
import pickle


st.title("Covid Classification")

dbfile = open('Covid_Classification.pickle', 'rb')
model = pickle.load(dbfile)


Cough_symptoms= st.radio("Cough symptoms =",["True", "False"])
fever = st.radio("Fever = ",["True", "False"])
sore_throat = st.radio("Sore Throat =", ["True", 'False'])
Shortness_of_breath = st.radio("Shortness of breath =", ["True", "False"])
Headache = st.radio("Headache = ", ["True", "False"])
known_contact = st.radio("Known Contact", ["Abroad", "Contact with Confirm", "Other"])
m={"Abroad":0,"Contact with Confirm":1,"Other":2}
kc = m[known_contact]

if st.button("Submit"):
    st.write("The data is submitted.")
    
    df = pd.DataFrame({
    'Cough_symptoms':[Cough_symptoms],
    'Fever':[fever],
    'Sore_Throat':[sore_throat],
    'Shortness_of_breath':[Shortness_of_breath],
    'Headache':[Headache],
    'Known_contact':[kc]
})

result = model.predict(df)
st.write(result)
