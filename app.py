import streamlit as st
import pandas as pd
import joblib

model=joblib.load("Inx_new.pkl")
scaler=joblib.load("scaler.pkl")

features=["ExperienceYearsInCurrentRole","EmpHourlyRate","EmpLastSalaryHikePercent","Age","DistanceFromHome"]
st.title=("Inc New hire performance predictor")
st.write("Enter details of employee to predict their performance")

#Input fields

Experience_years_in_role =st.number_input("ExperienceYearsInCurrentRole",min_value=0,max_value=40,value=1)
hourly_rate=st.number_input("EmpHourlyRate",min_value=0,max_value=200,value=50)
salary_hike_percent=st.number_input("EmpLastSalaryHikePercent",min_value=0,max_value=100,value=10)
Age=st.number_input("Age",min_value=18,max_value=65,value=25)
Distance_from_home=st.number_input("DistanceFromHome",min_value=0,max_value=100,value=10)

input_data=pd.DataFrame([[Experience_years_in_role,hourly_rate,salary_hike_percent,Age,Distance_from_home]],columns=features)

#feature scaling

scaled_data=scaler.transform(input_data)

#prediction
if st.button("Predict Performance"):
    prediction=model.predict(scaled_data)
    performance_mapping={2:"Good",3:"Excellent",4:"Outstanding"}
    performance=performance_mapping.get(prediction[0],"Average")
    st.write(f"The predicted performance of the new hire is: {performance}")