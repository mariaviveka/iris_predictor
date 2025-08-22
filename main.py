import streamlit as st
import pandas as pd
from os import path
import pickle #to read pickle file

st.title("Flower species predictor")
petal_length = st.number_input("Please choose a petal length", placeholder = "Please enter a value between 1.0 and 6.9", min_value=1.0, max_value=6.9, value = None)
petal_width = st.number_input("Please choose a petal width", placeholder = "Please enter a value between 0.1 and 2.5", min_value=0.1, max_value=2.5, value = None)
sepal_length = st.number_input("Please choose a sepal length", placeholder = "Please enter a value between 4.3 and 7.9", min_value=4.3, max_value=7.9, value = None)
sepal_width = st.number_input("Please choose a sepal width", placeholder = "Please enter a value between 2.0 and 4.4", min_value=2.0, max_value=4.4, value = None)

#predict thr dataframe for prediction
df_user_input = pd.DataFrame([[sepal_length,sepal_width,petal_length,petal_width]], columns=['sepal_length','sepal_width','petal_length','petal_width'])
st.write(df_user_input)
#using the .pkl file, creating a ml model named 'iris_predictor'
model_path = path.join("Model","iris_classifier.pkl")
with open(model_path, 'rb') as file:
    iris_predictor = pickle.load(file)

dict_species = {0 : 'setosa', 1 : 'versicolor', 2 : 'virginica'}

if st.button("Predict species"):
     if(petal_length == None) or (petal_width == None) or (sepal_length == None) or (sepal_width == None):
         st.write("Please enter a valid value")
     else:
         # prediction can be done here
         predicted_species = iris_predictor.predict(df_user_input)
         st.write("The species is ", dict_species[predicted_species[0]])