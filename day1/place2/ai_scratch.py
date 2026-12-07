import streamlit as st              #GUI
from sklearn.datasets import load_digits    #datsa
from sklearn.neural_network import MLPClassifier #classify the input

st.title("Handwritten Digital Recoginition detector")
X,y=load_digits(return_X_y=True)    #load the data
model=MLPClassifier(max_iter=1000)#create the model
model.fit(X[:1500],y[:1500])   #train model
st.metric("Accuracy",f"(model.score(X[1500:],y[1500:])*100:.of)%")   #test model
i=st.slider("select a digit to test",1500,1796)   #select digit
st.image(X[i].reshape(8,8)/16,width=200)  #show digit
st.success(f"Ai says:{model.predict(X[i].reshape(1,-1)) [0]}| Actual: {y[i]}")