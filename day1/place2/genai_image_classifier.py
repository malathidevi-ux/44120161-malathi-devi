import base64 
import streamlit as st
from groq import Groq
st.title("Random Image Classifier")
key=st.sidebar.text_input("enter your groq key",type="password")
img=st.file_uploader("upload an image",type=["jpg","png"])
if img and key:
    st.image(img,width=200)
    url=f"data:{img.type};base64,{base64.b64encode(img.getvalue()).decode()}"
    r = Groq(api_key=key).chat.completions.create(model="qwen/qwen3.8-27b", messages=[{"role":"user","content":[{"type":"text","text":"What is inside the image? Name it in 3 lines."},{"type":"image_url","image_url":{"url":url}}]}])
    st.success(f"AI says: {r.choices[0].message.content}")
