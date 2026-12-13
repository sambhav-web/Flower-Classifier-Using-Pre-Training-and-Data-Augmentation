import streamlit as st
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import resnet

model=load_model('flowers_model.keras')
def label(image):
  img=Image.open(image).resize((224,224))
  img=np.array(img)
  img=resnet.preprocess_input(img)
  img=img.reshape(1,224,224,3)
  pred=model.predict(img)
  pred=np.argmax(pred)
  labels={
      0:'Daisy',
      1:'Dandelion',
      2:'Rose',
      3:'Sunflower',
      4:'Tulip'
  }
  return labels[pred]

st.title("Flower Classifier")
st.info("This model classifies flowers as Daisy,Dandelion,Rose,Sunflower,Tulip")
flower=st.file_uploader("Upload an image of flower:")
if flower:
  st.image(flower)
  st.divider()
  container=st.container(border=True)
  name=label(flower)
  container.subheader(f"This flower belongs to : {name}")