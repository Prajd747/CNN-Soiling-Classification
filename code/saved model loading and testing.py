import matplotlib.pyplot as plt
import numpy as np
import PIL
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from keras.layers.core import Dense
from keras.layers.core import Flatten
import warnings
import pathlib
from keras.models import Sequential
from tensorflow.keras.optimizers import Adam
import cv2
from numpy import loadtxt
from tensorflow.keras.models import load_model

from numpy import loadtxt
from tensorflow.keras.models import load_model
 
# load model
model = load_model('resnet_model.h5')
# summarize model.
model.summary()

image=cv2.imread('/home/pccoe/Desktop/anaconda3/Downloads/test3.jpg')
image_resized= cv2.resize(image,(100,100))
image=np.expand_dims(image_resized,axis=0)
pred=model.predict(image)
class_names=['bird_droppings', 'clean', 'dirt', 'dust', 'snow']
output_class=class_names[np.argmax(pred)]

print(pred)
        
print(output_class)