import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model

base = ResNet50(weights="imagenet",include_top=False,pooling="avg")

def extract_resnet_features(frame):

    frame=cv2.resize(frame,(224,224))

    img=np.expand_dims(frame,axis=0)

    img=preprocess_input(img)

    features=base.predict(img)

    return features.flatten()