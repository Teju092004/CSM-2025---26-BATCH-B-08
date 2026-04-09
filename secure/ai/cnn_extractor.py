import cv2
import numpy as np

def extract_cnn_features(frame):

    frame = cv2.resize(frame,(128,128))

    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    hist = cv2.calcHist([gray],[0],None,[128],[0,256])

    hist = hist.flatten()

    hist = hist/(np.sum(hist)+1e-6)

    return hist