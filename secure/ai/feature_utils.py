import numpy as np
from ai.cnn_extractor import extract_cnn_features

def build_feature_vector(frames):

    feats=[]

    for f in frames:

        vec=extract_cnn_features(f)

        feats.append(vec)

    feats=np.array(feats)

    vec=np.mean(feats,axis=0)

    return vec