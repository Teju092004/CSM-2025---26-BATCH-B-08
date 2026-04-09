import numpy as np

def cosine_similarity(a,b):

    a=np.array(a)
    b=np.array(b)

    sim=np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))

    return sim