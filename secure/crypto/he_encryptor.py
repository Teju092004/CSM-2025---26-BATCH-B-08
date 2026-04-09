import numpy as np

def encrypt_vector(vec):

    noise=np.random.normal(0,1e-5,len(vec))

    enc=vec+noise

    return enc