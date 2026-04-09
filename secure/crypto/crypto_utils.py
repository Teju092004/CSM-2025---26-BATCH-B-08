import hashlib

def hash_vector(vec):

    string=str(vec)

    h=hashlib.sha256(string.encode()).hexdigest()

    return h