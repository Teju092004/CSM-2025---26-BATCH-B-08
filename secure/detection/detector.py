from detection.similarity import cosine_similarity

DATABASE=[]

def detect_copy(new_vec):

    best=0

    for v in DATABASE:

        s=cosine_similarity(new_vec,v)

        if s>best:
            best=s

    DATABASE.append(new_vec)

    return best