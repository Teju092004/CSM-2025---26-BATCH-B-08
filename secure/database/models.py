from database.db import conn

def create_user(username,password):

    cur=conn.cursor()

    cur.execute(
    "INSERT INTO users(username,password) VALUES(?,?)",
    (username,password))

    conn.commit()