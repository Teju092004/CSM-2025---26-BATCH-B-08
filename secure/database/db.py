import sqlite3
from config import DATABASE_PATH

conn=sqlite3.connect(DATABASE_PATH,check_same_thread=False)

cur=conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS users(
id INTEGER PRIMARY KEY AUTOINCREMENT,
username TEXT,
password TEXT
)
""")

conn.commit()