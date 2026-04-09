import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static/uploads")
DATABASE_PATH = os.path.join(BASE_DIR, "data/users.db")

ALLOWED_EXTENSIONS = {"mp4","avi","mov"}

SECRET_KEY = "super_secure_key"

SIMILARITY_THRESHOLD = 0.85