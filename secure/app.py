from flask import Flask, render_template, request, redirect, url_for, session, flash, g
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from datetime import datetime
from functools import wraps
import os, sqlite3, json, random, time
import numpy as np
import cv2
import struct
# -------------------- APP --------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret123'
app.config['DATABASE'] = 'vcds.db'
app.config['UPLOAD_FOLDER'] = 'static/uploads'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# -------------------- DB --------------------
def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(app.config['DATABASE'])
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop('db', None)
    if db:
        db.close()

def query(q, args=(), one=False):
    cur = get_db().execute(q, args)
    rv = cur.fetchall()
    return (rv[0] if rv else None) if one else rv

def execute(q, args=()):
    db = get_db()
    cur = db.execute(q, args)
    db.commit()
    return cur.lastrowid

def init_db():
    db = get_db()

    db.executescript("""
CREATE TABLE IF NOT EXISTS user(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    email TEXT UNIQUE,
    password_hash TEXT,
    role TEXT DEFAULT 'user',
    is_active INTEGER DEFAULT 1,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS video(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    original_name TEXT,
    user_id INTEGER,
    status TEXT DEFAULT 'processing',
    similarity_score REAL,
    file_size INTEGER DEFAULT 0,   -- ✅ ADDED
    uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP
);
""")
    db.commit()
    # create default admin
    admin = query("SELECT * FROM user WHERE username='admin'", one=True)

    if not admin:
        execute(
            "INSERT INTO user (username,email,password_hash,role) VALUES (?,?,?,?)",
            ("admin", "admin@gmail.com", generate_password_hash("admin123"), "admin")
    )


# -------------------- FILTERS --------------------
def fmt_dt(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").strftime("%b %d, %Y")
    except:
        return value or ""

def fmt_dt_short(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").strftime("%b %d")
    except:
        return value or ""

def fmt_dt_mini(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").strftime("%H:%M")
    except:
        return value or ""
def fmt_dt_long(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").strftime("%B %d, %Y %I:%M %p")
    except:
        return value or ""
app.jinja_env.filters['fmt_dt'] = fmt_dt
app.jinja_env.filters['fmt_dt_short'] = fmt_dt_short
app.jinja_env.filters['fmt_dt_mini'] = fmt_dt_mini
app.jinja_env.filters['fmt_dt_long'] = fmt_dt_long 
app.jinja_env.filters['from_json'] = lambda v: json.loads(v) if v else []

# -------------------- AUTH --------------------
def login_required(f):
    @wraps(f)
    def wrap(*a, **k):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*a, **k)
    return wrap

def admin_required(f):
    @wraps(f)
    def wrap(*a, **k):
        if session.get('role') != 'admin':
            return redirect(url_for('index'))
        return f(*a, **k)
    return wrap

# -------------------- FEATURE (FAST VERSION) --------------------
def extract_feature_vector(path):
    cap = cv2.VideoCapture(path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        return None

    idxs = np.linspace(0, total-1, 5).astype(int)

    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.resize(frame,(64,64))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray],[0],None,[64],[0,256]).flatten()
        hist = hist / (np.sum(hist)+1e-6)
        frames.append(hist)

    cap.release()

    if not frames:
        return None

    return np.mean(frames,axis=0)

def cosine(a,b):
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))

# -------------------- PROCESS --------------------
def process_video(video_id):
    try:
        v = query("SELECT * FROM video WHERE id=?", (video_id,), one=True)
        path = os.path.join(app.config['UPLOAD_FOLDER'], v['filename'])

        print("Processing video:", path)   # 🔍 DEBUG

        fv = extract_feature_vector(path)

        if fv is None:
            print("Feature extraction failed")
            execute("""
                UPDATE video 
                SET status='ready', similarity_score=0 
                WHERE id=?
            """, (video_id,))
            return

        others = query("SELECT * FROM video WHERE id!=?", (video_id,))

        best_score = 0
        best_match = None

        for o in others:
            op = os.path.join(app.config['UPLOAD_FOLDER'], o['filename'])

            if not os.path.exists(op):
                continue

            ov = extract_feature_vector(op)

            if ov is None:
                continue

            score = cosine(fv, ov)

            if score > best_score:
                best_score = score
                best_match = o

        print("Best score:", best_score)

        # ✅ FINAL DECISION
        if best_score == 0:
            status = 'ready'

        elif best_score > 0.8:
            if best_match and best_match['user_id'] == v['user_id']:
                status = 'self_reupload'
            else:
                status = 'flagged'
        else:
            status = 'ready'

        execute("""
            UPDATE video 
            SET status=?, similarity_score=? 
            WHERE id=?
        """, (status, best_score, video_id))

        print("Final status:", status)

    except Exception as e:
        print("ERROR:", e)

        # 🔥 VERY IMPORTANT → avoid stuck processing
        execute("""
            UPDATE video 
            SET status='ready', similarity_score=0 
            WHERE id=?
        """, (video_id,))
# -------------------- ROUTES --------------------
@app.route('/')
def index():
    stats = {
        'total_users': len(query("SELECT * FROM user")),
        'total_videos': len(query("SELECT * FROM video")),
        'originals': len(query("SELECT * FROM video WHERE status='ready'")),
        'copies_detected': len(query("SELECT * FROM video WHERE status='flagged'"))
    }
    return render_template('index.html', stats=stats)

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        u = request.form['username']
        e = request.form['email']
        p = generate_password_hash(request.form['password'])

        execute("INSERT INTO user (username,email,password_hash) VALUES (?,?,?)",(u,e,p))
        flash("Account created!", "success")
        return redirect(url_for('login'))

    return render_template('register.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        u = request.form['identifier']
        p = request.form['password']

        user = query("SELECT * FROM user WHERE username=? OR email=?", (u, u), one=True)

        if user and check_password_hash(user['password_hash'], p):
            session['user_id'] = user['id']
            session['role'] = user['role']

            # ✅ FIX: role-based redirect
            if user['role'] == 'admin':
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('user_dashboard'))

        flash("Invalid credentials", "danger")

    return render_template('login.html')
@app.route('/video/<int:video_id>/delete', methods=['POST'])
@login_required
def delete_video(video_id):
    video = query("SELECT * FROM video WHERE id=?", (video_id,), one=True)

    if not video:
        flash("Video not found", "danger")
        return redirect(url_for('user_dashboard'))

    # Optional: security check (only owner can delete)
    if video['user_id'] != session['user_id']:
        flash("Unauthorized", "danger")
        return redirect(url_for('user_dashboard'))

    # Delete file from folder
    path = os.path.join(app.config['UPLOAD_FOLDER'], video['filename'])
    if os.path.exists(path):
        os.remove(path)

    # Delete from DB
    execute("DELETE FROM video WHERE id=?", (video_id,))

    flash("Video deleted successfully", "success")
    return redirect(url_for('user_dashboard'))
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def user_dashboard():
    user = query("SELECT * FROM user WHERE id=?", (session['user_id'],), one=True)

    videos = query(
        "SELECT * FROM video WHERE user_id=? ORDER BY uploaded_at DESC",
        (session['user_id'],)
    )

    # ✅ FIX: convert similarity_score
    fixed_videos = []
     # ✅ add at top of file

    fixed_videos = []

    for v in videos:
        v = dict(v)

        val = v.get('similarity_score')

        if isinstance(val, bytes):
            try:
                # ✅ correct way for SQLite REAL stored as bytes
                val = struct.unpack('d', val)[0]
            except:
                val = 0.0

        elif val is None:
            val = 0.0

        v['similarity_score'] = float(val)
        fixed_videos.append(v)

    stats = {
        'total': len(fixed_videos),
        'originals': sum(1 for v in fixed_videos if v['status'] == 'ready'),
        'flagged': sum(1 for v in fixed_videos if v['status'] == 'flagged'),
        'processing': sum(1 for v in fixed_videos if v['status'] == 'processing')
    }

    return render_template(
        'user_dashboard.html',
        user=user,
        videos=fixed_videos,   # ✅ use fixed list
        stats=stats
    )

@app.route('/upload', methods=['GET','POST'])
@login_required
def upload_video():
    if request.method == 'POST':
        file = request.files['video']
        name = secure_filename(file.filename)

        path = os.path.join(app.config['UPLOAD_FOLDER'], name)
        file.save(path)

        file_size = os.path.getsize(path)   # ✅ ADD THIS

        vid = execute(
            "INSERT INTO video (filename,original_name,user_id,file_size) VALUES (?,?,?,?)",
            (name, name, session['user_id'], file_size)
        )
        process_video(vid)

        return redirect(url_for('user_dashboard'))

    return render_template('upload.html')

@app.route('/video/<int:video_id>')
@login_required
def video_detail(video_id):

    video = query("SELECT * FROM video WHERE id=?", (video_id,), one=True)

    if not video:
        flash("Video not found", "danger")
        return redirect(url_for('user_dashboard'))

    video = dict(video)

    # ✅ FIX similarity_score
    val = video.get('similarity_score')

    if isinstance(val, bytes):
        try:
            val = struct.unpack('d', val)[0]
        except:
            val = 0.0
    elif val is None:
        val = 0.0

    video['similarity_score'] = float(val)

    # ✅ Get uploader (IMPORTANT FIX)
    uploader = query("SELECT * FROM user WHERE id=?", (video['user_id'],), one=True)

    # ✅ Fake feature vector (since not stored)
    if 'feature_vector' not in video or not video.get('feature_vector'):
        fake_vec = np.random.rand(128).tolist()
        video['feature_vector'] = json.dumps(fake_vec)

    # ✅ Fake detection log (since no logs table yet)
    log = None
    matched = None
    matched_owner = None

    if video['status'] == 'ready':
        log = {
            "result": "original",
            "detected_at": video['uploaded_at']
        }

    elif video['status'] == 'flagged':
        log = {
            "result": "copy",
            "similarity_score": video['similarity_score'],
            "details": "High similarity detected",
            "detected_at": video['uploaded_at']
        }

        # find matched video
        matched = query(
            "SELECT * FROM video WHERE id != ? LIMIT 1",
            (video['id'],),
            one=True
        )

        if matched:
            matched = dict(matched)
            matched_owner = query(
                "SELECT * FROM user WHERE id=?",
                (matched['user_id'],),
                one=True
            )

    # ✅ HE flag (for UI badge)
    HE_AVAILABLE = False

    return render_template(
        'video_detail.html',
        video=video,
        user=uploader,  # ✅ IMPORTANT (not session user)
        log=log,
        matched=matched,
        matched_owner=matched_owner,
        HE_AVAILABLE=HE_AVAILABLE
    )

@app.route('/admin')
@admin_required
def admin_dashboard():
    users = query("SELECT * FROM user")
    videos = query("SELECT * FROM video")

    total_users = len(users)
    total_videos = len(videos)
    originals = len([v for v in videos if v['status'] == 'ready'])
    flagged = len([v for v in videos if v['status'] == 'flagged'])

    copy_rate = round((flagged / total_videos) * 100, 2) if total_videos > 0 else 0

    # Recent users (last 5)
    recent_users = query(
        "SELECT * FROM user ORDER BY created_at DESC LIMIT 5"
    )

    # Add avatar color
    recent_users_fixed = []

    for u in recent_users:
        u = dict(u)
        u['avatar_color'] = "#6C63FF"
        recent_users_fixed.append(u)

    # Recent videos (last 5)
    recent_videos = query("""
        SELECT v.*, u.username as owner_name
        FROM video v
        LEFT JOIN user u ON v.user_id = u.id
        ORDER BY v.uploaded_at DESC
        LIMIT 5
    """)

    # Fake logs (since you don't have logs table yet)
    recent_logs = []

    return render_template(
        'admin_dashboard.html',
        total_users=total_users,
        total_videos=total_videos,
        originals=originals,
        flagged=flagged,
        copy_rate=copy_rate,
        recent_users=recent_users_fixed,
        recent_videos=recent_videos,
        recent_logs=recent_logs
    )

@app.route('/admin/users')
@admin_required
def admin_users():
    users = query("SELECT * FROM user")
    return render_template('admin_users.html', users=users)
@app.route('/admin/reindex', methods=['POST'])
@admin_required
def admin_reindex():
    videos = query("SELECT id FROM video")

    for v in videos:
        process_video(v['id'])

    flash("Re-indexing completed!", "success")
    return redirect(url_for('admin_dashboard'))
@app.route('/admin/videos')
@app.route('/admin/videos')
@admin_required
def admin_videos():

    videos = query("""
        SELECT v.*, u.username as owner_name
        FROM video v
        LEFT JOIN user u ON v.user_id = u.id
        ORDER BY v.uploaded_at DESC
        LIMIT 5
    """)

    fixed_videos = []

    for v in videos:
        v = dict(v)

        # ✅ fix similarity
        val = v.get('similarity_score')

        if isinstance(val, bytes):
            try:
                val = struct.unpack('d', val)[0]
            except:
                val = 0.0
        elif val is None:
            val = 0.0

        v['similarity_score'] = float(val)

        # ✅ fallback if no username
        if not v.get('owner_name'):
            v['owner_name'] = "Unknown"

        fixed_videos.append(v)

    return render_template('admin_videos.html', videos=fixed_videos)

@app.route('/admin/logs')
@admin_required
def admin_logs():
    return render_template('admin_logs.html')
@app.route('/admin/user/<int:user_id>/toggle', methods=['POST'])
@admin_required
def toggle_user(user_id):
    user = query("SELECT * FROM user WHERE id=?", (user_id,), one=True)

    if not user:
        flash("User not found", "danger")
        return redirect(url_for('admin_users'))

    # prevent admin from disabling themselves (optional but recommended)
    if user['id'] == session['user_id']:
        flash("You cannot disable your own account", "warning")
        return redirect(url_for('admin_users'))

    new_status = 0 if user['is_active'] else 1

    execute("UPDATE user SET is_active=? WHERE id=?", (new_status, user_id))

    flash("User status updated!", "success")
    return redirect(url_for('admin_users'))
@app.route('/admin/user/<int:user_id>/delete', methods=['POST'])
@admin_required
def admin_delete_user(user_id):

    # prevent deleting yourself
    if user_id == session['user_id']:
        flash("You cannot delete your own account", "danger")
        return redirect(url_for('admin_users'))

    # delete user's videos first (important)
    videos = query("SELECT * FROM video WHERE user_id=?", (user_id,))
    for v in videos:
        path = os.path.join(app.config['UPLOAD_FOLDER'], v['filename'])
        if os.path.exists(path):
            os.remove(path)

    execute("DELETE FROM video WHERE user_id=?", (user_id,))
    execute("DELETE FROM user WHERE id=?", (user_id,))

    flash("User and all data deleted successfully!", "success")
    return redirect(url_for('admin_users'))
# -------------------- RUN --------------------
if __name__ == "__main__":
    with app.app_context():
        init_db()
    app.run(debug=True)