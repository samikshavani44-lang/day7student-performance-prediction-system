import getpass
import math
import os
import pickle
import random
import re
import secrets
import sqlite3
import time
from contextlib import closing
from functools import wraps
from pathlib import Path

import pandas as pd
from flask import (Flask, abort, flash, g, jsonify, redirect, render_template,
                   request, session, url_for)
from flask_wtf.csrf import CSRFProtect
from werkzeug.security import check_password_hash, generate_password_hash

HERE = Path(__file__).resolve().parent
DB = HERE / "db.sqlite"
CATEGORIES = ["Pass", "Needs Improvement", "Fail"]
FIELDS = {  # column: (label, max value)
    "attendance": ("Attendance %", 100),
    "internal": ("Internal marks", 100),
    "assignment": ("Assignment completion %", 100),
    "study_hours": ("Study hours per day", 16),
    "previous": ("Previous semester marks", 100),
}
TIPS = {
    "attendance": "Set a weekly attendance target, plan around your timetable and talk to your mentor about anything making you miss class.",
    "internal": "Revise after each class, practise past questions and ask your teacher about weak topics.",
    "assignment": "List every deadline, split each assignment into small tasks and submit a day early.",
    "study_hours": "Add 30 minutes a day, use focused blocks with short breaks and keep a fixed time.",
    "previous": "Revisit last semester's weak subjects, especially topics this semester builds on.",
}

app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
                  SESSION_COOKIE_SAMESITE="Lax")
CSRFProtect(app)

with open(HERE / "model.pkl", "rb") as f:
    bundle = pickle.load(f)
model, PASS_AVG = bundle["model"], bundle["pass_avg"]
failed_logins = {}


def query(sql, args=()):
    with closing(sqlite3.connect(DB)) as con, con:
        con.row_factory = sqlite3.Row
        return con.execute(sql, args).fetchall()


def predict(values):
    probs = model.predict_proba(pd.DataFrame([values])[list(FIELDS)])[0]
    p = dict(zip(model.classes_, (round(float(x) * 100, 1) for x in probs)))
    return max(p, key=p.get), p


def insert_student(roll, name, values, password_hash=None):
    result, p = predict(values)
    query("""INSERT INTO students(roll, name, attendance, internal, assignment,
             study_hours, previous, prediction, p_pass, p_improve, p_fail, password_hash)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
          (roll, name, *[values[k] for k in FIELDS], result, p.get("Pass", 0),
           p.get("Needs Improvement", 0), p.get("Fail", 0), password_hash))


def init_db():
    query("CREATE TABLE IF NOT EXISTS admins(username TEXT PRIMARY KEY, password_hash TEXT)")
    query("""CREATE TABLE IF NOT EXISTS students(
             id INTEGER PRIMARY KEY AUTOINCREMENT, roll TEXT UNIQUE NOT NULL,
             name TEXT NOT NULL, attendance REAL, internal REAL, assignment REAL,
             study_hours REAL, previous REAL, prediction TEXT,
             p_pass REAL, p_improve REAL, p_fail REAL, password_hash TEXT)""")
    if query("SELECT COUNT(*) FROM students")[0][0]:
        return
    # Sample records. They cannot log in until the admin sets a password.
    random.seed(1)
    first = ["Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Sneha", "Arjun", "Priya"]
    last = ["Patil", "Sharma", "Kulkarni", "Reddy", "Nair", "Joshi"]
    sample = pd.read_csv(HERE / "students.csv").head(35)
    for i, row in enumerate(sample.to_dict("records"), start=1):
        insert_student(f"S{i:03d}", f"{random.choice(first)} {random.choice(last)}",
                       {k: row[k] for k in FIELDS})


def create_admin():
    if query("SELECT 1 FROM admins"):
        return
    print("Create the admin account (username: admin). Typing stays hidden.")
    while True:
        pw = getpass.getpass("New admin password (min 8 characters): ")
        if len(pw) >= 8 and pw == getpass.getpass("Repeat password: "):
            break
        print("Too short or not matching. Try again.")
    query("INSERT INTO admins VALUES (?,?)", ("admin", generate_password_hash(pw)))


@app.before_request
def load_user():
    g.role, g.student = session.get("role"), None
    if g.role == "student":
        rows = query("SELECT * FROM students WHERE id=?", (session.get("sid"),))
        if rows and rows[0]["password_hash"]:
            g.student = rows[0]
        else:
            session.clear()
            g.role = None


def require(*roles):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not g.role:
                return redirect(url_for("login"))
            if g.role not in roles:
                abort(403)
            return view(*args, **kwargs)
        return wrapped
    return decorator


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        role = request.form.get("role")
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        key = (request.remote_addr, role, username.upper())
        count, since = failed_logins.get(key, (0, 0))
        if time.time() - since > 300:
            count = 0
        if count >= 5:
            flash("Too many attempts. Try again in 5 minutes.", "danger")
            return render_template("login.html"), 429

        if role == "admin":
            rows = query("SELECT * FROM admins WHERE username=?", (username.lower(),))
        else:
            role = "student"
            rows = query("SELECT * FROM students WHERE roll=?", (username.upper(),))

        if rows and rows[0]["password_hash"] and check_password_hash(rows[0]["password_hash"], password):
            failed_logins.pop(key, None)
            session.clear()
            session["role"] = role
            if role == "student":
                session["sid"] = rows[0]["id"]
            flash("Logged in successfully.", "success")
            return redirect(url_for("index" if role == "student" else "dashboard"))
        failed_logins[key] = (count + 1, time.time())
        flash("Invalid username or password.", "danger")
    return render_template("login.html")


@app.post("/logout")
def logout():
    session.clear()
    flash("Logged out.", "success")
    return redirect(url_for("login"))


@app.route("/students")
@require("admin")
def students():
    q = request.args.get("q", "").strip()
    category = request.args.get("category", "")
    where, args = "WHERE (name LIKE ? OR roll LIKE ?)", [f"%{q}%", f"%{q}%"]
    if category in CATEGORIES:
        where += " AND prediction=?"
        args.append(category)
    total = query(f"SELECT COUNT(*) FROM students {where}", args)[0][0]
    pages = max(1, math.ceil(total / 10))
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    rows = query(f"SELECT * FROM students {where} ORDER BY roll LIMIT 10 OFFSET ?",
                 [*args, (page - 1) * 10])
    return render_template("students.html", rows=rows, q=q, category=category,
                           categories=CATEGORIES, page=page, pages=pages, total=total)


def read_form(current_id=None):
    """Validate the add/edit form. Returns (data, errors)."""
    errors, values = [], {}
    roll = request.form.get("roll", "").strip().upper()
    name = request.form.get("name", "").strip()
    password = request.form.get("password", "")
    if not re.fullmatch(r"[A-Z0-9-]{1,20}", roll):
        errors.append("Roll number: use up to 20 letters, digits or hyphens.")
    elif query("SELECT 1 FROM students WHERE roll=? AND id IS NOT ?", (roll, current_id)):
        errors.append("That roll number already exists.")
    if not 2 <= len(name) <= 60:
        errors.append("Name must be 2 to 60 characters.")
    for key, (label, high) in FIELDS.items():
        try:
            values[key] = float(request.form.get(key, ""))
            if not 0 <= values[key] <= high:
                raise ValueError
        except ValueError:
            errors.append(f"{label} must be between 0 and {high}.")
    if (current_id is None or password) and len(password) < 8:
        errors.append("Password must be at least 8 characters.")
    return (roll, name, values, password), errors


@app.route("/students/add", methods=["GET", "POST"])
@require("admin")
def add_student():
    if request.method == "POST":
        (roll, name, values, password), errors = read_form()
        if not errors:
            insert_student(roll, name, values, generate_password_hash(password))
            flash(f"Added {name}.", "success")
            return redirect(url_for("students"))
        for e in errors:
            flash(e, "danger")
    return render_template("add_student.html", s=request.form, fields=FIELDS)


@app.route("/students/<int:sid>/edit", methods=["GET", "POST"])
@require("admin")
def edit_student(sid):
    rows = query("SELECT * FROM students WHERE id=?", (sid,))
    if not rows:
        abort(404)
    if request.method == "POST":
        (roll, name, values, password), errors = read_form(sid)
        if not errors:
            result, p = predict(values)
            pw_hash = generate_password_hash(password) if password else rows[0]["password_hash"]
            query("""UPDATE students SET roll=?, name=?, attendance=?, internal=?,
                     assignment=?, study_hours=?, previous=?, prediction=?, p_pass=?,
                     p_improve=?, p_fail=?, password_hash=? WHERE id=?""",
                  (roll, name, *[values[k] for k in FIELDS], result, p.get("Pass", 0),
                   p.get("Needs Improvement", 0), p.get("Fail", 0), pw_hash, sid))
            flash(f"Updated {name}. Prediction: {result}.", "success")
            return redirect(url_for("students"))
        for e in errors:
            flash(e, "danger")
    s = request.form if request.method == "POST" else rows[0]
    return render_template("edit_student.html", s=s, fields=FIELDS)


@app.post("/students/<int:sid>/delete")
@require("admin")
def delete_student(sid):
    query("DELETE FROM students WHERE id=?", (sid,))
    flash("Student deleted.", "success")
    return redirect(url_for("students"))


@app.route("/dashboard")
@require("admin")
def dashboard():
    total = query("SELECT COUNT(*) FROM students")[0][0]
    found = {r["prediction"]: r for r in query(
        """SELECT prediction, COUNT(*) AS n, AVG(attendance) AS attendance,
           AVG(internal) AS internal, AVG(previous) AS previous
           FROM students GROUP BY prediction""")}
    stats = []
    for c in CATEGORIES:
        r = found.get(c)
        stats.append({
            "name": c, "count": r["n"] if r else 0,
            "percent": round(r["n"] * 100 / total, 1) if r else 0,
            **{k: round(r[k], 1) if r else 0 for k in ("attendance", "internal", "previous")}})
    return render_template("dashboard.html", total=total, stats=stats)


def bot_reply(message, s):
    text = message.lower()
    topics = {"attendance": ("attend", "attendence"), "internal": ("internal",),
              "assignment": ("assignment",), "study_hours": ("study", "hours"),
              "previous": ("previous", "semester")}
    topic = next((k for k, words in topics.items() if any(w in text for w in words)), None)
    asks_why = any(w in text for w in ("why", "predict", "result", "reason"))

    if topic and not asks_why:
        reply = TIPS[topic]
        if s:
            reply = (f"{s['name']}'s {FIELDS[topic][0]}: {s[topic]:g} "
                     f"(passing average {PASS_AVG[topic]:g}).\n{reply}")
        return reply

    if asks_why or "improve" in text:
        if not s:
            return "Please select a student or type a valid roll number first."
        gaps = [k for k in FIELDS if s[k] < PASS_AVG[k]]
        gaps.sort(key=lambda k: (PASS_AVG[k] - s[k]) / PASS_AVG[k], reverse=True)
        reply = f"{s['name']} is predicted: {s['prediction']}."
        if not gaps:
            return reply + "\nNo value is below the average of passing students."
        reply += "\nLikely contributing factors (not certain causes):"
        for k in gaps[:3]:
            reply += f"\n• {FIELDS[k][0]}: {s[k]:g} vs {PASS_AVG[k]:g}. {TIPS[k]}"
        return reply

    return ("I can answer questions like:\n• How can I improve my attendance?\n"
            "• Why was this student predicted to fail?\n• How can I improve?")


@app.route("/chatbot", methods=["GET", "POST"])
@require("admin", "student")
def chatbot():
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        s = g.student  # students can only ask about themselves
        if g.role == "admin":
            roll = str(body.get("roll", "")).strip().upper()
            rows = query("SELECT * FROM students WHERE roll=?", (roll,))
            s = rows[0] if rows else None
        return jsonify(reply=bot_reply(str(body.get("message", ""))[:300], s))
    people = query("SELECT roll, name FROM students ORDER BY roll") if g.role == "admin" else []
    return render_template("chatbot.html", people=people)


@app.route("/about")
def about():
    return render_template("about.html")


init_db()

if __name__ == "__main__":
    create_admin()
    app.run(debug=False)