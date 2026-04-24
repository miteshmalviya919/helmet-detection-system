from pathlib import Path
from uuid import uuid4

from flask import Flask, Response, flash, redirect, render_template, request, session, url_for
from werkzeug.utils import secure_filename

try:
    from .main import UPLOAD_DIR, get_records, get_records_by_plate, init_db, stream_detection
except ImportError:
    from main import UPLOAD_DIR, get_records, get_records_by_plate, init_db, stream_detection

app = Flask(__name__)
app.secret_key = "godzilla"

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
VIDEO_JOBS = {}



@app.route('/non_admin')
def user_view():
    return render_template('non_admin.html')
    
    
def login_required(view):
    def wrapped(*args, **kwargs):
        if not session.get("admin_logged_in"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    wrapped.__name__ = view.__name__
    return wrapped


@app.before_request
def setup_database():
    init_db()


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["admin_logged_in"] = True
            return redirect(url_for("dashboard"))

        flash("Invalid admin username or password.")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    records = get_records()
    return render_template("admin_dashboard.html", total=len(records), latest=records[:5])


@app.route("/video", methods=["GET", "POST"])
@login_required
def video():
    if request.method == "POST":
        uploaded_file = request.files.get("video")
        if not uploaded_file or not uploaded_file.filename:
            flash("Choose a video file first.")
            return redirect(url_for("video"))

        original_name = secure_filename(uploaded_file.filename)
        extension = Path(original_name).suffix.lower()
        if extension not in ALLOWED_VIDEO_EXTENSIONS:
            flash("Upload a video file: mp4, avi, mov, mkv, or webm.")
            return redirect(url_for("video"))

        job_id = uuid4().hex
        saved_name = f"{job_id}_{original_name}"
        saved_path = UPLOAD_DIR / saved_name
        uploaded_file.save(saved_path)
        VIDEO_JOBS[job_id] = {"path": str(saved_path), "name": original_name, "status": "processing"}
        return redirect(url_for("video_run", job_id=job_id))

    return render_template("detect_video.html")


@app.route("/video/<job_id>")
@login_required
def video_run(job_id):
    job = VIDEO_JOBS.get(job_id)
    if not job:
        flash("Video job was not found. Upload the video again.")
        return redirect(url_for("video"))
    return render_template("detect_video.html", job_id=job_id, job=job)


@app.route("/video_feed/<job_id>")
@login_required
def video_feed(job_id):
    job = VIDEO_JOBS.get(job_id)
    if not job:
        return Response(status=404)

    def mark_complete():
        job["status"] = "complete"

    return Response(
        stream_detection(job["path"], source_label=f"video:{job['name']}", on_complete=mark_complete),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/camera")
@login_required
def camera():
    source = request.args.get("source", "0").strip()
    return render_template("detect_camera.html", source=source)


@app.route("/camera_feed")
@login_required
def camera_feed():
    source = request.args.get("source", "0").strip()
    capture_source = int(source) if source.isdigit() else source
    return Response(
        stream_detection(capture_source, source_label=f"camera:{source}"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/records")
@login_required
def records():
    return render_template("records.html", records=get_records())


@app.route("/user", methods=["GET", "POST"])
def user():
    result = None
    plate = ""

    if request.method == "POST":
        plate = request.form.get("plate", "").strip().upper()
        matches = get_records_by_plate(plate)
        result = matches

    return render_template("user_check.html", result=result, plate=plate)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
