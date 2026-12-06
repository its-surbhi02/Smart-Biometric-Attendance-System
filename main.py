import os
import io
import json
import sqlite3
import pandas as pd
import cv2
from datetime import datetime

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from schemas import (
    StudentRegisterRequest, 
    StudentCheckInRequest, 
    SessionCreateRequest
)
from services.database import get_db, init_db
from services.geo_service import is_within_geofence
from services.qr_service import generate_qr_token, verify_qr_token
from services.face_service import (
    base64_to_cv2,
    extract_embedding,
    compute_cosine_distance,
    DISTANCE_THRESHOLD
)

app = FastAPI(title="Smart Face & Geofence Attendance System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.on_event("startup")
def startup_event():
    init_db()


# ===================== UI ROUTES =====================

@app.get("/")
def home_page():
    return FileResponse("static/checkin.html")

@app.get("/register")
def register_page():
    return FileResponse("static/register.html")

@app.get("/dashboard")
def dashboard_page():
    return FileResponse("static/dashboard.html")


# ===================== SESSION & QR MANAGEMENT =====================

@app.post("/api/sessions/create")
def create_session(payload: SessionCreateRequest):
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("UPDATE sessions SET is_active = 0 WHERE subject_code = ?", (payload.subject_code.strip(),))

    cursor.execute("""
        INSERT INTO sessions (subject_code, subject_name, latitude, longitude, radius_meters, is_active)
        VALUES (?, ?, ?, ?, ?, 1)
    """, (
        payload.subject_code.strip().upper(),
        payload.subject_name.strip(),
        payload.latitude,
        payload.longitude,
        payload.radius_meters
    ))

    session_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return {
        "status": "success",
        "session_id": session_id,
        "message": f"Session active for {payload.subject_name}."
    }

@app.get("/api/sessions/active")
def get_active_session():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, subject_code, subject_name, latitude, longitude, radius_meters, created_at 
        FROM sessions 
        WHERE is_active = 1 
        ORDER BY created_at DESC LIMIT 1
    """)
    session = cursor.fetchone()
    conn.close()

    if not session:
        return {"active": False, "session": None}
    return {"active": True, "session": dict(session)}

@app.get("/api/sessions/qr-token")
def get_session_qr_token():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM sessions WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1")
    session = cursor.fetchone()
    conn.close()

    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No active session found.")

    return generate_qr_token(session["id"])

@app.post("/api/sessions/close/{session_id}")
def close_session(session_id: int):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("UPDATE sessions SET is_active = 0 WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()
    return {"status": "success", "message": "Attendance session closed."}


# ===================== STUDENT REGISTRATION =====================

@app.post("/api/register")
def register_student(payload: StudentRegisterRequest):
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("SELECT roll_no FROM students WHERE roll_no = ?", (payload.roll_no.strip(),))
    if cursor.fetchone():
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Student with Roll No '{payload.roll_no}' is already registered."
        )

    try:
        image = base64_to_cv2(payload.image_base64)
        embedding = extract_embedding(image)
    except ValueError as e:
        conn.close()
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except Exception:
        conn.close()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Model processing failed.")

    faces_dir = os.path.join("data", "registered_faces")
    photo_filename = f"{payload.roll_no.strip()}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
    photo_path = os.path.join(faces_dir, photo_filename)
    cv2.imwrite(photo_path, image)

    cursor.execute("""
        INSERT INTO students (roll_no, name, embedding, photo_path)
        VALUES (?, ?, ?, ?)
    """, (payload.roll_no.strip(), payload.name.strip(), json.dumps(embedding), photo_path))

    conn.commit()
    conn.close()

    return {
        "status": "success",
        "message": f"Student {payload.name} ({payload.roll_no}) registered successfully."
    }


# ===================== VERIFIED CHECK-IN =====================

@app.post("/api/checkin")
def student_checkin(payload: StudentCheckInRequest):
    roll_no = payload.roll_no.strip()
    conn = get_db()
    cursor = conn.cursor()

    # 1. Enforce Liveness Detection
    if not payload.liveness_verified:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Biometric liveness check required. Please blink naturally to verify live presence."
        )

    # 2. Fetch Active Session
    if payload.session_id:
        cursor.execute("SELECT * FROM sessions WHERE id = ? AND is_active = 1", (payload.session_id,))
    else:
        cursor.execute("SELECT * FROM sessions WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1")
    
    active_session = cursor.fetchone()
    if not active_session:
        conn.close()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No active lecture session open.")

    session_id = active_session["id"]

    # 3. Validate Rotating QR Token
    is_valid_qr = verify_qr_token(payload.qr_token.strip(), session_id)
    if not is_valid_qr:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="QR Code expired or invalid! You must scan the live projector screen."
        )

    # 4. Check Dynamic Geofence
    within_fence, distance = is_within_geofence(
        payload.latitude,
        payload.longitude,
        active_session["latitude"],
        active_session["longitude"],
        active_session["radius_meters"]
    )

    if not within_fence:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Location verification failed: You are {distance}m away (Limit: {active_session['radius_meters']}m)."
        )

    # 5. Check Registration
    cursor.execute("SELECT roll_no, name, embedding FROM students WHERE roll_no = ?", (roll_no,))
    student = cursor.fetchone()
    if not student:
        conn.close()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Roll No '{roll_no}' is not registered.")

    # 6. Check Duplicate Check-in
    cursor.execute("SELECT id FROM attendance WHERE roll_no = ? AND session_id = ?", (roll_no, session_id))
    if cursor.fetchone():
        conn.close()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Attendance already marked for this class session.")

    # 7. Extract Live Face Embedding (Single-Face Enforced)
    try:
        live_img = base64_to_cv2(payload.image_base64)
        live_embedding = extract_embedding(live_img)
    except ValueError as e:
        conn.close()
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))

    # 8. Cosine Distance Comparison
    registered_embedding = json.loads(student["embedding"])
    cosine_dist = compute_cosine_distance(registered_embedding, live_embedding)

    if cosine_dist > DISTANCE_THRESHOLD:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Face mismatch. Cosine score: {cosine_dist} (Threshold: <= {DISTANCE_THRESHOLD})."
        )

    # 9. Record Attendance
    cursor.execute("""
        INSERT INTO attendance (session_id, roll_no, name, distance_meters, similarity_score, status)
        VALUES (?, ?, ?, ?, ?, 'PRESENT')
    """, (session_id, roll_no, student["name"], distance, round(1.0 - cosine_dist, 4)))

    conn.commit()
    conn.close()

    return {
        "status": "success",
        "message": f"Attendance marked for {student['name']}.",
        "student_name": student["name"],
        "distance_meters": distance,
        "match_confidence": round((1.0 - cosine_dist) * 100, 2)
    }


# ===================== ANALYTICS & EXPORT =====================

@app.get("/api/analytics/defaulters")
def get_defaulter_report():
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(DISTINCT id) FROM sessions")
    total_sessions = cursor.fetchone()[0] or 1

    query = """
    SELECT 
        s.roll_no,
        s.name,
        COUNT(a.id) as classes_attended,
        ? as total_classes,
        ROUND((CAST(COUNT(a.id) AS REAL) / ?) * 100, 1) as percentage
    FROM students s
    LEFT JOIN attendance a ON s.roll_no = a.roll_no AND a.status = 'PRESENT'
    GROUP BY s.roll_no, s.name
    ORDER BY percentage ASC
    """
    cursor.execute(query, (total_sessions, total_sessions))
    records = [dict(row) for row in cursor.fetchall()]
    conn.close()

    defaulters = [r for r in records if r["percentage"] < 75.0]
    return {
        "total_sessions": total_sessions,
        "students": records,
        "defaulter_count": len(defaulters)
    }


@app.get("/api/attendance")
def get_attendance_logs():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT a.id, a.roll_no, a.name, a.timestamp, a.distance_meters, a.similarity_score, a.status, s.subject_name
        FROM attendance a
        LEFT JOIN sessions s ON a.session_id = s.id
        ORDER BY a.timestamp DESC
    """)
    records = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return {"records": records, "total": len(records)}


@app.get("/api/export-excel")
def export_excel():
    conn = get_db()
    df = pd.read_sql_query("""
        SELECT 
            a.id AS 'Record ID',
            s.subject_name AS 'Subject',
            a.roll_no AS 'Roll Number',
            a.name AS 'Student Name',
            a.timestamp AS 'Check-in Time',
            a.distance_meters AS 'Distance (m)',
            a.similarity_score AS 'Confidence Score',
            a.status AS 'Status'
        FROM attendance a
        LEFT JOIN sessions s ON a.session_id = s.id
        ORDER BY a.timestamp DESC
    """, conn)
    conn.close()

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Attendance_Log")
    output.seek(0)

    filename = f"Attendance_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )