import base64
import cv2
import numpy as np
from deepface import DeepFace

MODEL_NAME = "Facenet512"
DISTANCE_THRESHOLD = 0.40

# Load OpenCV's built-in Haar Cascade for fast face count validation
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def base64_to_cv2(base64_str: str) -> np.ndarray:
    """Decodes a base64 camera string into an OpenCV BGR image."""
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
    img_bytes = base64.b64decode(base64_str)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image data received.")
    return image


def validate_face_count(image: np.ndarray) -> int:
    """
    Checks that exactly ONE face is present in the frame.
    Rejects 0 faces and multi-person proxy attempts.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=5,
        minSize=(80, 80)
    )
    count = len(faces)

    if count == 0:
        raise ValueError("No face detected in camera frame. Please look directly at the lens.")
    if count > 1:
        raise ValueError(f"Security Alert: Multiple faces ({count}) detected in frame! Only 1 person allowed.")
    
    return count


def extract_embedding(image: np.ndarray) -> list:
    """
    Verifies single face presence, then extracts a 512-D DeepFace embedding.
    """
    # 1. Enforce single-face constraint first
    validate_face_count(image)

    # 2. Extract biometric representation
    try:
        embeddings = DeepFace.represent(
            img_path=image,
            model_name=MODEL_NAME,
            enforce_detection=True,
            detector_backend="opencv"
        )
        return embeddings[0]["embedding"]
    except ValueError as ve:
        raise ve
    except Exception:
        raise ValueError("Facial feature extraction failed. Ensure good lighting and a steady gaze.")


def compute_cosine_distance(vector_a: list, vector_b: list) -> float:
    """Computes Cosine Distance (1 - Cosine Similarity) between two facial embeddings."""
    a = np.array(vector_a, dtype=np.float32)
    b = np.array(vector_b, dtype=np.float32)

    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 1.0

    cosine_similarity = dot_product / (norm_a * norm_b)
    return float(round(1.0 - cosine_similarity, 4))