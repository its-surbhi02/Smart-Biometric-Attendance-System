import hmac
import hashlib
import time

SECRET_KEY = "smart-attendance-mca-cryptographic-salt"
WINDOW_SECONDS = 30  # QR code regenerates every 30 seconds


def get_current_window() -> int:
    return int(time.time() // WINDOW_SECONDS)


def get_window_remaining_seconds() -> int:
    return int(WINDOW_SECONDS - (time.time() % WINDOW_SECONDS))


def generate_qr_token(session_id: int) -> dict:
    time_window = get_current_window()
    payload = f"{session_id}:{time_window}".encode()
    signature = hmac.new(SECRET_KEY.encode(), payload, hashlib.sha256).hexdigest()[:10]
    token = f"{session_id}_{time_window}_{signature}"

    return {
        "session_id": session_id,
        "token": token,
        "expires_in": get_window_remaining_seconds(),
        "window_seconds": WINDOW_SECONDS
    }


def verify_qr_token(token: str, session_id: int) -> bool:
    if not token or "_" not in token:
        return False

    try:
        parts = token.split("_")
        if len(parts) != 3:
            return False

        t_session_id, t_window, signature = int(parts[0]), int(parts[1]), parts[2]

        if t_session_id != session_id:
            return False

        current_window = get_current_window()

        # Allow current window or previous window (grace period for network/blink time)
        if abs(current_window - t_window) > 1:
            return False

        payload = f"{t_session_id}:{t_window}".encode()
        expected_sig = hmac.new(SECRET_KEY.encode(), payload, hashlib.sha256).hexdigest()[:10]

        return hmac.compare_digest(signature, expected_sig)
    except Exception:
        return False