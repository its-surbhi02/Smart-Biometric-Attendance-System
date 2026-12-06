from pydantic import BaseModel
from typing import Optional

class StudentRegisterRequest(BaseModel):
    roll_no: str
    name: str
    image_base64: str

class SessionCreateRequest(BaseModel):
    subject_code: str
    subject_name: str
    latitude: float
    longitude: float
    radius_meters: Optional[float] = 50.0

class StudentCheckInRequest(BaseModel):
    roll_no: str
    latitude: float
    longitude: float
    image_base64: str
    qr_token: str
    session_id: Optional[int] = None
    liveness_verified: bool = False