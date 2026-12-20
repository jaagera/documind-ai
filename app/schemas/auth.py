
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
)


# --------------------------------------------------
# USER REGISTRATION
# --------------------------------------------------

class UserRegister(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Password cannot be empty.")

        return value


# --------------------------------------------------
# USER RESPONSE
# --------------------------------------------------

class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: EmailStr
    is_active: bool


# --------------------------------------------------
# REGISTRATION RESPONSE
# --------------------------------------------------

class RegistrationResponse(BaseModel):
    message: str
    user: UserResponse


# --------------------------------------------------
# LOGIN TOKEN RESPONSE
# --------------------------------------------------

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"

