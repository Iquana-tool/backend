import json

from fastapi import APIRouter, HTTPException, Depends, Query, Request
from fastapi.security import OAuth2PasswordRequestForm
from iquana_toolbox.schemas.user import User
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_session
from app.database.users import Users, utc_now
from app.schemas.account import MAX_PREFERENCES_BYTES, PasswordChange, ProfileUpdate
from app.schemas.account_invites import InviteRegistration
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.credentials import CredentialKind, LlmCredentialSet
from app.services import credentials as credentials_service
from app.services import llm_usage
from app.services.auth import create_access_token, get_current_user, verify_password, get_password_hash
from app.services.activity_log.emit import emit_navigation
from app.services.database_access import account_invites as invites_db

router = APIRouter(prefix="/auth", tags=["auth"])


# There is no open self-registration: registering needs a link an admin sent
# (``POST /admin/account-invites``). Both routes are public -- the invitee has no
# account yet -- and the token is the whole authorisation.
@router.get("/invites/{token}")
def preview_registration_link(token: str, db: Session = Depends(get_session)):
    """Whether a registration link can still be used, before showing the form."""
    return {"success": True, "invite": invites_db.preview(token, db).model_dump(mode="json")}


@router.post("/register")
def register_with_link(body: InviteRegistration, db: Session = Depends(get_session)):
    """Create your own account with a registration link."""
    account = invites_db.register(body, db)
    return {"success": True, "message": "Account created.", "name": account.username}



@router.post("/login")
def login_user(request: Request,
               form_data: OAuth2PasswordRequestForm = Depends(),
               db: Session = Depends(get_session)):
    user = db.query(Users).filter_by(username=form_data.username).first()
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username")
    elif not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid password")
    access_token = create_access_token(data={"sub": user.username})
    user.last_login_at = utc_now()
    db.commit()
    # Marks the start of a participant's session server-side. Failed attempts are
    # deliberately not recorded here: the api component already logs the 401, and a
    # study has no use for a per-attempt record tied to a password entry.
    emit_navigation("session.login",
                    username=user.username,
                    session_id=request.headers.get("x-activity-session"))
    return {
        "success": True,
        "message": "Successfully logged in.",
        "access_token": access_token,
        "token_type": "bearer"}


@router.get("/me")
def read_users_me(current_user: User = Depends(get_current_user)):
    return current_user


@router.patch("/me")
def update_profile(body: ProfileUpdate,
                   current_user: AuthenticatedUser = Depends(get_current_user),
                   db: Session = Depends(get_session)):
    """Change one's own display name, email address or preferences.

    Answers with the same shape as ``GET /auth/me``, so the client can replace what
    it holds instead of fetching it again.
    """
    account = db.query(Users).filter_by(username=current_user.username).one()
    sent = body.model_fields_set
    if "display_name" in sent:
        account.display_name = body.display_name
    if "email" in sent:
        account.email = body.email
    if body.preferences:
        merged = dict(account.preferences or {})
        for key, value in body.preferences.items():
            if value is None:
                merged.pop(key, None)
            else:
                merged[key] = value
        if len(json.dumps(merged)) > MAX_PREFERENCES_BYTES:
            raise HTTPException(status_code=422, detail="Preferences are too large to store.")
        # Assigned as a new dict: an in-place change to a JSON column is not seen
        # by the session and would silently not be saved.
        account.preferences = merged
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="That email address is already in use.")
    db.refresh(account)
    return AuthenticatedUser.from_query(account)


@router.post("/password")
def change_password(body: PasswordChange,
                    current_user: AuthenticatedUser = Depends(get_current_user),
                    db: Session = Depends(get_session)):
    """Change one's own password, signing out every other session.

    The response carries a fresh token for this session, which would otherwise be
    signed out along with the rest.
    """
    account = db.query(Users).filter_by(username=current_user.username).one()
    if not verify_password(body.current_password, account.hashed_password):
        # 400, not 401: the frontend treats any 401 as an expired session and
        # signs the user out, which a mistyped password must not do.
        raise HTTPException(status_code=400, detail="The current password is not correct.")
    if body.new_password == body.current_password:
        raise HTTPException(status_code=400, detail="Choose a password different from the current one.")

    account.hashed_password = get_password_hash(body.new_password)
    account.must_change_password = False
    account.sign_out_everywhere()
    db.commit()
    return {
        "success": True,
        "message": "Password changed. Other sessions have been signed out.",
        "access_token": create_access_token(data={"sub": account.username}),
        "token_type": "bearer",
    }


# -- Personal API keys ---------------------------------------------------------------

@router.get("/credentials")
def list_personal_credentials(current_user: AuthenticatedUser = Depends(get_current_user),
                              db: Session = Depends(get_session)):
    """One's own API keys: which model, the last characters, when last used. Never the key."""
    return {"success": True,
            "credentials": credentials_service.list_credentials(db, username=current_user.username)}


@router.put("/credentials/llm")
def set_personal_llm_key(body: LlmCredentialSet,
                         current_user: AuthenticatedUser = Depends(get_current_user),
                         db: Session = Depends(get_session)):
    """Set one's own LLM key, used ahead of the organisation's and the instance's.

    Not used for work in an organisation that has switched personal keys off.
    """
    row = credentials_service.set_llm_credential(db, body, current_user.username,
                                                 username=current_user.username)
    return {"success": True, "credential": credentials_service.describe(row)}


@router.delete("/credentials/llm")
def delete_personal_llm_key(current_user: AuthenticatedUser = Depends(get_current_user),
                            db: Session = Depends(get_session)):
    if not credentials_service.delete_credential(db, CredentialKind.LLM, username=current_user.username):
        raise HTTPException(status_code=404, detail="You have no personal LLM key.")
    return {"success": True, "message": "Personal LLM key removed."}


@router.get("/llm-usage")
def my_llm_usage(days: int = Query(30, ge=1, le=llm_usage.MAX_DAYS),
                 current_user: AuthenticatedUser = Depends(get_current_user),
                 db: Session = Depends(get_session)):
    """One's own LLM calls over the last `days` days, whichever key paid for them."""
    return {"success": True, "usage": llm_usage.for_account(db, current_user.username, days)}
