"""Platform administration: accounts, and the instance's own configuration.

Everything here is gated on a global permission rather than a dataset one, so an
admin can act without being a member of the dataset in question.

Two jobs live side by side under this prefix because one page presents them:
administering *people* (``user.manage``) and administering the *deployment*
(``system.manage_settings``). They answer to separate permissions so the split
survives a future role that only does one of them.
"""
from logging import getLogger

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_session
from app.database.dataset_members import DatasetMembers
from app.database.users import Users
from app.schemas.account_invites import AccountInviteCreate
from app.schemas.auth_user import AuthenticatedUser
from app.schemas.permissions import GlobalRole, Permission
from app.schemas.review import AdminUserCreate, GlobalRoleUpdate, SettingsUpdate
from app.services import llm_usage
from app.services import settings as settings_service
from app.services.ai_services import ai_config
from app.services.auth import get_password_hash
from app.services.database_access import account_invites as invites_db
from app.services.database_access.organizations import join_default_organization
from app.services.permissions import ensure_global_permission, require_global

router = APIRouter(prefix="/admin", tags=["admin"])
logger = getLogger(__name__)


def _account_summary(account: Users, dataset_count: int) -> dict:
    """One row of the admin's account list."""
    return {
        "username": account.username,
        "display_name": account.display_name,
        "email": account.email,
        "global_role": account.global_role,
        "is_active": bool(account.is_active),
        "must_change_password": bool(account.must_change_password),
        "created_at": account.created_at.isoformat() if account.created_at else None,
        "last_login_at": account.last_login_at.isoformat() if account.last_login_at else None,
        "dataset_count": dataset_count,
    }


@router.get("/users")
async def list_users(
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.USER_MANAGE)),
):
    """List every account with its global role and dataset count."""
    users = db.query(Users).order_by(Users.username).all()
    # One grouped query rather than an N+1 walk over each account's memberships.
    counts = dict(
        db.query(DatasetMembers.username, func.count(DatasetMembers.dataset_id))
        .group_by(DatasetMembers.username)
        .all()
    )

    return {
        "success": True,
        "users": [_account_summary(account, counts.get(account.username, 0)) for account in users],
    }


@router.post("/users", status_code=status.HTTP_201_CREATED)
async def create_user(
        body: AdminUserCreate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.USER_MANAGE)),
):
    """Create an account outright, with a password the admin chooses.

    The other way in is a registration link (``POST /admin/account-invites``), with which
    the person picks their own. There is no open self-registration; the first admin is
    created by the installer (`scripts/create_admin.py`).

    The password is chosen by the admin and passed on out of band, so the account
    is flagged ``must_change_password`` until its holder picks their own.
    """
    if body.global_role is not GlobalRole.MEMBER:
        # Handing out a non-default role at creation is the same act as changing
        # one afterwards, so it answers to the same permission.
        ensure_global_permission(user, Permission.USER_SET_GLOBAL_ROLE)

    account = Users(
        username=body.username,
        hashed_password=get_password_hash(body.password),
        global_role=body.global_role.value,
        is_active=body.is_active,
        display_name=body.display_name,
        email=body.email,
        must_change_password=True,
    )
    db.add(account)
    try:
        join_default_organization(account.username, db)
        db.commit()
    except IntegrityError:
        # Checked by letting the unique constraints answer rather than by a prior
        # SELECT, which two concurrent creates could both pass.
        db.rollback()
        taken = ("Email address" if body.email and db.query(Users).filter_by(email=body.email).first()
                 else "Username")
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail=f"{taken} already exists.")

    logger.info("Account %r created by %r as a platform %s.",
                account.username, user.username, account.global_role)
    return {
        "success": True,
        "message": f"Account {account.username} created.",
        "user": _account_summary(account, 0),
    }


@router.post("/account-invites", status_code=status.HTTP_201_CREATED)
async def create_account_invite(
        body: AccountInviteCreate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.USER_MANAGE)),
):
    """Mint a registration link: whoever follows it may create their own account.

    The raw token is returned here once and only its hash is stored, so the link must be
    copied now. The account it creates is a plain member in no dataset.
    """
    invite, token = invites_db.create(body, user.username, db)
    logger.info("Registration link %s created by %r.", invite.id, user.username)
    return {
        "success": True,
        "message": "Registration link created. Copy it now; it cannot be shown again.",
        "invite": invites_db.to_read(invite).model_dump(mode="json"),
        "token": token,
        "invite_path": f"/join/{token}",
    }


@router.get("/account-invites")
async def list_account_invites(
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.USER_MANAGE)),
):
    """Registration links that can still be used (metadata only, never the tokens)."""
    return {"success": True,
            "invites": [read.model_dump(mode="json") for read in invites_db.list_active(db)]}


@router.delete("/account-invites/{invite_id}")
async def revoke_account_invite(
        invite_id: int,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.USER_MANAGE)),
):
    """Revoke a registration link; accounts already created with it are unaffected."""
    invites_db.revoke(invite_id, db)
    return {"success": True, "message": "Registration link revoked."}


@router.patch("/users/{username}/global_role")
async def set_global_role(
        username: str,
        body: GlobalRoleUpdate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.USER_SET_GLOBAL_ROLE)),
):
    """Change an account's platform-level role."""
    account = db.query(Users).filter_by(username=username).first()
    if account is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    if account.username == user.username and body.global_role is not GlobalRole.ADMIN:
        # Otherwise the last admin can lock themselves — and possibly everyone — out.
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="You cannot remove your own admin role.")

    account.global_role = body.global_role.value
    db.commit()
    return {
        "success": True,
        "message": f"{username} is now a platform {body.global_role.value}.",
    }


@router.patch("/users/{username}/active")
async def set_user_active(
        username: str,
        is_active: bool,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.USER_MANAGE)),
):
    """Enable or disable an account.

    Deactivation is preferred over deletion: it revokes access immediately while
    leaving the annotations and review history the account produced intact.
    """
    account = db.query(Users).filter_by(username=username).first()
    if account is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    if account.username == user.username and not is_active:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="You cannot deactivate your own account.")

    account.is_active = is_active
    if not is_active:
        # Otherwise reactivating the account would bring every session it had back
        # to life, including one on a machine it should never have been left on.
        account.sign_out_everywhere()
    db.commit()
    return {
        "success": True,
        "message": f"{username} is now {'active' if is_active else 'deactivated'}.",
    }


# -- Instance configuration ---------------------------------------------------
#
# Separate permission from the account endpoints above: reading a credential's
# existence and rotating it is a different job from deciding who has an account.


def _ai_service_values(specs, db: Session) -> dict[str, str | None]:
    """The AI-service-scoped settings among ``specs``, keyed by their env var."""
    keys = [spec.key for spec in specs if spec.scope == settings_service.SCOPE_AI_SERVICE]
    if not keys:
        return {}
    resolved = settings_service.get_many(*keys, db=db)
    return {settings_service.BY_KEY[key].env_var: resolved[key] for key in keys}


@router.get("/llm-usage")
def instance_llm_usage(
        days: int = Query(30, ge=1, le=llm_usage.MAX_DAYS),
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.SYSTEM_MANAGE_SETTINGS)),
):
    """The calls paid with the instance's key, per account. Personal and organisation keys are not shown."""
    return {"success": True, "usage": llm_usage.for_instance(db, days)}


@router.get("/settings")
async def read_settings(
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.SYSTEM_MANAGE_SETTINGS)),
):
    """Describe every editable setting, plus the AI service's live state.

    Secret values are never returned -- only whether they are set and their last
    four characters, which distinguishes two keys without handing either back.
    """
    return {
        "success": True,
        "groups": [
            {"key": key, "label": label, "description": description}
            for key, label, description in settings_service.GROUPS
        ],
        "settings": settings_service.describe(db),
        # Lets the page show that the AI service is holding a different token
        # from the one stored here, instead of leaving a failed push invisible.
        "ai_service": await ai_config.read_config(),
    }


@router.patch("/settings")
async def update_settings(
        body: SettingsUpdate,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.SYSTEM_MANAGE_SETTINGS)),
):
    """Store overrides for the given settings and push the ones another service owns."""
    try:
        changed = settings_service.apply(db, body.values, user.username)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Unknown setting: {exc.args[0]}")
    db.commit()

    # Pushed after the commit, not before: the database is the record of what the
    # operator asked for, and a service that was down when they asked still has
    # to be able to catch up later from what is stored.
    push = None
    remote = _ai_service_values(changed, db)
    if remote:
        push = await ai_config.push_config(remote)

    return {
        "success": True,
        "message": f"{len(changed)} setting{'' if len(changed) == 1 else 's'} updated.",
        "settings": settings_service.describe(db),
        "push": push,
        "ai_service": await ai_config.read_config(),
    }


@router.delete("/settings/{key}")
async def clear_setting(
        key: str,
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.SYSTEM_MANAGE_SETTINGS)),
):
    """Drop one override, falling back to the deployment's own configuration."""
    if key not in settings_service.BY_KEY:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Unknown setting: {key}")

    spec = settings_service.clear(db, key, user.username)
    db.commit()

    push = None
    remote = _ai_service_values([spec], db)
    if remote:
        push = await ai_config.push_config(remote)

    return {
        "success": True,
        "message": f"{spec.label} reset to the value configured for this deployment.",
        "settings": settings_service.describe(db),
        "push": push,
        "ai_service": await ai_config.read_config(),
    }


@router.post("/settings/push")
async def push_settings(
        db: Session = Depends(get_session),
        user: AuthenticatedUser = Depends(require_global(Permission.SYSTEM_MANAGE_SETTINGS)),
):
    """Re-send the AI-service-scoped settings.

    The AI service holds its configuration in memory, so restarting it drops
    whatever was pushed. This is how an operator puts it back without editing a
    second ``.env`` -- and it is why the settings page shows the far side's live
    state rather than assuming the last push still holds.
    """
    result = await ai_config.push_config(_ai_service_values(settings_service.SETTINGS, db))
    return {
        "success": bool(result["pushed"]),
        "message": ("Sent to the AI service."
                    if result["pushed"]
                    else f"Could not reach the AI service: {result['error']}"),
        "push": result,
        "ai_service": await ai_config.read_config(),
    }
