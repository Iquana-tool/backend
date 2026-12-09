"""Summaries of the ``llm_calls`` log: how many calls, tokens and dollars, and for what.

Each reader sees the calls that its own money paid for:

* an account sees every call it made, whichever key paid;
* an organisation's admins see the calls paid with the organisation's key, per member;
* the instance's admins see the calls paid with the instance's key, per account.

So nobody sees what someone else did with their personal key.
"""
from __future__ import annotations

from datetime import timedelta

from sqlalchemy import and_, case, func, or_
from sqlalchemy.orm import Session

from app.database.llm_calls import LlmCalls
from app.database.users import utc_now
from app.services.credentials import SOURCE_INSTANCE, SOURCE_ORGANIZATION

MAX_DAYS = 365


def _aggregates():
    return (
        func.count(LlmCalls.id).label("calls"),
        func.sum(case((LlmCalls.succeeded.is_(False), 1), else_=0)).label("failed"),
        func.sum(LlmCalls.input_tokens).label("input_tokens"),
        func.sum(LlmCalls.output_tokens).label("output_tokens"),
        func.sum(LlmCalls.cost_usd).label("cost_usd"),
        # Calls with tokens but no price: the cost total leaves them out.
        func.sum(case((and_(LlmCalls.cost_usd.is_(None),
                            or_(LlmCalls.input_tokens.isnot(None), LlmCalls.output_tokens.isnot(None))), 1),
                      else_=0)).label("unpriced"),
    )


def _row(row) -> dict:
    return {
        "calls": row.calls or 0,
        "failed": int(row.failed or 0),
        "input_tokens": int(row.input_tokens or 0),
        "output_tokens": int(row.output_tokens or 0),
        "cost_usd": round(float(row.cost_usd or 0.0), 6),
        "unpriced_calls": int(row.unpriced or 0),
    }


def summarize(db: Session, *, days: int = 30, username: str | None = None,
              organization_id: int | None = None, key_source: str | None = None,
              per_user: bool = False) -> dict:
    """Totals over the last `days` days, split by feature, by model and (optionally) by account."""
    since = utc_now() - timedelta(days=days)
    filters = [LlmCalls.created_at >= since]
    if username is not None:
        filters.append(LlmCalls.username == username)
    if organization_id is not None:
        filters.append(LlmCalls.organization_id == organization_id)
    if key_source is not None:
        filters.append(LlmCalls.key_source == key_source)

    def grouped(column) -> list[dict]:
        rows = (db.query(column.label("key"), *_aggregates()).filter(*filters)
                .group_by(column).order_by(func.count(LlmCalls.id).desc()).all())
        return [{"key": row.key, **_row(row)} for row in rows]

    result = {
        "days": days,
        "since": since.isoformat(),
        "totals": _row(db.query(*_aggregates()).filter(*filters).one()),
        "by_feature": grouped(LlmCalls.feature),
        "by_model": grouped(LlmCalls.model),
        "by_key_source": grouped(LlmCalls.key_source),
    }
    if per_user:
        result["by_user"] = grouped(LlmCalls.username)
    return result


def for_account(db: Session, username: str, days: int = 30) -> dict:
    return summarize(db, days=days, username=username)


def for_organization(db: Session, organization_id: int, days: int = 30) -> dict:
    return summarize(db, days=days, organization_id=organization_id,
                     key_source=SOURCE_ORGANIZATION, per_user=True)


def for_instance(db: Session, days: int = 30) -> dict:
    return summarize(db, days=days, key_source=SOURCE_INSTANCE, per_user=True)
