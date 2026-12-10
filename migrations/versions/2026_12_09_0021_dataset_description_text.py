"""``datasets.description`` becomes TEXT.

The description now says what the data is, where it comes from and what the dataset is
for, and the annotation-plan assistant reads it. 255 characters is too short for that;
the API caps it at 4000 (``app.database.datasets.MAX_DESCRIPTION``).

Revision ID: 0021
Revises: 0020
Create Date: 2026-12-09 15:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '0021'
down_revision: Union[str, Sequence[str], None] = '0020'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column('datasets', 'description', type_=sa.Text(),
                    existing_type=sa.String(length=255), existing_nullable=True)


def downgrade() -> None:
    # Longer descriptions are cut to fit, rather than failing the downgrade.
    op.execute("UPDATE datasets SET description = LEFT(description, 255) WHERE LENGTH(description) > 255")
    op.alter_column('datasets', 'description', type_=sa.String(length=255),
                    existing_type=sa.Text(), existing_nullable=True)
