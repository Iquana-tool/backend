"""``object_selections``: a data-manager selection saved for the quantification pages.

Revision ID: 0024
Revises: 0023
Create Date: 2026-12-11 10:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '0024'
down_revision: Union[str, Sequence[str], None] = '0023'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'object_selections',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('dataset_id', sa.Integer(), nullable=False),
        sa.Column('created_by', sa.String(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('contour_ids', sa.JSON(), nullable=False),
        sa.Column('image_ids', sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], ondelete='CASCADE',
                                name='object_selections_dataset_id_fkey'),
        sa.ForeignKeyConstraint(['created_by'], ['users.username'], ondelete='SET NULL',
                                onupdate='CASCADE', name='object_selections_created_by_fkey'),
        sa.PrimaryKeyConstraint('id', name='object_selections_pkey'),
    )
    op.create_index('ix_object_selections_dataset_id', 'object_selections', ['dataset_id'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_object_selections_dataset_id', table_name='object_selections')
    op.drop_table('object_selections')
