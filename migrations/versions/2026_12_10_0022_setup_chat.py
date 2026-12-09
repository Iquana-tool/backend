"""``setup_chat_messages``: the setup assistant's conversation per dataset.

Revision ID: 0022
Revises: 0021
Create Date: 2026-12-10 09:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '0022'
down_revision: Union[str, Sequence[str], None] = '0021'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'setup_chat_messages',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('dataset_id', sa.Integer(), nullable=False),
        sa.Column('role', sa.String(length=16), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('proposal', sa.JSON(), nullable=True),
        sa.Column('suggestions', sa.JSON(), nullable=True),
        sa.Column('wants_image', sa.Integer(), nullable=False),
        sa.Column('image_ids', sa.JSON(), nullable=True),
        sa.Column('created_by', sa.String(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('llm_call_id', sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], ondelete='CASCADE',
                                name='setup_chat_messages_dataset_id_fkey'),
        sa.ForeignKeyConstraint(['created_by'], ['users.username'], ondelete='SET NULL',
                                onupdate='CASCADE', name='setup_chat_messages_created_by_fkey'),
        sa.ForeignKeyConstraint(['llm_call_id'], ['llm_calls.id'], ondelete='SET NULL',
                                name='setup_chat_messages_llm_call_id_fkey'),
        sa.PrimaryKeyConstraint('id', name='setup_chat_messages_pkey'),
    )
    op.create_index('ix_setup_chat_messages_dataset_id', 'setup_chat_messages', ['dataset_id'])


def downgrade() -> None:
    op.drop_index('ix_setup_chat_messages_dataset_id', table_name='setup_chat_messages')
    op.drop_table('setup_chat_messages')
