"""LLM usage log: ``llm_prompts``, ``llm_calls`` and ``datasets.llm_images_allowed``.

Every call to an LLM provider gets a row in ``llm_calls`` (who, what for, whose key,
tokens, estimated cost). ``llm_prompts`` keeps each version of a system prompt once,
so a call can be traced to the exact prompt it used. ``llm_images_allowed`` is the
per-dataset opt-in for sending images to the provider; off for every dataset.

Revision ID: 0020
Revises: 0019
Create Date: 2026-12-09 12:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '0020'
down_revision: Union[str, Sequence[str], None] = '0019'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'llm_prompts',
        sa.Column('hash', sa.String(length=16), nullable=False),
        sa.Column('name', sa.String(length=64), nullable=False),
        sa.Column('system', sa.Text(), nullable=False),
        sa.Column('response_schema', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint('hash', name='llm_prompts_pkey'),
    )
    op.create_table(
        'llm_calls',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('username', sa.String(), nullable=True),
        sa.Column('dataset_id', sa.Integer(), nullable=True),
        sa.Column('organization_id', sa.Integer(), nullable=True),
        sa.Column('feature', sa.String(length=64), nullable=False),
        sa.Column('key_source', sa.String(length=16), nullable=False),
        sa.Column('credential_id', sa.Integer(), nullable=True),
        sa.Column('model', sa.String(length=200), nullable=False),
        sa.Column('prompt_hash', sa.String(length=16), nullable=True),
        sa.Column('input_tokens', sa.Integer(), nullable=True),
        sa.Column('output_tokens', sa.Integer(), nullable=True),
        sa.Column('cost_usd', sa.Float(), nullable=True),
        sa.Column('image_count', sa.Integer(), nullable=False),
        sa.Column('duration_ms', sa.Integer(), nullable=True),
        sa.Column('succeeded', sa.Boolean(), nullable=False),
        sa.Column('error', sa.String(length=500), nullable=True),
        sa.ForeignKeyConstraint(['username'], ['users.username'], ondelete='SET NULL',
                                onupdate='CASCADE', name='llm_calls_username_fkey'),
        sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], ondelete='SET NULL',
                                name='llm_calls_dataset_id_fkey'),
        sa.ForeignKeyConstraint(['organization_id'], ['organizations.id'], ondelete='SET NULL',
                                name='llm_calls_organization_id_fkey'),
        sa.ForeignKeyConstraint(['credential_id'], ['credentials.id'], ondelete='SET NULL',
                                name='llm_calls_credential_id_fkey'),
        sa.ForeignKeyConstraint(['prompt_hash'], ['llm_prompts.hash'], ondelete='SET NULL',
                                name='llm_calls_prompt_hash_fkey'),
        sa.PrimaryKeyConstraint('id', name='llm_calls_pkey'),
    )
    op.create_index('ix_llm_calls_created_at', 'llm_calls', ['created_at'])
    op.create_index('ix_llm_calls_username_created_at', 'llm_calls', ['username', 'created_at'])
    op.create_index('ix_llm_calls_organization_id_created_at', 'llm_calls',
                    ['organization_id', 'created_at'])
    op.add_column('datasets', sa.Column('llm_images_allowed', sa.Boolean(), nullable=False,
                                        server_default=sa.false()))


def downgrade() -> None:
    op.drop_column('datasets', 'llm_images_allowed')
    op.drop_index('ix_llm_calls_organization_id_created_at', table_name='llm_calls')
    op.drop_index('ix_llm_calls_username_created_at', table_name='llm_calls')
    op.drop_index('ix_llm_calls_created_at', table_name='llm_calls')
    op.drop_table('llm_calls')
    op.drop_table('llm_prompts')
