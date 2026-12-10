"""Relationships become hyperedges: ``relationships`` + ``relationship_members``.

Until now a relationship was one row with a ``subject_id`` and an ``object_id``
(``object_relationships``). A relationship is now a row of its own plus one member row per
object taking part. An edge is two members with the roles ``subject`` and ``object``; a
group (an undirected hyperedge, e.g. "the same colony" on five images) is two or more
members without a role.

Every existing edge moves over under its own id, so the undo history, which stores edge
ids, still finds it.

Revision ID: 0023
Revises: 0022
Create Date: 2026-12-11 09:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '0023'
down_revision: Union[str, Sequence[str], None] = '0022'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _reset_sequence(table: str) -> None:
    """Ids were copied in, so the id sequence has to continue after the largest one."""
    if op.get_bind().dialect.name == 'postgresql':
        op.execute(f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                   f"COALESCE((SELECT MAX(id) FROM {table}), 0) + 1, false)")


def upgrade() -> None:
    op.create_table(
        'relationships',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('dataset_id', sa.Integer(), nullable=False),
        sa.Column('type_id', sa.Integer(), nullable=False),
        sa.Column('source', sa.String(length=16), nullable=False),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('model_key', sa.String(length=255), nullable=True),
        sa.Column('confidence', sa.Float(), nullable=True),
        sa.Column('author_username', sa.String(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], ondelete='CASCADE',
                                name='relationships_dataset_id_fkey'),
        sa.ForeignKeyConstraint(['type_id'], ['relationship_types.id'], ondelete='CASCADE',
                                name='relationships_type_id_fkey'),
        sa.ForeignKeyConstraint(['author_username'], ['users.username'], ondelete='SET NULL',
                                onupdate='CASCADE', name='relationships_author_username_fkey'),
        sa.PrimaryKeyConstraint('id', name='relationships_pkey'),
    )
    op.create_index('ix_relationships_dataset_id', 'relationships', ['dataset_id'], unique=False)
    op.create_index('ix_relationships_type_id', 'relationships', ['type_id'], unique=False)
    op.create_table(
        'relationship_members',
        sa.Column('relationship_id', sa.Integer(), nullable=False),
        sa.Column('contour_id', sa.Integer(), nullable=False),
        sa.Column('role', sa.String(length=16), nullable=True),
        sa.ForeignKeyConstraint(['relationship_id'], ['relationships.id'], ondelete='CASCADE',
                                name='relationship_members_relationship_id_fkey'),
        sa.ForeignKeyConstraint(['contour_id'], ['contours.id'], ondelete='CASCADE',
                                name='relationship_members_contour_id_fkey'),
        sa.PrimaryKeyConstraint('relationship_id', 'contour_id', name='relationship_members_pkey'),
    )
    op.create_index('ix_relationship_members_contour_id', 'relationship_members', ['contour_id'],
                    unique=False)

    op.execute(
        "INSERT INTO relationships (id, dataset_id, type_id, source, status, model_key, confidence, "
        "author_username, created_at) "
        "SELECT id, dataset_id, type_id, source, status, model_key, confidence, author_username, "
        "created_at FROM object_relationships"
    )
    op.execute("INSERT INTO relationship_members (relationship_id, contour_id, role) "
               "SELECT id, subject_id, 'subject' FROM object_relationships")
    op.execute("INSERT INTO relationship_members (relationship_id, contour_id, role) "
               "SELECT id, object_id, 'object' FROM object_relationships")
    _reset_sequence('relationships')
    op.drop_table('object_relationships')


def downgrade() -> None:
    """Back to edges. Groups (members without roles) have no edge form and are lost."""
    op.create_table(
        'object_relationships',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('dataset_id', sa.Integer(), nullable=False),
        sa.Column('type_id', sa.Integer(), nullable=False),
        sa.Column('subject_id', sa.Integer(), nullable=False),
        sa.Column('object_id', sa.Integer(), nullable=False),
        sa.Column('source', sa.String(length=16), nullable=False),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('model_key', sa.String(length=255), nullable=True),
        sa.Column('confidence', sa.Float(), nullable=True),
        sa.Column('author_username', sa.String(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.CheckConstraint('subject_id <> object_id', name='ck_object_relationships_no_self_loop'),
        sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], name='object_relationships_dataset_id_fkey', ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['type_id'], ['relationship_types.id'], name='object_relationships_type_id_fkey', ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['subject_id'], ['contours.id'], name='object_relationships_subject_id_fkey', ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['object_id'], ['contours.id'], name='object_relationships_object_id_fkey', ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['author_username'], ['users.username'], ondelete='SET NULL',
                                onupdate='CASCADE', name='object_relationships_author_username_fkey'),
        sa.PrimaryKeyConstraint('id', name='object_relationships_pkey'),
        sa.UniqueConstraint('type_id', 'subject_id', 'object_id', name='uq_object_relationships_edge'),
    )
    op.create_index('ix_object_relationships_dataset_id', 'object_relationships', ['dataset_id'], unique=False)
    op.create_index('ix_object_relationships_type_id', 'object_relationships', ['type_id'], unique=False)
    op.create_index('ix_object_relationships_subject_id', 'object_relationships', ['subject_id'], unique=False)
    op.create_index('ix_object_relationships_object_id', 'object_relationships', ['object_id'], unique=False)
    op.execute(
        "INSERT INTO object_relationships (id, dataset_id, type_id, subject_id, object_id, source, "
        "status, model_key, confidence, author_username, created_at) "
        "SELECT r.id, r.dataset_id, r.type_id, s.contour_id, o.contour_id, r.source, r.status, "
        "r.model_key, r.confidence, r.author_username, r.created_at "
        "FROM relationships r "
        "JOIN relationship_members s ON s.relationship_id = r.id AND s.role = 'subject' "
        "JOIN relationship_members o ON o.relationship_id = r.id AND o.role = 'object'"
    )
    _reset_sequence('object_relationships')
    op.drop_table('relationship_members')
    op.drop_table('relationships')
