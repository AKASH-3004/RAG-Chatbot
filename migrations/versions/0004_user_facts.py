"""Durable facts about a user, the semantic tier of memory.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-04

The third tier. `conversations`/`turns` (0003) are scoped to a session and expire with it; a fact
is scoped to a **user** and lives until something contradicts it. Different scope, different
lifetime, so a different table rather than more columns on `conversations`.

**Validity windows, not deletes.** "I'm in Delhi", then later "I moved to Pune": the first row gets
`valid_to` set, it is not removed. This is the documented weakness of add-only stores — without a
window, contradicting facts accumulate and the newest does not reliably win. It also keeps the
history auditable, which a delete destroys.

**Provenance is not optional.** `session_id` and `turn_index` record which turn produced a fact, so
"how do you know that?" is answerable and a deletion request is meaningful. The FK is deliberately
`ON DELETE SET NULL`: erasing a conversation must not erase what was learned from it, because a
fact's lifetime is the user's, not the session's.
"""
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS user_facts (
            id          bigserial PRIMARY KEY,
            user_id     text NOT NULL,
            fact        text NOT NULL,
            -- 'preference' (how they want answers) | 'context' (what they are working on)
            -- | 'correction' (something they told us was wrong). Kind drives how the preamble
            -- phrases a fact, so it is stored rather than re-derived.
            kind        text NOT NULL,
            -- Provenance. SET NULL, not CASCADE: deleting a conversation must not delete the fact
            -- it taught us, or a user who clears their history silently loses their preferences.
            session_id  text REFERENCES conversations(session_id) ON DELETE SET NULL,
            turn_index  int,
            valid_from  timestamptz NOT NULL DEFAULT now(),
            -- NULL = currently true. Set, not deleted, when a later fact contradicts this one.
            valid_to    timestamptz,
            -- Re-running extraction over the same conversation must update, not duplicate. Scoped
            -- by valid_from so the same fact may legitimately recur after being superseded —
            -- "I'm in Delhi" is true again if they move back.
            UNIQUE (user_id, fact, valid_from)
        )
    """)
    # Every read is "the live facts for one user", which is a small subset of the table: a partial
    # index keeps it that size instead of the whole history's.
    op.execute("CREATE INDEX IF NOT EXISTS user_facts_live_idx "
               "ON user_facts (user_id, valid_from DESC) WHERE valid_to IS NULL")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS user_facts")
