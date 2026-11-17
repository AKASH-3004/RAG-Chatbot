"""Conversation memory: sessions and their turns.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-17

Two tables, not one: a conversation owns state that outlives any single turn (the rolling summary,
when facts were last extracted), and turns are append-only rows under it.

`user_id` and `facts_at` are written but unread until long-term memory exists. They are here now
because adding a column later costs a second migration, an API change and a backfill, while two
nullable columns cost nothing.
"""
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            session_id          text PRIMARY KEY,
            -- What long-term memory will hang off. Unused by session memory.
            user_id             text,
            -- Turns evicted from the verbatim window, folded into prose
            summary             text,
            -- Monotonic: the next turn's index. Never decreases, so it stays unique after a delete.
            turn_count          int NOT NULL DEFAULT 0,
            -- The conversation this one resumed from, so a follow-up arriving just after the idle
            -- timeout can still resolve instead of answering a dangling reference
            previous_session_id text,
            -- Set when fact extraction has run; NULL means "still owed", which is what the
            -- background sweep claims on
            facts_at            timestamptz,
            -- True when a turn has been evicted but its summary has not been folded in yet.
            -- Summarising is an LLM call, so it happens in a worker, never in a request.
            summary_pending     boolean NOT NULL DEFAULT false,
            created_at          timestamptz NOT NULL DEFAULT now(),
            -- Drives the idle timeout, so it is bumped on every turn
            updated_at          timestamptz NOT NULL DEFAULT now()
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS turns (
            id          bigserial PRIMARY KEY,
            session_id  text NOT NULL REFERENCES conversations(session_id) ON DELETE CASCADE,
            turn_index  int NOT NULL,
            question    text NOT NULL,
            -- The standalone question retrieval actually ran, when it differed. Kept apart from
            -- `question` so a bad rewrite is visible rather than silently replacing the user's words.
            rewritten   text,
            answer      text,
            cited       jsonb,
            route       text,
            created_at  timestamptz NOT NULL DEFAULT now(),
            -- Makes a retried request idempotent instead of appending the same turn twice
            UNIQUE (session_id, turn_index)
        )
    """)
    # Reading a conversation always wants the newest turns of one session
    op.execute("CREATE INDEX IF NOT EXISTS turns_session_idx ON turns (session_id, turn_index DESC)")
    # Partial indexes: both queries only ever look at a small subset of rows
    op.execute("CREATE INDEX IF NOT EXISTS conversations_user_idx "
               "ON conversations (user_id) WHERE user_id IS NOT NULL")
    op.execute("CREATE INDEX IF NOT EXISTS conversations_pending_idx "
               "ON conversations (updated_at) WHERE facts_at IS NULL OR summary_pending")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS turns")          # before conversations: it holds the FK
    op.execute("DROP TABLE IF EXISTS conversations")
