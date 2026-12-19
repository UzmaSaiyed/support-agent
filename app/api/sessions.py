"""Short-lived chat sessions in Redis: session_id -> thread_id (+ customer_email).

Why two ids?
- session_id: what the BROWSER holds. Short-lived; Redis forgets it SESSION_TTL_SECONDS after
  the customer's last message (each message resets the timer: a "sliding" TTL).
- thread_id: OUR internal id of the conversation in Postgres (LangGraph checkpointer).
  The browser never chooses it, so a customer can't open someone else's conversation by
  guessing or editing a thread_id.
When a session expires, the next message gets a NEW thread_id = a fresh conversation. The old
one stays in Postgres (staff can still read it; a paused refund can still be decided).

Redis is a good fit because this data SHOULD disappear on its own: TTL is built in, and every
message touches it, so it must be fast. Long-term data stays in Postgres.

Keys (all expire by themselves, nothing to clean up):
    session:{id}         hash {thread_id, customer_email}       TTL = session_ttl
    rate:{id}:{minute}   counter of messages in that minute     TTL = 60 s
    rate_ip:{ip}:{minute} counter of messages from one IP        TTL = 60 s (Step 13)
    lock:{id}            "a message of this session is running"  TTL = 120 s (safety)
"""
import time
import uuid

import redis
from redis.lock import Lock


class SessionStore:
    def __init__(
        self,
        client: redis.Redis,
        ttl_seconds: int,
        rate_limit_per_minute: int,
        ip_rate_limit_per_minute: int = 30,
    ):
        self.r = client
        self.ttl = ttl_seconds
        self.rate_limit = rate_limit_per_minute
        self.ip_rate_limit = ip_rate_limit_per_minute

    @staticmethod
    def _key(session_id: str) -> str:
        return f"session:{session_id}"

    def get_or_create(self, session_id: str) -> str:
        """The session's thread_id; creates the session if it doesn't exist (or expired).

        HSETNX = "set only if the field doesn't exist yet". If two requests of a brand-new
        session arrive at once, only the first one's thread_id is stored and both read it back,
        so they can't end up in two different conversations.
        """
        key = self._key(session_id)
        self.r.hsetnx(key, "thread_id", f"web-{uuid.uuid4().hex}")
        # pipeline = send both commands in one round trip.
        pipe = self.r.pipeline()
        pipe.hget(key, "thread_id")
        pipe.expire(key, self.ttl)  # sliding TTL: every message resets the 30 minutes
        thread_id, _ = pipe.execute()
        return thread_id

    def get(self, session_id: str) -> dict | None:
        """The session's data, or None if it doesn't exist / expired. Also refreshes the TTL
        (a customer whose chat window polls for a refund decision is still active)."""
        key = self._key(session_id)
        data = self.r.hgetall(key)
        if not data:
            return None
        self.r.expire(key, self.ttl)
        return data

    def set_email(self, session_id: str, email: str | None) -> None:
        if email:
            self.r.hset(self._key(session_id), "customer_email", email)

    def ttl_left(self, session_id: str) -> int:
        """Seconds until the session expires (-2 = it doesn't exist). For tests/debugging."""
        return self.r.ttl(self._key(session_id))

    def _count_this_minute(self, key_prefix: str) -> int:
        """Add 1 to this clock minute's counter for key_prefix and return the new count.

        Fixed window: one counter per (key, clock minute). INCR is atomic, so two parallel
        requests can't both read "19" and both get through. The counter expires on its own.
        Trade-off: up to 2x the limit can slip through around a minute boundary
        (20 at 12:00:59 + 20 at 12:01:00); fine for spam protection.
        """
        key = f"{key_prefix}:{int(time.time() // 60)}"
        pipe = self.r.pipeline()
        pipe.incr(key)
        pipe.expire(key, 60)
        count, _ = pipe.execute()
        return count

    def hit_rate_limit(self, session_id: str) -> bool:
        """Count this message; True if the session sent more than the limit this minute."""
        return self._count_this_minute(f"rate:{session_id}") > self.rate_limit

    def hit_ip_rate_limit(self, ip: str) -> bool:
        """Count this message; True if this IP sent more than its limit this minute.

        Step 13: the per-session limit alone is easy to dodge on a public server: a script just
        leaves out session_id and gets a brand-new session (and a fresh limit) every time. The
        IP is set by the network, not by the request body, so it's harder to change. Each
        message can cost an LLM call, so this protects our Gemini quota/bill.
        Limitation: people behind one office/college NAT share an IP, hence a higher limit.
        """
        return self._count_this_minute(f"rate_ip:{ip}") > self.ip_rate_limit

    def lock(self, session_id: str) -> Lock:
        """One message at a time per session.

        Two messages of the same conversation running at once would both load the same
        checkpoint and the second save would win, losing a turn. redis-py's Lock stores a
        random token and only deletes the key if the token is still OURS (a small Lua script),
        so a slow request can't release a lock that a newer request owns. timeout=120 frees
        the lock even if the process crashes mid-request.
        """
        return self.r.lock(f"lock:{session_id}", timeout=120, blocking=False)
