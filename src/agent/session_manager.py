import functools
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)

SESSION_TIMEOUT_HOURS = 2
MAX_HISTORY = 10
MAX_SHORT_MEMORY = 12
MAX_LONG_MEMORY = 100


@dataclass
class ConversationTurn:
    question: str
    answer: str
    question_type: str
    is_error: bool = False
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class SessionState:
    session_id: str
    company_name: Optional[str] = None
    employee_code: Optional[str] = None
    role: Optional[str] = None
    last_successful_sql: Optional[str] = None
    conversation_history: list[ConversationTurn] = field(default_factory=list)
    short_term_memory: list[dict] = field(default_factory=list)
    long_term_memory: list[dict] = field(default_factory=list)
    scoped_df: Optional[Any] = None
    scoped_metadata: Optional[dict[str, Any]] = None
    scoped_company: Optional[str] = None
    scoped_employee_code: Optional[str] = None
    scoped_role: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_active: datetime = field(default_factory=datetime.utcnow)

    def is_expired(self) -> bool:
        return datetime.utcnow() > self.last_active + timedelta(hours=SESSION_TIMEOUT_HOURS)

    def touch(self) -> None:
        self.last_active = datetime.utcnow()

    def add_turn(
        self,
        question: str,
        answer: str,
        question_type: str,
        is_error: bool = False,
    ) -> None:
        turn = ConversationTurn(
            question=question,
            answer=answer,
            question_type=question_type,
            is_error=is_error,
        )
        self.conversation_history.append(turn)
        if len(self.conversation_history) > MAX_HISTORY:
            self.conversation_history = self.conversation_history[-MAX_HISTORY:]

        self.short_term_memory.append({"role": "user", "content": question, "question_type": question_type})
        self.short_term_memory.append({"role": "assistant", "content": answer, "question_type": question_type})
        if len(self.short_term_memory) > MAX_SHORT_MEMORY:
            self.short_term_memory = self.short_term_memory[-MAX_SHORT_MEMORY:]

        self.long_term_memory.append(
            {
                "question": question,
                "answer": answer,
                "question_type": question_type,
                "timestamp": turn.timestamp.isoformat(),
            }
        )
        if len(self.long_term_memory) > MAX_LONG_MEMORY:
            self.long_term_memory = self.long_term_memory[-MAX_LONG_MEMORY:]

    def get_history_dicts(self) -> list[dict]:
        return [
            {
                "question": t.question,
                "answer": t.answer,
                "question_type": t.question_type,
                "is_error": t.is_error,
            }
            for t in self.conversation_history
        ]

    def get_successful_history_dicts(self) -> list[dict]:
        return [
            {
                "question": t.question,
                "answer": t.answer,
                "question_type": t.question_type,
            }
            for t in self.conversation_history
            if not t.is_error
        ]

    def set_last_sql(self, sql: str) -> None:
        self.last_successful_sql = sql

    def set_identity(self, employee_code: str, role: str) -> None:
        self.employee_code = employee_code
        self.role = role

    def set_scoped_dataset(
        self,
        company: str,
        role: str,
        employee_code: str,
        df: Any,
        metadata: dict[str, Any],
    ) -> None:
        self.scoped_company = company
        self.scoped_role = role
        self.scoped_employee_code = employee_code
        self.scoped_df = df
        self.scoped_metadata = metadata

    def get_scoped_dataset(
        self,
        company: str,
        role: str,
        employee_code: str,
    ) -> Optional[tuple[Any, dict[str, Any]]]:
        if (
            self.scoped_df is not None
            and self.scoped_metadata is not None
            and self.scoped_company == company
            and self.scoped_role == role
            and self.scoped_employee_code == employee_code
        ):
            return self.scoped_df, self.scoped_metadata
        return None

    def clear_scoped_dataset(self) -> None:
        self.scoped_df = None
        self.scoped_metadata = None
        self.scoped_company = None
        self.scoped_employee_code = None
        self.scoped_role = None

    def switch_company(self, new_company: str) -> None:
        old = self.company_name
        self.company_name = new_company
        self.conversation_history = []
        self.short_term_memory = []
        self.long_term_memory = []
        self.last_successful_sql = None
        self.clear_scoped_dataset()
        logger.info(
            "session_company_switch",
            session=self.session_id,
            from_company=old,
            to_company=new_company,
        )


class SessionManager:
    """In-memory session store with TTL expiry."""

    def __init__(self):
        self._sessions: dict[str, SessionState] = {}

    def get_or_create(self, session_id: str) -> SessionState:
        session = self._sessions.get(session_id)
        if session is None or session.is_expired():
            if session and session.is_expired():
                logger.info("session_expired", session_id=session_id)
            session = SessionState(session_id=session_id)
            self._sessions[session_id] = session
            logger.info("session_created", session_id=session_id)
        session.touch()
        return session

    def reset(self, session_id: str) -> None:
        if session_id in self._sessions:
            del self._sessions[session_id]
        logger.info("session_reset", session_id=session_id)

    def active_count(self) -> int:
        return sum(1 for s in self._sessions.values() if not s.is_expired())


@functools.cache
def get_session_manager() -> SessionManager:
    return SessionManager()
