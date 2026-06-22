from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
from enum import Enum
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))
from config import config


class SessionType(Enum):
    NORMAL = "普通场"
    PREMIERE = "首映场"
    MIDNIGHT = "零点场"
    ADVANCE = "点映场"
    IMAX = "IMAX场"
    DOLBY = "杜比影院"
    CINITY = "CINITY"


class TimeSlot(Enum):
    MORNING = ("早场", (8, 12))
    AFTERNOON = ("午场", (12, 18))
    EVENING = ("黄金场", (18, 22))
    LATE_NIGHT = ("晚场", (22, 24))
    OVERNIGHT = ("零点场", (0, 2))

    @property
    def label(self) -> str:
        return self.value[0]

    @property
    def hour_range(self) -> tuple:
        return self.value[1]

    @classmethod
    def from_hour(cls, hour: int) -> "TimeSlot":
        for slot in cls:
            start, end = slot.hour_range
            if start <= hour < end:
                return slot
        return cls.AFTERNOON

    @classmethod
    def is_golden_hour(cls, hour: int) -> bool:
        return 18 <= hour < 22


@dataclass
class Hall:
    hall_id: str
    hall_name: str
    hall_type: str
    total_seats: int
    cinema_id: str
    is_vip: bool = False
    is_imax: bool = False
    is_dolby: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hall_id": self.hall_id,
            "hall_name": self.hall_name,
            "hall_type": self.hall_type,
            "total_seats": self.total_seats,
            "cinema_id": self.cinema_id,
            "is_vip": self.is_vip,
            "is_imax": self.is_imax,
            "is_dolby": self.is_dolby
        }


@dataclass
class Cinema:
    cinema_id: str
    cinema_name: str
    cinema_chain: str
    city: str
    halls: List[Hall] = field(default_factory=list)
    address: Optional[str] = None

    @property
    def total_halls(self) -> int:
        return len(self.halls)

    @property
    def total_seats(self) -> int:
        return sum(h.total_seats for h in self.halls)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cinema_id": self.cinema_id,
            "cinema_name": self.cinema_name,
            "cinema_chain": self.cinema_chain,
            "city": self.city,
            "total_halls": self.total_halls,
            "total_seats": self.total_seats,
            "address": self.address
        }


@dataclass
class MovieSession:
    session_id: str
    movie_name: str
    movie_id: str
    cinema_id: str
    hall_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_minutes: int = 120
    ticket_price: float = 35.0
    attendance_count: int = 0
    total_seats: int = 100
    session_type: str = "普通场"
    is_key_session: bool = False

    def __post_init__(self):
        if self.end_time is None and self.duration_minutes:
            self.end_time = self.start_time + timedelta(minutes=self.duration_minutes)
        if self.session_type in ["零点场", "首映场", "点映场", "IMAX场", "杜比影院", "CINITY"]:
            self.is_key_session = True

    @property
    def hour(self) -> int:
        return self.start_time.hour

    @property
    def date(self) -> datetime.date:
        return self.start_time.date()

    @property
    def time_slot(self) -> TimeSlot:
        return TimeSlot.from_hour(self.hour)

    @property
    def is_golden_hour(self) -> bool:
        return TimeSlot.is_golden_hour(self.hour)

    @property
    def occupancy_rate(self) -> float:
        if self.total_seats <= 0:
            return 0.0
        return self.attendance_count / self.total_seats

    @property
    def box_office(self) -> float:
        return self.attendance_count * self.ticket_price

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "movie_name": self.movie_name,
            "movie_id": self.movie_id,
            "cinema_id": self.cinema_id,
            "hall_id": self.hall_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_minutes": self.duration_minutes,
            "ticket_price": self.ticket_price,
            "attendance_count": self.attendance_count,
            "total_seats": self.total_seats,
            "session_type": self.session_type,
            "is_key_session": self.is_key_session,
            "hour": self.hour,
            "date": self.date,
            "time_slot": self.time_slot.label,
            "is_golden_hour": self.is_golden_hour,
            "occupancy_rate": round(self.occupancy_rate, 4),
            "box_office": round(self.box_office, 2)
        }


class ScheduleModel:
    def __init__(self):
        self.cinemas: Dict[str, Cinema] = {}
        self.sessions: List[MovieSession] = []

    def add_cinema(self, cinema: Cinema) -> None:
        self.cinemas[cinema.cinema_id] = cinema

    def add_session(self, session: MovieSession) -> None:
        self.sessions.append(session)

    def add_sessions_batch(self, sessions: List[MovieSession]) -> None:
        self.sessions.extend(sessions)

    def get_sessions_by_date(self, target_date) -> List[MovieSession]:
        return [s for s in self.sessions if s.date == target_date]

    def get_sessions_by_movie(self, movie_name: str) -> List[MovieSession]:
        return [s for s in self.sessions if s.movie_name == movie_name]

    def get_sessions_by_cinema(self, cinema_id: str) -> List[MovieSession]:
        return [s for s in self.sessions if s.cinema_id == cinema_id]

    def sessions_to_dataframe(self) -> pd.DataFrame:
        if not self.sessions:
            return pd.DataFrame()
        return pd.DataFrame([s.to_dict() for s in self.sessions])

    def get_hall_type_distribution(self) -> pd.Series:
        df = self.sessions_to_dataframe()
        if df.empty:
            return pd.Series(dtype=int)
        return df["session_type"].value_counts()

    def get_golden_hour_sessions(self) -> List[MovieSession]:
        return [s for s in self.sessions if s.is_golden_hour]

    def get_key_sessions(self) -> List[MovieSession]:
        return [s for s in self.sessions if s.is_key_session]

    def get_time_slot_distribution(self) -> pd.Series:
        df = self.sessions_to_dataframe()
        if df.empty:
            return pd.Series(dtype=int)
        return df["time_slot"].value_counts()
