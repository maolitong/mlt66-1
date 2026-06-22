import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from typing import List, Optional, Tuple
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))
from config import config
from models.schedule_model import (
    MovieSession, Cinema, Hall, ScheduleModel, TimeSlot
)


class SampleDataGenerator:
    MOVIES = [
        ("流浪地球3", "blockbuster", 2026),
        ("哪吒之魔童闹海", "blockbuster", 2026),
        ("唐人街探案4", "high_budget", 2026),
        ("满江红2", "high_budget", 2026),
        ("刺杀小说家2", "mid_budget", 2026),
        ("消失的她2", "mid_budget", 2026),
        ("熊出没·重返地球2", "mid_budget", 2026),
        ("独行月球2", "high_budget", 2026),
        ("悬崖之上2", "mid_budget", 2026),
        ("人生大事2", "low_budget", 2026),
        ("无名之辈2", "low_budget", 2026),
        ("爱情神话2", "low_budget", 2026),
    ]

    def __init__(self, seed: int = 42):
        np.random.seed(seed)

    def generate_daily_box_office(self,
                                   start_date: Optional[date] = None,
                                   days: int = 30,
                                   save: bool = True) -> pd.DataFrame:
        if start_date is None:
            start_date = date(2026, 1, 15)

        records = []
        for day_offset in range(days):
            current_date = start_date + timedelta(days=day_offset)
            is_weekend = current_date.weekday() >= 5

            for movie_idx, (movie_name, movie_type, _) in enumerate(self.MOVIES):
                movie_base_popularity = {
                    "blockbuster": 1.0,
                    "high_budget": 0.7,
                    "mid_budget": 0.45,
                    "low_budget": 0.25
                }[movie_type]

                release_day_offset = max(0, day_offset - (movie_idx % 5) * 3)
                days_since_release = release_day_offset + 1

                if release_day_offset < 0:
                    continue

                decay = np.exp(-days_since_release / 15) * (0.8 + 0.2 * np.cos(days_since_release / 7))
                weekend_boost = 1.4 if is_weekend else 1.0
                random_noise = np.random.normal(1.0, 0.15)

                base_daily_box_office = 15000000 * movie_base_popularity
                daily_box_office = base_daily_box_office * decay * weekend_boost * random_noise

                if daily_box_office < 50000:
                    continue

                avg_ticket_price = 35 + movie_idx * 1.5 + np.random.normal(0, 2)
                attendance = daily_box_office / avg_ticket_price

                base_sessions = int(5000 * movie_base_popularity * decay)
                sessions = max(10, int(base_sessions * weekend_boost * (0.8 + np.random.random() * 0.4)))

                city = np.random.choice(config.DEFAULT_CITIES)
                cinema_chain = np.random.choice(config.DEFAULT_CINEMAS)

                records.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "movie_name": movie_name,
                    "box_office": round(daily_box_office, 2),
                    "attendance": int(attendance),
                    "sessions": sessions,
                    "avg_ticket_price": round(avg_ticket_price, 2),
                    "city": city,
                    "cinema_chain": cinema_chain,
                    "cinema_name": f"{cinema_chain}{city}店",
                    "hall_type": np.random.choice(
                        config.HALL_TYPES,
                        p=[0.55, 0.15, 0.1, 0.05, 0.05, 0.03, 0.04, 0.03]
                    ),
                    "occupancy_rate": round(min(0.9, max(0.1, (attendance / (sessions * 120)))), 4)
                })

        df = pd.DataFrame(records)

        if save:
            output_path = config.RAW_DATA_DIR / "sample_daily_box_office.csv"
            df.to_csv(output_path, index=False, encoding="utf-8-sig")
            return output_path

        return df

    def generate_sessions(self,
                          target_date: Optional[date] = None,
                          num_cinemas: int = 20,
                          save: bool = True) -> Tuple[pd.DataFrame, ScheduleModel]:
        if target_date is None:
            target_date = date(2026, 2, 1)

        model = ScheduleModel()

        for cinema_idx in range(num_cinemas):
            cinema_id = f"CIN{cinema_idx:04d}"
            cinema_name = f"{config.DEFAULT_CINEMAS[cinema_idx % len(config.DEFAULT_CINEMAS)]}影院{cinema_idx + 1}号店"
            cinema_chain = config.DEFAULT_CINEMAS[cinema_idx % len(config.DEFAULT_CINEMAS)]
            city = config.DEFAULT_CITIES[cinema_idx % len(config.DEFAULT_CITIES)]

            num_halls = np.random.randint(5, 12)
            halls = []
            for hall_idx in range(num_halls):
                hall_id = f"{cinema_id}_H{hall_idx:02d}"
                hall_type_idx = np.random.choice(len(config.HALL_TYPES), p=[0.55, 0.15, 0.1, 0.05, 0.05, 0.03, 0.04, 0.03])
                hall_type = config.HALL_TYPES[hall_type_idx]
                seats = np.random.randint(80, 300)

                hall = Hall(
                    hall_id=hall_id,
                    hall_name=f"{hall_idx + 1}号厅",
                    hall_type=hall_type,
                    total_seats=seats,
                    cinema_id=cinema_id,
                    is_vip=hall_type == "VIP厅",
                    is_imax=hall_type in ["IMAX厅", "CINITY厅", "中国巨幕厅"],
                    is_dolby=hall_type == "杜比全景声厅"
                )
                halls.append(hall)

            cinema = Cinema(
                cinema_id=cinema_id,
                cinema_name=cinema_name,
                cinema_chain=cinema_chain,
                city=city,
                halls=halls
            )
            model.add_cinema(cinema)

            for hall in halls:
                num_sessions_per_hall = np.random.randint(4, 8)
                start_hour = 9
                for s_idx in range(num_sessions_per_hall):
                    hour = start_hour + s_idx * 2 + np.random.randint(0, 2)
                    if hour > 24:
                        break

                    movie_idx = np.random.choice(min(8, len(self.MOVIES)))
                    movie_name, movie_type, _ = self.MOVIES[movie_idx]

                    movie_pop = {"blockbuster": 0.9, "high_budget": 0.7, "mid_budget": 0.5, "low_budget": 0.3}[movie_type]
                    is_golden = 18 <= hour < 22
                    time_boost = 1.3 if is_golden else (0.9 if hour < 12 else 1.0)

                    attendance = int(hall.total_seats * min(0.95, movie_pop * time_boost * (0.7 + np.random.random() * 0.5)))
                    base_price = 30 + (movie_idx * 2)
                    ticket_price = base_price + (20 if is_golden else 0) + (30 if hall.is_imax else 0) + (15 if hall.is_vip else 0)

                    if hall.is_imax:
                        session_type = "IMAX场"
                    elif hall.is_dolby:
                        session_type = "杜比影院"
                    elif hour == 0 or hour == 24:
                        session_type = "零点场"
                    else:
                        session_type = "普通场"

                    start_time = datetime(target_date.year, target_date.month, target_date.day,
                                          min(hour, 23), np.random.choice([0, 15, 30, 45]))

                    session = MovieSession(
                        session_id=f"{hall.hall_id}_{target_date.strftime('%Y%m%d')}_{s_idx:02d}",
                        movie_name=movie_name,
                        movie_id=f"MOV{movie_idx:03d}",
                        cinema_id=cinema_id,
                        hall_id=hall.hall_id,
                        start_time=start_time,
                        duration_minutes=np.random.randint(90, 150),
                        ticket_price=round(ticket_price, 2),
                        attendance_count=attendance,
                        total_seats=hall.total_seats,
                        session_type=session_type,
                        is_key_session=session_type != "普通场"
                    )
                    model.add_session(session)

        sessions_df = model.sessions_to_dataframe()

        if save:
            output_path = config.RAW_DATA_DIR / "sample_sessions.csv"
            sessions_df.to_csv(output_path, index=False, encoding="utf-8-sig")
            return output_path, model

        return sessions_df, model

    def generate_all(self) -> dict:
        print("正在生成示例数据...")

        bo_df = self.generate_daily_box_office(days=30, save=False)
        sessions_df, schedule_model = self.generate_sessions(num_cinemas=25, save=False)

        bo_path = config.RAW_DATA_DIR / "sample_daily_box_office.csv"
        sessions_path = config.RAW_DATA_DIR / "sample_sessions.csv"

        bo_df.to_csv(bo_path, index=False, encoding="utf-8-sig")
        sessions_df.to_csv(sessions_path, index=False, encoding="utf-8-sig")

        print(f"  票房数据: {len(bo_df)} 条记录 -> {bo_path}")
        print(f"  排片场次: {len(sessions_df)} 条记录 -> {sessions_path}")

        return {
            "box_office_df": bo_df,
            "sessions_df": sessions_df,
            "schedule_model": schedule_model,
            "box_office_path": bo_path,
            "sessions_path": sessions_path
        }
