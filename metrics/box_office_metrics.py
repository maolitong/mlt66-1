import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Union, Tuple
from datetime import datetime, date


class BoxOfficeMetrics:
    @staticmethod
    def calculate_daily_box_office(df: pd.DataFrame, date_col: str = "date",
                                   box_office_col: str = "box_office") -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        daily = df.groupby(date_col).agg(
            total_box_office=(box_office_col, "sum"),
            movie_count=("movie_name", "nunique"),
            session_count=("sessions", "sum") if "sessions" in df.columns else ("movie_name", "count")
        ).reset_index()
        daily[date_col] = pd.to_datetime(daily[date_col])
        daily = daily.sort_values(date_col)
        daily["box_office_growth_rate"] = daily["total_box_office"].pct_change()
        return daily

    @staticmethod
    def calculate_movie_daily_metrics(df: pd.DataFrame,
                                      movie_col: str = "movie_name",
                                      date_col: str = "date") -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        required_cols = ["box_office", "attendance", "sessions"]
        agg_cols = {
            "box_office": "sum",
            "attendance": "sum" if "attendance" in df.columns else lambda x: 0,
            "sessions": "sum" if "sessions" in df.columns else "count"
        }

        grouped = df.groupby([movie_col, date_col]).agg(
            daily_box_office=("box_office", "sum"),
            daily_attendance=("attendance", "sum") if "attendance" in df.columns else ("box_office", lambda x: 0),
            daily_sessions=("sessions", "sum") if "sessions" in df.columns else ("movie_name", "count"),
            avg_ticket_price=("avg_ticket_price", "mean") if "avg_ticket_price" in df.columns else ("box_office", lambda x: 35.0)
        ).reset_index()

        grouped["occupancy_rate"] = np.where(
            grouped["daily_sessions"] > 0,
            grouped["daily_attendance"] / (grouped["daily_sessions"] * 100),
            0
        )
        grouped["avg_audience_per_session"] = np.where(
            grouped["daily_sessions"] > 0,
            grouped["daily_attendance"] / grouped["daily_sessions"],
            0
        )
        grouped["avg_ticket_price"] = np.where(
            grouped["daily_attendance"] > 0,
            grouped["daily_box_office"] / grouped["daily_attendance"],
            grouped["avg_ticket_price"]
        )
        return grouped

    @staticmethod
    def calculate_cumulative_metrics(df: pd.DataFrame,
                                     movie_col: str = "movie_name",
                                     date_col: str = "date",
                                     value_col: str = "box_office") -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        result = df.copy()
        result = result.sort_values([movie_col, date_col])
        result["cumulative_box_office"] = result.groupby(movie_col)[value_col].cumsum()
        result["days_since_release"] = result.groupby(movie_col).cumcount() + 1
        return result

    @staticmethod
    def calculate_market_share(df: pd.DataFrame,
                               movie_col: str = "movie_name",
                               date_col: str = "date",
                               value_col: str = "box_office") -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        daily_total = df.groupby(date_col)[value_col].transform("sum")
        result = df.copy()
        result["box_office_share"] = result[value_col] / daily_total
        result["box_office_share"] = result["box_office_share"].fillna(0)
        return result

    @staticmethod
    def calculate_screen_share_deviation(df: pd.DataFrame,
                                         movie_col: str = "movie_name",
                                         date_col: str = "date",
                                         box_office_col: str = "box_office",
                                         sessions_col: str = "sessions") -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        daily_total_bo = df.groupby(date_col)[box_office_col].transform("sum")
        daily_total_sessions = df.groupby(date_col)[sessions_col].transform("sum")

        result = df.copy()
        result["box_office_share"] = result[box_office_col] / daily_total_bo
        result["screen_share"] = result[sessions_col] / daily_total_sessions
        result["share_deviation"] = result["box_office_share"] - result["screen_share"]
        result["share_deviation_ratio"] = np.where(
            result["screen_share"] > 0,
            result["share_deviation"] / result["screen_share"],
            0
        )
        return result

    @staticmethod
    def calculate_occupancy_rate(df: pd.DataFrame,
                                 attendance_col: str = "attendance",
                                 seat_col: str = "seat_count",
                                 sessions_col: str = "sessions") -> pd.Series:
        if df.empty:
            return pd.Series(dtype=float)
        total_attendance = df[attendance_col].sum() if attendance_col in df.columns else 0
        total_seats = (df[seat_col].sum() * df[sessions_col].mean()) if all(
            c in df.columns for c in [seat_col, sessions_col]
        ) else total_attendance * 3
        if total_seats == 0:
            return 0.0
        return total_attendance / total_seats

    @staticmethod
    def calculate_avg_audience_per_session(df: pd.DataFrame,
                                           attendance_col: str = "attendance",
                                           sessions_col: str = "sessions") -> float:
        if df.empty:
            return 0.0
        total_attendance = df[attendance_col].sum() if attendance_col in df.columns else 0
        total_sessions = df[sessions_col].sum() if sessions_col in df.columns else len(df)
        if total_sessions == 0:
            return 0.0
        return total_attendance / total_sessions

    @staticmethod
    def calculate_movie_rankings(df: pd.DataFrame,
                                 movie_col: str = "movie_name",
                                 value_col: str = "box_office",
                                 top_n: int = 10) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        rankings = df.groupby(movie_col)[value_col].sum().reset_index()
        rankings.columns = [movie_col, "total_" + value_col]
        rankings = rankings.sort_values("total_" + value_col, ascending=False).head(top_n)
        rankings["rank"] = range(1, len(rankings) + 1)
        total_value = rankings["total_" + value_col].sum()
        rankings["market_share"] = rankings["total_" + value_col] / total_value
        return rankings

    @staticmethod
    def calculate_golden_hour_metrics(sessions_df: pd.DataFrame) -> Dict:
        if sessions_df.empty:
            return {
                "golden_hour_sessions": 0,
                "golden_hour_sessions_ratio": 0,
                "golden_hour_box_office": 0,
                "golden_hour_box_office_ratio": 0,
                "golden_hour_occupancy": 0
            }

        total_sessions = len(sessions_df)
        total_box_office = sessions_df["box_office"].sum() if "box_office" in sessions_df.columns else 0

        golden = sessions_df[sessions_df["is_golden_hour"]] if "is_golden_hour" in sessions_df.columns else pd.DataFrame()

        gh_sessions = len(golden)
        gh_box_office = golden["box_office"].sum() if "box_office" in golden.columns else 0
        gh_occupancy = golden["occupancy_rate"].mean() if "occupancy_rate" in golden.columns else 0

        return {
            "golden_hour_sessions": gh_sessions,
            "golden_hour_sessions_ratio": gh_sessions / total_sessions if total_sessions > 0 else 0,
            "golden_hour_box_office": gh_box_office,
            "golden_hour_box_office_ratio": gh_box_office / total_box_office if total_box_office > 0 else 0,
            "golden_hour_occupancy": gh_occupancy
        }

    @staticmethod
    def calculate_key_session_metrics(sessions_df: pd.DataFrame) -> Dict:
        if sessions_df.empty:
            return {
                "key_sessions_count": 0,
                "key_sessions_ratio": 0,
                "key_sessions_box_office": 0,
                "key_sessions_box_office_ratio": 0
            }

        total_sessions = len(sessions_df)
        total_box_office = sessions_df["box_office"].sum() if "box_office" in sessions_df.columns else 0

        key = sessions_df[sessions_df["is_key_session"]] if "is_key_session" in sessions_df.columns else pd.DataFrame()

        key_count = len(key)
        key_box_office = key["box_office"].sum() if "box_office" in key.columns else 0

        return {
            "key_sessions_count": key_count,
            "key_sessions_ratio": key_count / total_sessions if total_sessions > 0 else 0,
            "key_sessions_box_office": key_box_office,
            "key_sessions_box_office_ratio": key_box_office / total_box_office if total_box_office > 0 else 0
        }
