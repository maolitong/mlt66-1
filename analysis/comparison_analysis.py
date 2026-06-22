import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Union, Tuple
from datetime import datetime, date
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))
from metrics.box_office_metrics import BoxOfficeMetrics


class CompetitorAnalysis:
    @staticmethod
    def compare_movies_same_release_date(df: pd.DataFrame,
                                         movie_names: List[str],
                                         movie_col: str = "movie_name",
                                         date_col: str = "date") -> pd.DataFrame:
        if df.empty or not movie_names:
            return pd.DataFrame()

        filtered = df[df[movie_col].isin(movie_names)].copy()
        if filtered.empty:
            return pd.DataFrame()

        filtered[date_col] = pd.to_datetime(filtered[date_col])
        release_dates = filtered.groupby(movie_col)[date_col].min().to_dict()
        filtered["days_since_release"] = filtered.apply(
            lambda row: (row[date_col] - release_dates[row[movie_col]]).days + 1,
            axis=1
        )

        metrics = BoxOfficeMetrics.calculate_movie_daily_metrics(filtered)
        return metrics

    @staticmethod
    def compare_kpi(df: pd.DataFrame,
                    movie_names: List[str],
                    movie_col: str = "movie_name",
                    box_office_col: str = "box_office",
                    attendance_col: str = "attendance",
                    sessions_col: str = "sessions") -> pd.DataFrame:
        if df.empty or not movie_names:
            return pd.DataFrame()

        filtered = df[df[movie_col].isin(movie_names)].copy()
        if filtered.empty:
            return pd.DataFrame()

        agg_dict = {
            "total_box_office": (box_office_col, "sum"),
            "total_attendance": (attendance_col, "sum") if attendance_col in filtered.columns else (box_office_col, lambda x: 0),
            "total_sessions": (sessions_col, "sum") if sessions_col in filtered.columns else (movie_col, "count"),
            "show_days": ("date", "nunique") if "date" in filtered.columns else (movie_col, "count")
        }

        result = filtered.groupby(movie_col).agg(**agg_dict).reset_index()
        result["avg_daily_box_office"] = result["total_box_office"] / result["show_days"]
        result["avg_audience_per_session"] = np.where(
            result["total_sessions"] > 0,
            result["total_attendance"] / result["total_sessions"],
            0
        )
        return result

    @staticmethod
    def compare_market_share_trend(df: pd.DataFrame,
                                   movie_names: List[str],
                                   movie_col: str = "movie_name",
                                   date_col: str = "date",
                                   box_office_col: str = "box_office") -> pd.DataFrame:
        if df.empty or not movie_names:
            return pd.DataFrame()

        filtered = df[df[movie_col].isin(movie_names)].copy()
        if filtered.empty:
            return pd.DataFrame()

        return BoxOfficeMetrics.calculate_market_share(filtered, movie_col, date_col, box_office_col)

    @staticmethod
    def compare_screen_share_deviation(df: pd.DataFrame,
                                       movie_names: List[str],
                                       movie_col: str = "movie_name") -> pd.DataFrame:
        if df.empty or not movie_names:
            return pd.DataFrame()

        filtered = df[df[movie_col].isin(movie_names)].copy()
        if filtered.empty:
            return pd.DataFrame()

        return BoxOfficeMetrics.calculate_screen_share_deviation(filtered, movie_col)


class DrillDownAnalysis:
    @staticmethod
    def by_city(df: pd.DataFrame,
                city_col: str = "city",
                box_office_col: str = "box_office",
                attendance_col: str = "attendance",
                sessions_col: str = "sessions") -> pd.DataFrame:
        if df.empty or city_col not in df.columns:
            return pd.DataFrame()

        agg_dict = {
            "total_box_office": (box_office_col, "sum"),
            "city_rank": (box_office_col, "sum")
        }
        if attendance_col in df.columns:
            agg_dict["total_attendance"] = (attendance_col, "sum")
        if sessions_col in df.columns:
            agg_dict["total_sessions"] = (sessions_col, "sum")

        result = df.groupby(city_col).agg(**agg_dict).reset_index()
        result = result.sort_values("total_box_office", ascending=False)
        result["city_rank"] = range(1, len(result) + 1)
        total_bo = result["total_box_office"].sum()
        result["city_bo_share"] = result["total_box_office"] / total_bo
        return result

    @staticmethod
    def by_cinema_chain(df: pd.DataFrame,
                        chain_col: str = "cinema_chain",
                        box_office_col: str = "box_office",
                        sessions_col: str = "sessions") -> pd.DataFrame:
        if df.empty or chain_col not in df.columns:
            return pd.DataFrame()

        result = df.groupby(chain_col).agg(
            total_box_office=(box_office_col, "sum"),
            total_sessions=(sessions_col, "sum") if sessions_col in df.columns else (chain_col, "count"),
            cinema_count=("cinema_name", "nunique") if "cinema_name" in df.columns else (chain_col, "count")
        ).reset_index()

        result = result.sort_values("total_box_office", ascending=False)
        result["chain_rank"] = range(1, len(result) + 1)
        total_bo = result["total_box_office"].sum()
        result["chain_bo_share"] = result["total_box_office"] / total_bo
        result["avg_bo_per_cinema"] = result["total_box_office"] / result["cinema_count"]
        return result

    @staticmethod
    def by_hall_type(df: pd.DataFrame,
                     hall_col: str = "hall_type",
                     box_office_col: str = "box_office",
                     attendance_col: str = "attendance") -> pd.DataFrame:
        if df.empty or hall_col not in df.columns:
            return pd.DataFrame()

        result = df.groupby(hall_col).agg(
            total_box_office=(box_office_col, "sum"),
            total_attendance=(attendance_col, "sum") if attendance_col in df.columns else (box_office_col, lambda x: 0),
            session_count=(hall_col, "count")
        ).reset_index()

        result = result.sort_values("total_box_office", ascending=False)
        total_bo = result["total_box_office"].sum()
        result["hall_bo_share"] = result["total_box_office"] / total_bo
        result["avg_bo_per_session"] = result["total_box_office"] / result["session_count"]
        return result

    @staticmethod
    def by_time_slot(df: pd.DataFrame,
                     time_slot_col: str = "time_slot",
                     box_office_col: str = "box_office",
                     attendance_col: str = "attendance") -> pd.DataFrame:
        if df.empty or time_slot_col not in df.columns:
            return pd.DataFrame()

        result = df.groupby(time_slot_col).agg(
            total_box_office=(box_office_col, "sum"),
            total_attendance=(attendance_col, "sum") if attendance_col in df.columns else (box_office_col, lambda x: 0),
            session_count=(time_slot_col, "count")
        ).reset_index()

        total_bo = result["total_box_office"].sum()
        result["timeslot_bo_share"] = result["total_box_office"] / total_bo
        return result

    @staticmethod
    def multi_dimension_drilldown(df: pd.DataFrame,
                                  dimensions: List[str],
                                  metrics: Optional[List[str]] = None) -> pd.DataFrame:
        if df.empty or not dimensions:
            return pd.DataFrame()

        if metrics is None:
            metrics = [col for col in ["box_office", "attendance", "sessions"] if col in df.columns]

        agg_dict = {}
        for m in metrics:
            agg_dict[f"total_{m}"] = (m, "sum")

        result = df.groupby(dimensions).agg(**agg_dict).reset_index()
        return result

    @staticmethod
    def city_rank_by_movie(df: pd.DataFrame,
                           movie_name: str,
                           movie_col: str = "movie_name",
                           city_col: str = "city",
                           box_office_col: str = "box_office") -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        filtered = df[df[movie_col] == movie_name]
        if filtered.empty:
            return pd.DataFrame()

        result = filtered.groupby(city_col).agg(
            movie_city_box_office=(box_office_col, "sum"),
            session_count=(box_office_col, "count")
        ).reset_index()

        result = result.sort_values("movie_city_box_office", ascending=False)
        result["city_rank_for_movie"] = range(1, len(result) + 1)
        total_bo = result["movie_city_box_office"].sum()
        result["city_bo_share_for_movie"] = result["movie_city_box_office"] / total_bo
        return result
