import pandas as pd
import numpy as np
from datetime import datetime, date
from pathlib import Path
from typing import Optional, Union, List, Dict
import warnings
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).parent.parent.resolve()))
from config import config
warnings.filterwarnings("ignore")


class BoxOfficeETL:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or config.RAW_DATA_DIR
        self.processed_dir = config.PROCESSED_DATA_DIR

    def load_csv(self, file_path: Union[str, Path]) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        return pd.read_csv(path, encoding="utf-8-sig")

    def load_excel(self, file_path: Union[str, Path], sheet_name: Union[str, int] = 0) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        return pd.read_excel(path, sheet_name=sheet_name)

    def clean_box_office_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        date_cols = [col for col in df.columns if any(k in col.lower() for k in ["date", "日期", "时间"])]
        for col in date_cols:
            df[col] = pd.to_datetime(df[col], errors="coerce")

        numeric_cols = [
            "box_office", "票房", " attendance", "人次", "场次", "场次",
            "sessions", "seat_count", "座位数", "avg_price", "平均票价",
            "occupancy", "上座率"
        ]
        for col in df.columns:
            if any(k.lower() in col.lower() for k in numeric_cols):
                if df[col].dtype == object:
                    df[col] = df[col].astype(str).str.replace(",", "").str.replace("%", "")
                    try:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                        if "occupancy" in col.lower() or "上座率" in col:
                            df[col] = df[col] / 100 if df[col].max() > 1 else df[col]
                    except Exception:
                        pass

        text_cols = ["movie_name", "影片名称", "cinema", "影院", "city", "城市", "院线"]
        for col in df.columns:
            if col in text_cols or any(k in col.lower() for k in ["name", "cinema", "city", "院线"]):
                df[col] = df[col].astype(str).str.strip()

        df = df.dropna(subset=[c for c in df.columns if "date" in c.lower() or "日期" in c], how="all")
        df = df.fillna(0)

        return df

    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        column_mapping = {
            "影片名称": "movie_name", "电影名称": "movie_name", "片名": "movie_name",
            "日期": "date", "放映日期": "date",
            "票房": "box_office", "当日票房": "box_office", "累计票房": "total_box_office",
            "人次": "attendance", "观影人次": "attendance",
            "场次": "sessions", "排片场次": "sessions",
            "座位数": "seat_count", "总座位数": "seat_count",
            "上座率": "occupancy_rate",
            "平均票价": "avg_ticket_price", "票价": "avg_ticket_price",
            "影院名称": "cinema_name", "影院": "cinema_name",
            "院线": "cinema_chain",
            "城市": "city",
            "影厅类型": "hall_type",
            "排片占比": "screen_share",
            "票房占比": "box_office_share"
        }
        return df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

    def enrich_time_features(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        df = df.copy()
        if date_col not in df.columns:
            return df
        df[date_col] = pd.to_datetime(df[date_col])
        df["weekday"] = df[date_col].dt.weekday
        df["weekday_name"] = df[date_col].dt.day_name()
        df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)
        df["week_of_year"] = df[date_col].dt.isocalendar().week
        df["month"] = df[date_col].dt.month
        df["quarter"] = df[date_col].dt.quarter
        df["year"] = df[date_col].dt.year
        return df

    def process_pipeline(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        df = self.standardize_columns(raw_df)
        df = self.clean_box_office_data(df)
        df = self.enrich_time_features(df)
        return df

    def save_processed(self, df: pd.DataFrame, filename: str) -> Path:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.processed_dir / filename
        if output_path.suffix == ".csv":
            df.to_csv(output_path, index=False, encoding="utf-8-sig")
        else:
            df.to_pickle(output_path)
        return output_path
