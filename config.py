from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class Config:
    BASE_DIR: Path = Path(__file__).parent.resolve()
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    OUTPUT_DIR: Path = BASE_DIR / "output"
    VISUALIZATION_DIR: Path = OUTPUT_DIR / "visualizations"
    REPORT_DIR: Path = OUTPUT_DIR / "reports"

    GOLDEN_HOUR_START: int = 18
    GOLDEN_HOUR_END: int = 22

    KEY_SESSION_TYPES: List[str] = field(default_factory=lambda: [
        "零点场", "首映场", "点映场", "IMAX场", "杜比影院", "CINITY"
    ])

    HALL_TYPES: List[str] = field(default_factory=lambda: [
        "普通厅", "IMAX厅", "杜比全景声厅", "CINITY厅",
        "中国巨幕厅", "4DX厅", "儿童厅", "VIP厅"
    ])

    DEFAULT_CITIES: List[str] = field(default_factory=lambda: [
        "北京", "上海", "广州", "深圳", "成都",
        "杭州", "武汉", "重庆", "西安", "南京"
    ])

    DEFAULT_CINEMAS: List[str] = field(default_factory=lambda: [
        "万达院线", "中影国际", "横店影视", "金逸影视",
        "CGV影城", "耀莱成龙", "大地影院", "博纳国际"
    ])

    def ensure_dirs(self) -> None:
        for dir_path in [
            self.DATA_DIR, self.RAW_DATA_DIR, self.PROCESSED_DATA_DIR,
            self.OUTPUT_DIR, self.VISUALIZATION_DIR, self.REPORT_DIR
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


config = Config()
config.ensure_dirs()
