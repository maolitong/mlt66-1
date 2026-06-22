import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))
from config import config

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid", {"font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"]})


class BoxOfficeVisualizer:
    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or config.VISUALIZATION_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figsize = (12, 7)
        self.dpi = 150

    def _save_fig(self, fig, filename: str) -> Path:
        output_path = self.output_dir / filename
        fig.tight_layout()
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_daily_box_office_trend(self, df: pd.DataFrame,
                                    date_col: str = "date",
                                    value_col: str = "total_box_office",
                                    title: str = "日度票房趋势",
                                    filename: str = "daily_box_office_trend.png") -> Path:
        if df.empty:
            return Path()

        fig, ax = plt.subplots(figsize=self.figsize)
        plot_df = df.sort_values(date_col).copy()
        plot_df[date_col] = pd.to_datetime(plot_df[date_col])

        ax.plot(plot_df[date_col], plot_df[value_col],
                marker="o", linewidth=2, markersize=5, color="#2E86AB")
        ax.fill_between(plot_df[date_col], plot_df[value_col], alpha=0.2, color="#2E86AB")

        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("日期", fontsize=11)
        ax.set_ylabel("票房 (元)", fontsize=11)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3)

        for i, row in plot_df.iterrows():
            ax.annotate(f"{row[value_col]/10000:.0f}万",
                        (row[date_col], row[value_col]),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8)

        return self._save_fig(fig, filename)

    def plot_movie_box_office_comparison(self, df: pd.DataFrame,
                                         movie_col: str = "movie_name",
                                         value_col: str = "total_box_office",
                                         top_n: int = 10,
                                         title: str = "电影票房排行",
                                         filename: str = "movie_box_office_ranking.png") -> Path:
        if df.empty:
            return Path()

        agg_df = df.groupby(movie_col)[value_col].sum().sort_values(ascending=False).head(top_n)

        fig, ax = plt.subplots(figsize=self.figsize)
        colors = plt.cm.YlOrRd_r(np.linspace(0.2, 0.8, len(agg_df)))
        bars = ax.barh(range(len(agg_df)), agg_df.values, color=colors, edgecolor="white", height=0.6)

        ax.set_yticks(range(len(agg_df)))
        ax.set_yticklabels(agg_df.index, fontsize=10)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("总票房 (元)", fontsize=11)

        for bar, value in zip(bars, agg_df.values):
            width = bar.get_width()
            ax.text(width + (agg_df.max() * 0.01), bar.get_y() + bar.get_height()/2,
                    f"{value/10000:.1f}万", va="center", fontsize=9)

        return self._save_fig(fig, filename)

    def plot_screen_vs_box_office_share(self, df: pd.DataFrame,
                                        movie_col: str = "movie_name",
                                        screen_col: str = "screen_share",
                                        bo_col: str = "box_office_share",
                                        deviation_col: str = "share_deviation",
                                        top_n: int = 10,
                                        title: str = "排片占比 vs 票房占比",
                                        filename: str = "screen_vs_bo_share.png") -> Path:
        if df.empty:
            return Path()

        agg_df = df.groupby(movie_col).agg({
            screen_col: "mean",
            bo_col: "mean",
            deviation_col: "mean"
        }).sort_values(bo_col, ascending=False).head(top_n).reset_index()

        fig, ax = plt.subplots(figsize=self.figsize)
        x = range(len(agg_df))
        width = 0.35

        bars1 = ax.bar([i - width/2 for i in x], agg_df[screen_col] * 100,
                       width, label="排片占比(%)", color="#4ECDC4", edgecolor="white")
        bars2 = ax.bar([i + width/2 for i in x], agg_df[bo_col] * 100,
                       width, label="票房占比(%)", color="#FF6B6B", edgecolor="white")

        ax.set_xticks(list(x))
        ax.set_xticklabels(agg_df[movie_col], rotation=45, ha="right", fontsize=9)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_ylabel("占比 (%)", fontsize=11)
        ax.legend(fontsize=10)

        for i, row in agg_df.iterrows():
            dev = row[deviation_col] * 100
            color = "#27AE60" if dev > 0 else "#E74C3C"
            ax.text(i, max(row[screen_col], row[bo_col]) * 100 + 0.5,
                    f"{dev:+.1f}%", ha="center", fontsize=8, fontweight="bold", color=color)

        return self._save_fig(fig, filename)

    def plot_city_box_office_distribution(self, df: pd.DataFrame,
                                          city_col: str = "city",
                                          value_col: str = "total_box_office",
                                          top_n: int = 10,
                                          title: str = "城市票房分布",
                                          filename: str = "city_box_office.png") -> Path:
        if df.empty:
            return Path()

        agg_df = df.groupby(city_col)[value_col].sum().sort_values(ascending=False).head(top_n)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        colors = plt.cm.Blues_r(np.linspace(0.3, 0.9, len(agg_df)))
        bars = ax1.bar(range(len(agg_df)), agg_df.values, color=colors, edgecolor="white")
        ax1.set_xticks(range(len(agg_df)))
        ax1.set_xticklabels(agg_df.index, rotation=45, ha="right", fontsize=9)
        ax1.set_title("城市票房柱状图", fontsize=12, fontweight="bold")
        ax1.set_ylabel("总票房 (元)", fontsize=10)

        for bar, value in zip(bars, agg_df.values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                     f"{value/10000:.0f}万", ha="center", va="bottom", fontsize=8)

        pie_colors = plt.cm.Set3(range(len(agg_df)))
        wedges, texts, autotexts = ax2.pie(
            agg_df.values, labels=agg_df.index, autopct="%1.1f%%",
            colors=pie_colors, startangle=90, pctdistance=0.85
        )
        centre_circle = plt.Circle((0, 0), 0.70, fc="white")
        ax2.add_artist(centre_circle)
        ax2.set_title("城市票房占比", fontsize=12, fontweight="bold")
        plt.setp(autotexts, size=8, weight="bold")

        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
        return self._save_fig(fig, filename)

    def plot_occupancy_rate_analysis(self, df: pd.DataFrame,
                                     movie_col: str = "movie_name",
                                     occupancy_col: str = "occupancy_rate",
                                     sessions_col: str = "daily_sessions",
                                     title: str = "上座率与场均人次分析",
                                     filename: str = "occupancy_analysis.png") -> Path:
        if df.empty:
            return Path()

        fig, ax = plt.subplots(figsize=self.figsize)

        if occupancy_col in df.columns and sessions_col in df.columns:
            scatter = ax.scatter(df[sessions_col], df[occupancy_col] * 100,
                                 s=df.get("daily_box_office", df[sessions_col] * 100) / 1000,
                                 alpha=0.6, c=df.get("daily_box_office", range(len(df))),
                                 cmap="viridis", edgecolors="white", linewidth=0.5)

            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label("票房规模", fontsize=10)

            if movie_col in df.columns:
                for i, row in df.head(15).iterrows():
                    ax.annotate(row[movie_col], (row[sessions_col], row[occupancy_col] * 100),
                                fontsize=7, xytext=(3, 3), textcoords="offset points")

            ax.set_xlabel("排片场次", fontsize=11)
            ax.set_ylabel("上座率 (%)", fontsize=11)
            ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
            ax.grid(True, alpha=0.3)

        return self._save_fig(fig, filename)

    def plot_time_slot_distribution(self, df: pd.DataFrame,
                                    time_slot_col: str = "time_slot",
                                    box_office_col: str = "box_office",
                                    title: str = "时段票房分布",
                                    filename: str = "timeslot_distribution.png") -> Path:
        if df.empty or time_slot_col not in df.columns:
            return Path()

        agg_df = df.groupby(time_slot_col).agg({
            box_office_col: "sum",
            time_slot_col: "count"
        }).rename(columns={time_slot_col: "session_count"}).reset_index()

        slot_order = ["早场", "午场", "黄金场", "晚场", "零点场"]
        agg_df["sort_key"] = agg_df[time_slot_col].apply(
            lambda x: slot_order.index(x) if x in slot_order else 99
        )
        agg_df = agg_df.sort_values("sort_key")

        fig, ax1 = plt.subplots(figsize=self.figsize)

        x = range(len(agg_df))
        color1 = "#E74C3C"
        color2 = "#3498DB"

        ax1.bar(x, agg_df[box_office_col], color=color1, alpha=0.7, label="票房", edgecolor="white")
        ax1.set_xlabel("时段", fontsize=11)
        ax1.set_ylabel("票房 (元)", color=color1, fontsize=11)
        ax1.tick_params(axis="y", labelcolor=color1)
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(agg_df[time_slot_col], fontsize=10)

        ax2 = ax1.twinx()
        ax2.plot(x, agg_df["session_count"], color=color2, marker="o",
                 linewidth=2, markersize=8, label="场次")
        ax2.set_ylabel("场次数量", color=color2, fontsize=11)
        ax2.tick_params(axis="y", labelcolor=color2)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

        ax1.set_title(title, fontsize=14, fontweight="bold", pad=15)

        return self._save_fig(fig, filename)

    def plot_competitor_daily_comparison(self, df: pd.DataFrame,
                                         movie_names: List[str],
                                         movie_col: str = "movie_name",
                                         date_col: str = "date",
                                         value_col: str = "daily_box_office",
                                         title: str = "竞对电影日票房对比",
                                         filename: str = "competitor_comparison.png") -> Path:
        if df.empty:
            return Path()

        fig, ax = plt.subplots(figsize=self.figsize)
        colors = plt.cm.tab10(range(len(movie_names)))

        for idx, movie in enumerate(movie_names):
            movie_df = df[df[movie_col] == movie].sort_values(date_col)
            if not movie_df.empty:
                ax.plot(movie_df[date_col], movie_df[value_col],
                        marker="o", label=movie, color=colors[idx],
                        linewidth=2, markersize=5, alpha=0.8)

        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("上映天数", fontsize=11)
        ax.set_ylabel("日票房 (元)", fontsize=11)
        ax.legend(fontsize=10, loc="upper right")
        ax.grid(True, alpha=0.3)

        return self._save_fig(fig, filename)

    def plot_cinema_chain_comparison(self, df: pd.DataFrame,
                                     chain_col: str = "cinema_chain",
                                     value_col: str = "total_box_office",
                                     top_n: int = 8,
                                     title: str = "院线票房对比",
                                     filename: str = "cinema_chain_comparison.png") -> Path:
        if df.empty or chain_col not in df.columns:
            return Path()

        agg_df = df.groupby(chain_col)[value_col].sum().sort_values(ascending=False).head(top_n)

        fig, ax = plt.subplots(figsize=self.figsize)
        colors = plt.cm.Greens_r(np.linspace(0.3, 0.8, len(agg_df)))
        bars = ax.bar(range(len(agg_df)), agg_df.values, color=colors, edgecolor="white")

        ax.set_xticks(range(len(agg_df)))
        ax.set_xticklabels(agg_df.index, rotation=30, ha="right", fontsize=9)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_ylabel("总票房 (元)", fontsize=11)

        for bar, value in zip(bars, agg_df.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{value/10000:.1f}万", ha="center", va="bottom", fontsize=9, fontweight="bold")

        return self._save_fig(fig, filename)
