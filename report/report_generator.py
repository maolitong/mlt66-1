import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Union
from datetime import datetime
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))
from config import config
from metrics.box_office_metrics import BoxOfficeMetrics
from analysis.comparison_analysis import CompetitorAnalysis, DrillDownAnalysis
from prediction.box_office_predictor import BoxOfficePredictor, BoxOfficePrediction


class ReportGenerator:
    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or config.REPORT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = BoxOfficeMetrics()
        self.competitor = CompetitorAnalysis()
        self.drilldown = DrillDownAnalysis()

    def generate_summary_report(self,
                                box_office_df: pd.DataFrame,
                                sessions_df: Optional[pd.DataFrame] = None,
                                target_movies: Optional[List[str]] = None,
                                predictions: Optional[List[BoxOfficePrediction]] = None) -> Dict:
        report = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "date_range": {},
            "market_summary": {},
            "top_movies": {},
            "schedule_metrics": {},
            "competitor_analysis": {},
            "drilldown_summary": {},
            "predictions": []
        }

        if not box_office_df.empty:
            date_col = "date" if "date" in box_office_df.columns else box_office_df.columns[0]
            box_office_df[date_col] = pd.to_datetime(box_office_df[date_col])
            report["date_range"] = {
                "start_date": box_office_df[date_col].min().strftime("%Y-%m-%d"),
                "end_date": box_office_df[date_col].max().strftime("%Y-%m-%d"),
                "total_days": (box_office_df[date_col].max() - box_office_df[date_col].min()).days + 1
            }

            total_bo = box_office_df["box_office"].sum() if "box_office" in box_office_df.columns else 0
            total_attendance = box_office_df["attendance"].sum() if "attendance" in box_office_df.columns else 0
            total_sessions = box_office_df["sessions"].sum() if "sessions" in box_office_df.columns else len(box_office_df)
            movie_count = box_office_df["movie_name"].nunique() if "movie_name" in box_office_df.columns else 0

            report["market_summary"] = {
                "total_box_office": round(total_bo, 2),
                "total_box_office_wan": round(total_bo / 10000, 1),
                "total_attendance": int(total_attendance),
                "total_sessions": int(total_sessions),
                "movie_count": movie_count,
                "avg_ticket_price": round(total_bo / total_attendance, 2) if total_attendance > 0 else 0,
                "avg_audience_per_session": round(total_attendance / total_sessions, 1) if total_sessions > 0 else 0
            }

            if "movie_name" in box_office_df.columns:
                rankings = self.metrics.calculate_movie_rankings(box_office_df, top_n=10)
                report["top_movies"] = {
                    "top_10_by_box_office": rankings.to_dict("records") if not rankings.empty else []
                }

                df_with_share = self.metrics.calculate_screen_share_deviation(box_office_df)
                if not df_with_share.empty and "movie_name" in df_with_share.columns:
                    avg_deviation = df_with_share.groupby("movie_name")["share_deviation"].mean().reset_index()
                    avg_deviation = avg_deviation.sort_values("share_deviation", ascending=False)
                    report["top_movies"]["screen_share_deviation"] = avg_deviation.head(10).to_dict("records")

        if sessions_df is not None and not sessions_df.empty:
            gh_metrics = self.metrics.calculate_golden_hour_metrics(sessions_df)
            key_metrics = self.metrics.calculate_key_session_metrics(sessions_df)
            report["schedule_metrics"] = {
                "golden_hour": gh_metrics,
                "key_sessions": key_metrics
            }
            if "time_slot" in sessions_df.columns:
                ts_dist = self.drilldown.by_time_slot(sessions_df)
                report["schedule_metrics"]["time_slot_distribution"] = ts_dist.to_dict("records") if not ts_dist.empty else []

        if target_movies and not box_office_df.empty:
            comp_kpi = self.competitor.compare_kpi(box_office_df, target_movies)
            report["competitor_analysis"] = {
                "target_movies": target_movies,
                "kpi_comparison": comp_kpi.to_dict("records") if not comp_kpi.empty else []
            }

        if not box_office_df.empty:
            if "city" in box_office_df.columns:
                city_analysis = self.drilldown.by_city(box_office_df)
                report["drilldown_summary"]["by_city"] = city_analysis.head(10).to_dict("records") if not city_analysis.empty else []
            if "cinema_chain" in box_office_df.columns:
                chain_analysis = self.drilldown.by_cinema_chain(box_office_df)
                report["drilldown_summary"]["by_cinema_chain"] = chain_analysis.head(8).to_dict("records") if not chain_analysis.empty else []

        if predictions:
            report["predictions"] = [p.to_dict() for p in predictions]

        return report

    def save_report_txt(self, report: Dict, filename: str = "box_office_report.txt") -> Path:
        output_path = self.output_dir / filename

        lines = []
        lines.append("=" * 70)
        lines.append("电影票房与影院排片分析报告")
        lines.append("=" * 70)
        lines.append(f"生成时间: {report['generated_at']}")
        lines.append("")

        if report.get("date_range"):
            lines.append("【数据周期】")
            dr = report["date_range"]
            lines.append(f"  起始日期: {dr.get('start_date', 'N/A')}")
            lines.append(f"  结束日期: {dr.get('end_date', 'N/A')}")
            lines.append(f"  统计天数: {dr.get('total_days', 0)}天")
            lines.append("")

        if report.get("market_summary"):
            lines.append("【市场概况】")
            ms = report["market_summary"]
            lines.append(f"  总票房: {ms.get('total_box_office_wan', 0):.1f}万元")
            lines.append(f"  总观影人次: {ms.get('total_attendance', 0):,}")
            lines.append(f"  总场次: {ms.get('total_sessions', 0):,}")
            lines.append(f"  在映影片数: {ms.get('movie_count', 0)}部")
            lines.append(f"  平均票价: {ms.get('avg_ticket_price', 0):.2f}元")
            lines.append(f"  场均人次: {ms.get('avg_audience_per_session', 0):.1f}人")
            lines.append("")

        if report.get("top_movies") and report["top_movies"].get("top_10_by_box_office"):
            lines.append("【票房排行榜 Top 10】")
            for idx, movie in enumerate(report["top_movies"]["top_10_by_box_office"], 1):
                name = movie.get("movie_name", "未知")
                bo = movie.get("total_box_office", 0)
                share = movie.get("market_share", 0) * 100
                lines.append(f"  {idx:2d}. {name:<20s} {bo/10000:>8.1f}万元  市占{share:>5.1f}%")
            lines.append("")

        if report.get("top_movies") and report["top_movies"].get("screen_share_deviation"):
            lines.append("【排片占比-票房占比偏离分析】")
            lines.append("  正值表示票房表现优于排片 (效率高)")
            lines.append("  负值表示票房表现不及排片 (效率低)")
            for movie in report["top_movies"]["screen_share_deviation"][:8]:
                name = movie.get("movie_name", "未知")
                dev = movie.get("share_deviation", 0) * 100
                sign = "+" if dev > 0 else ""
                lines.append(f"    {name:<20s} {sign}{dev:>6.2f}%")
            lines.append("")

        if report.get("schedule_metrics"):
            lines.append("【排片结构分析】")
            sm = report["schedule_metrics"]

            if sm.get("golden_hour"):
                gh = sm["golden_hour"]
                lines.append("  黄金时段 (18:00-22:00):")
                lines.append(f"    场次占比: {gh.get('golden_hour_sessions_ratio', 0)*100:.1f}%")
                lines.append(f"    票房占比: {gh.get('golden_hour_box_office_ratio', 0)*100:.1f}%")
                lines.append(f"    平均上座率: {gh.get('golden_hour_occupancy', 0)*100:.1f}%")

            if sm.get("key_sessions"):
                ks = sm["key_sessions"]
                lines.append("  密钥场/特效场:")
                lines.append(f"    场次占比: {ks.get('key_sessions_ratio', 0)*100:.1f}%")
                lines.append(f"    票房占比: {ks.get('key_sessions_box_office_ratio', 0)*100:.1f}%")
            lines.append("")

        if report.get("drilldown_summary") and report["drilldown_summary"].get("by_city"):
            lines.append("【城市票房 Top 10】")
            for idx, city in enumerate(report["drilldown_summary"]["by_city"], 1):
                name = city.get("city", "未知")
                bo = city.get("total_box_office", 0)
                share = city.get("city_bo_share", 0) * 100
                lines.append(f"  {idx:2d}. {name:<8s} {bo/10000:>8.1f}万元  占比{share:>5.1f}%")
            lines.append("")

        if report.get("predictions"):
            lines.append("【票房预测】")
            for pred in report["predictions"]:
                lines.append(f"  影片: {pred.get('movie_name', '未知')}")
                lines.append(f"    预测方法: {pred.get('prediction_method', 'N/A')}")
                lines.append(f"    首日票房: {pred.get('predicted_opening_day', 0)/10000:.1f}万元")
                lines.append(f"    首周末: {pred.get('predicted_opening_weekend', 0)/10000:.1f}万元")
                lines.append(f"    总票房: {pred.get('predicted_total_box_office', 0)/10000:.1f}万元")
                lines.append(f"    预测区间: {pred.get('lower_bound', 0)/10000:.1f}万 ~ {pred.get('upper_bound', 0)/10000:.1f}万元")
                lines.append(f"    置信度: {pred.get('prediction_confidence', 0)*100:.1f}%")
                lines.append("")

        lines.append("=" * 70)
        lines.append("报告结束")
        lines.append("=" * 70)

        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path

    def save_report_csv(self, report: Dict, prefix: str = "report") -> List[Path]:
        output_paths = []

        if report.get("top_movies") and report["top_movies"].get("top_10_by_box_office"):
            df = pd.DataFrame(report["top_movies"]["top_10_by_box_office"])
            path = self.output_dir / f"{prefix}_top_movies.csv"
            df.to_csv(path, index=False, encoding="utf-8-sig")
            output_paths.append(path)

        if report.get("drilldown_summary") and report["drilldown_summary"].get("by_city"):
            df = pd.DataFrame(report["drilldown_summary"]["by_city"])
            path = self.output_dir / f"{prefix}_city_breakdown.csv"
            df.to_csv(path, index=False, encoding="utf-8-sig")
            output_paths.append(path)

        if report.get("competitor_analysis") and report["competitor_analysis"].get("kpi_comparison"):
            df = pd.DataFrame(report["competitor_analysis"]["kpi_comparison"])
            path = self.output_dir / f"{prefix}_competitor_comparison.csv"
            df.to_csv(path, index=False, encoding="utf-8-sig")
            output_paths.append(path)

        if report.get("predictions"):
            df = pd.DataFrame([
                {k: v for k, v in p.items() if k != "predicted_daily_series"}
                for p in report["predictions"]
            ])
            path = self.output_dir / f"{prefix}_predictions.csv"
            df.to_csv(path, index=False, encoding="utf-8-sig")
            output_paths.append(path)

        return output_paths

    def generate_full_report(self,
                             box_office_df: pd.DataFrame,
                             sessions_df: Optional[pd.DataFrame] = None,
                             target_movies: Optional[List[str]] = None,
                             predictions: Optional[List] = None,
                             report_name: str = "box_office_analysis") -> Dict[str, Path]:
        report_data = self.generate_summary_report(box_office_df, sessions_df, target_movies, predictions)

        txt_path = self.save_report_txt(report_data, f"{report_name}.txt")
        csv_paths = self.save_report_csv(report_data, report_name)

        return {
            "summary_report": txt_path,
            "csv_reports": csv_paths,
            "report_data": report_data
        }
