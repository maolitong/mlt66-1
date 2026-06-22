import pandas as pd
import sys
from pathlib import Path
from datetime import date


def main():
    print("=" * 70)
    print("电影票房与影院排片分析系统")
    print("=" * 70)
    print()

    from config import config
    from data.sample_generator import SampleDataGenerator
    from etl.box_office_etl import BoxOfficeETL
    from metrics.box_office_metrics import BoxOfficeMetrics
    from analysis.comparison_analysis import CompetitorAnalysis, DrillDownAnalysis
    from visualization.box_office_visualizer import BoxOfficeVisualizer
    from prediction.box_office_predictor import BoxOfficePredictor
    from report.report_generator import ReportGenerator

    print("[1/7] 生成示例数据...")
    generator = SampleDataGenerator(seed=42)
    data = generator.generate_all()
    bo_df_raw = data["box_office_df"]
    sessions_df = data["sessions_df"]
    print()

    print("[2/7] ETL数据处理...")
    etl = BoxOfficeETL()
    bo_df = etl.process_pipeline(bo_df_raw)
    print(f"  处理后数据: {len(bo_df)} 条记录")
    print(f"  日期范围: {bo_df['date'].min()} ~ {bo_df['date'].max()}")
    processed_path = etl.save_processed(bo_df, "processed_box_office.pkl")
    print(f"  已保存至: {processed_path}")
    print()

    print("[3/7] 计算核心指标...")
    metrics = BoxOfficeMetrics()

    daily_metrics = metrics.calculate_daily_box_office(bo_df)
    movie_daily = metrics.calculate_movie_daily_metrics(bo_df)
    movie_rankings = metrics.calculate_movie_rankings(bo_df, top_n=10)
    df_with_share = metrics.calculate_screen_share_deviation(bo_df)
    cumulative = metrics.calculate_cumulative_metrics(movie_daily, value_col="daily_box_office")

    total_bo = bo_df["box_office"].sum()
    print(f"  总票房: {total_bo / 10000:.1f}万元")
    print(f"  在映影片: {bo_df['movie_name'].nunique()}部")
    print(f"  Top 3 影片:")
    for _, row in movie_rankings.head(3).iterrows():
        print(f"    - {row['movie_name']}: {row['total_box_office'] / 10000:.1f}万元")

    if not sessions_df.empty:
        gh_metrics = metrics.calculate_golden_hour_metrics(sessions_df)
        key_metrics = metrics.calculate_key_session_metrics(sessions_df)
        print(f"  黄金时段场次占比: {gh_metrics['golden_hour_sessions_ratio'] * 100:.1f}%")
        print(f"  密钥场票房占比: {key_metrics['key_sessions_box_office_ratio'] * 100:.1f}%")
    print()

    print("[4/7] 对比分析...")
    target_movies = ["流浪地球3", "哪吒之魔童闹海", "唐人街探案4", "满江红2"]

    competitor = CompetitorAnalysis()
    comp_kpi = competitor.compare_kpi(bo_df, target_movies)
    print(f"  竞对对比（{', '.join(target_movies)}）:")
    for _, row in comp_kpi.iterrows():
        print(f"    - {row['movie_name']}: 总票房{row['total_box_office'] / 10000:.1f}万, 场均{row['avg_audience_per_session']:.1f}人")

    drilldown = DrillDownAnalysis()
    city_analysis = drilldown.by_city(bo_df)
    chain_analysis = drilldown.by_cinema_chain(bo_df)
    print(f"  城市票房Top 3:")
    for _, row in city_analysis.head(3).iterrows():
        print(f"    - {row['city']}: {row['total_box_office'] / 10000:.1f}万 ({row['city_bo_share'] * 100:.1f}%)")
    print()

    print("[5/7] 生成可视化图表...")
    visualizer = BoxOfficeVisualizer()

    chart_paths = []
    chart_paths.append(visualizer.plot_daily_box_office_trend(daily_metrics))
    chart_paths.append(visualizer.plot_movie_box_office_comparison(bo_df, value_col="box_office"))
    chart_paths.append(visualizer.plot_screen_vs_box_office_share(df_with_share))
    chart_paths.append(visualizer.plot_city_box_office_distribution(bo_df, value_col="box_office"))
    chart_paths.append(visualizer.plot_occupancy_rate_analysis(movie_daily))

    if not sessions_df.empty:
        chart_paths.append(visualizer.plot_time_slot_distribution(sessions_df))

    chart_paths.append(visualizer.plot_competitor_daily_comparison(movie_daily, target_movies))
    chart_paths.append(visualizer.plot_cinema_chain_comparison(bo_df, value_col="box_office"))

    valid_charts = [p for p in chart_paths if p and p.exists()]
    print(f"  已生成 {len(valid_charts)} 个图表:")
    for p in valid_charts:
        print(f"    - {p.name}")
    print()

    print("[6/7] 票房预测...")
    predictor = BoxOfficePredictor()

    predictions = []
    predictions.append(predictor.predict_from_pre_sales(
        "流浪地球3", pre_sales_amount=80000000, pre_sales_days=10,
        production_scale="blockbuster", release_date=date(2026, 2, 1)
    ))
    predictions.append(predictor.predict_from_screen_share(
        "哪吒之魔童闹海", opening_screen_share=0.28,
        total_daily_sessions=300000, production_scale="blockbuster"
    ))
    predictions.append(predictor.quick_stub_prediction("唐人街探案4", 50000000))
    predictions.append(predictor.predict_from_comparables(
        "满江红2",
        comparable_movies=[
            {"opening_day": 40000000, "opening_weekend": 120000000, "total_box_office": 450000000, "weight": 0.6},
            {"opening_day": 35000000, "opening_weekend": 100000000, "total_box_office": 380000000, "weight": 0.4},
        ],
        similarity_score=0.8
    ))

    for pred in predictions:
        print(predictor.format_prediction(pred))
        print()

    print("[7/7] 生成分析报告...")
    reporter = ReportGenerator()
    report_result = reporter.generate_full_report(
        box_office_df=bo_df,
        sessions_df=sessions_df,
        target_movies=target_movies,
        predictions=predictions,
        report_name="box_office_analysis"
    )

    print(f"  文本报告: {report_result['summary_report']}")
    print(f"  CSV数据报告: {len(report_result['csv_reports'])}个文件")
    for p in report_result["csv_reports"]:
        print(f"    - {p.name}")
    print()

    print("=" * 70)
    print("分析完成！输出目录:")
    print(f"  图表: {config.VISUALIZATION_DIR}")
    print(f"  报告: {config.REPORT_DIR}")
    print(f"  处理数据: {config.PROCESSED_DATA_DIR}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
