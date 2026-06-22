import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta


@dataclass
class BoxOfficePrediction:
    movie_name: str
    predicted_opening_day: float = 0.0
    predicted_opening_weekend: float = 0.0
    predicted_total_box_office: float = 0.0
    prediction_confidence: float = 0.0
    lower_bound: float = 0.0
    upper_bound: float = 0.0
    prediction_method: str = "stub"
    features_used: Dict[str, float] = field(default_factory=dict)
    predicted_daily_series: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "movie_name": self.movie_name,
            "predicted_opening_day": round(self.predicted_opening_day, 2),
            "predicted_opening_weekend": round(self.predicted_opening_weekend, 2),
            "predicted_total_box_office": round(self.predicted_total_box_office, 2),
            "prediction_confidence": round(self.prediction_confidence, 4),
            "lower_bound": round(self.lower_bound, 2),
            "upper_bound": round(self.upper_bound, 2),
            "prediction_method": self.prediction_method,
            "features_used": self.features_used,
            "predicted_daily_series": [round(x, 2) for x in self.predicted_daily_series]
        }


class BoxOfficePredictor:
    OPENING_DAY_MULTIPLIERS = {
        "low_budget": {"opening_day": 0.15, "opening_weekend": 0.40, "confidence": 0.55},
        "mid_budget": {"opening_day": 0.12, "opening_weekend": 0.35, "confidence": 0.65},
        "high_budget": {"opening_day": 0.10, "opening_weekend": 0.30, "confidence": 0.75},
        "blockbuster": {"opening_day": 0.08, "opening_weekend": 0.25, "confidence": 0.85}
    }

    DECAY_CURVE = [1.0, 0.85, 0.72, 0.60, 0.52, 0.48, 0.45,
                   0.38, 0.32, 0.27, 0.23, 0.20, 0.17, 0.15,
                   0.13, 0.11, 0.10, 0.08, 0.07, 0.06, 0.05,
                   0.04, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01]

    WEEKEND_BOOST = {0: 1.0, 1: 1.0, 2: 1.1, 3: 1.2, 4: 1.5, 5: 1.8, 6: 1.6}

    def __init__(self):
        self.historical_data: Optional[pd.DataFrame] = None

    def _classify_movie(self, estimated_budget: Optional[float] = None,
                        production_scale: str = "mid") -> str:
        if estimated_budget:
            if estimated_budget < 50000000:
                return "low_budget"
            elif estimated_budget < 200000000:
                return "mid_budget"
            elif estimated_budget < 500000000:
                return "high_budget"
            else:
                return "blockbuster"
        return production_scale

    def predict_from_pre_sales(self,
                               movie_name: str,
                               pre_sales_amount: float,
                               pre_sales_days: int = 7,
                               estimated_budget: Optional[float] = None,
                               production_scale: str = "mid",
                               release_date: Optional[date] = None) -> BoxOfficePrediction:
        movie_type = self._classify_movie(estimated_budget, production_scale)
        multipliers = self.OPENING_DAY_MULTIPLIERS[movie_type]

        pre_sales_to_opening_ratio = 0.35 if production_scale in ["high", "blockbuster"] else 0.25
        predicted_opening_day = pre_sales_amount / pre_sales_to_opening_ratio

        weekly_multiplier = 2.8 if release_date and release_date.weekday() >= 5 else 2.5
        predicted_opening_weekend = predicted_opening_day * weekly_multiplier

        total_to_opening_ratio = 8.0 if movie_type == "blockbuster" else (
            6.5 if movie_type == "high_budget" else (
                5.0 if movie_type == "mid_budget" else 3.5
            )
        )
        predicted_total = predicted_opening_day * total_to_opening_ratio

        confidence = min(0.9, multipliers["confidence"] + (pre_sales_days / 30) * 0.1)
        margin = 0.3 * (1 - confidence)

        daily_series = self._generate_daily_series(
            predicted_opening_day, release_date or date.today()
        )

        return BoxOfficePrediction(
            movie_name=movie_name,
            predicted_opening_day=predicted_opening_day,
            predicted_opening_weekend=predicted_opening_weekend,
            predicted_total_box_office=predicted_total,
            prediction_confidence=confidence,
            lower_bound=predicted_total * (1 - margin),
            upper_bound=predicted_total * (1 + margin),
            prediction_method="pre_sales_stub",
            features_used={
                "pre_sales_amount": pre_sales_amount,
                "pre_sales_days": pre_sales_days,
                "movie_type": movie_type,
                "pre_sales_to_opening_ratio": pre_sales_to_opening_ratio,
                "total_to_opening_ratio": total_to_opening_ratio
            },
            predicted_daily_series=daily_series
        )

    def predict_from_screen_share(self,
                                  movie_name: str,
                                  opening_screen_share: float,
                                  total_daily_sessions: int,
                                  avg_ticket_price: float = 35.0,
                                  avg_seats_per_hall: int = 120,
                                  estimated_occupancy: float = 0.45,
                                  production_scale: str = "mid") -> BoxOfficePrediction:
        predicted_opening_day = (
            total_daily_sessions * opening_screen_share
            * avg_seats_per_hall * estimated_occupancy * avg_ticket_price
        )

        movie_type = self._classify_movie(production_scale=production_scale)
        multipliers = self.OPENING_DAY_MULTIPLIERS[movie_type]

        weekly_multiplier = 2.6
        predicted_opening_weekend = predicted_opening_day * weekly_multiplier

        total_to_opening_ratio = 7.0 if movie_type in ["high_budget", "blockbuster"] else 5.0
        predicted_total = predicted_opening_day * total_to_opening_ratio

        confidence = multipliers["confidence"]
        margin = 0.35 * (1 - confidence)

        return BoxOfficePrediction(
            movie_name=movie_name,
            predicted_opening_day=predicted_opening_day,
            predicted_opening_weekend=predicted_opening_weekend,
            predicted_total_box_office=predicted_total,
            prediction_confidence=confidence,
            lower_bound=predicted_total * (1 - margin),
            upper_bound=predicted_total * (1 + margin),
            prediction_method="screen_share_stub",
            features_used={
                "opening_screen_share": opening_screen_share,
                "total_daily_sessions": total_daily_sessions,
                "avg_ticket_price": avg_ticket_price,
                "avg_seats_per_hall": avg_seats_per_hall,
                "estimated_occupancy": estimated_occupancy,
                "total_to_opening_ratio": total_to_opening_ratio
            }
        )

    def predict_from_comparables(self,
                                 movie_name: str,
                                 comparable_movies: List[Dict[str, float]],
                                 similarity_score: float = 0.7) -> BoxOfficePrediction:
        if not comparable_movies:
            return BoxOfficePrediction(movie_name=movie_name)

        opening_days = [m.get("opening_day", 0) for m in comparable_movies if "opening_day" in m]
        opening_weekends = [m.get("opening_weekend", 0) for m in comparable_movies if "opening_weekend" in m]
        totals = [m.get("total_box_office", 0) for m in comparable_movies if "total_box_office" in m]
        weights = [m.get("weight", 1.0) for m in comparable_movies]

        if weights and len(weights) == len(comparable_movies):
            total_weight = sum(weights)
            norm_weights = [w / total_weight for w in weights]

            pred_opening_day = sum(o * w for o, w in zip(opening_days, norm_weights)) if opening_days else 0
            pred_opening_weekend = sum(o * w for o, w in zip(opening_weekends, norm_weights)) if opening_weekends else 0
            pred_total = sum(t * w for t, w in zip(totals, norm_weights)) if totals else 0
        else:
            pred_opening_day = np.mean(opening_days) if opening_days else 0
            pred_opening_weekend = np.mean(opening_weekends) if opening_weekends else 0
            pred_total = np.mean(totals) if totals else 0

        similarity_factor = 0.5 + similarity_score * 0.5
        confidence = min(0.85, similarity_score * 0.9)
        margin = 0.3 * (1 - similarity_score)

        return BoxOfficePrediction(
            movie_name=movie_name,
            predicted_opening_day=pred_opening_day,
            predicted_opening_weekend=pred_opening_weekend,
            predicted_total_box_office=pred_total,
            prediction_confidence=confidence,
            lower_bound=pred_total * (1 - margin),
            upper_bound=pred_total * (1 + margin),
            prediction_method="comparable_stub",
            features_used={
                "similarity_score": similarity_score,
                "comparable_count": len(comparable_movies),
                "similarity_factor": similarity_factor
            }
        )

    def _generate_daily_series(self, opening_day: float, release_date: date) -> List[float]:
        daily = []
        current_total = 0.0
        for day_idx, decay in enumerate(self.DECAY_CURVE):
            current_date = release_date + timedelta(days=day_idx)
            weekday = current_date.weekday()
            weekend_factor = self.WEEKEND_BOOST.get(weekday, 1.0)
            day_box_office = opening_day * decay * weekend_factor
            daily.append(day_box_office)
            current_total += day_box_office
        return daily

    def quick_stub_prediction(self, movie_name: str,
                              opening_day_estimate: float) -> BoxOfficePrediction:
        predicted_weekend = opening_day_estimate * 2.7
        predicted_total = opening_day_estimate * 6.0

        return BoxOfficePrediction(
            movie_name=movie_name,
            predicted_opening_day=opening_day_estimate,
            predicted_opening_weekend=predicted_weekend,
            predicted_total_box_office=predicted_total,
            prediction_confidence=0.5,
            lower_bound=predicted_total * 0.6,
            upper_bound=predicted_total * 1.4,
            prediction_method="quick_stub",
            features_used={
                "opening_day_estimate": opening_day_estimate,
                "weekend_multiplier": 2.7,
                "total_multiplier": 6.0
            }
        )

    @staticmethod
    def format_prediction(pred: BoxOfficePrediction) -> str:
        return (
            f"【{pred.movie_name}】票房预测 (方法: {pred.prediction_method})\n"
            f"  首日预测: {pred.predicted_opening_day/10000:.1f}万元\n"
            f"  首周末预测: {pred.predicted_opening_weekend/10000:.1f}万元\n"
            f"  总票房预测: {pred.predicted_total_box_office/10000:.1f}万元\n"
            f"  预测区间: {pred.lower_bound/10000:.1f}万 ~ {pred.upper_bound/10000:.1f}万元\n"
            f"  置信度: {pred.prediction_confidence*100:.1f}%"
        )
