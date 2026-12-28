import pandas as pd
from pathlib import Path

path = Path(__file__).with_name("university_fit.csv")
data = pd.read_csv(path)
weights = {
    "ai_cs_depth_1to5": 30,
    "research_innovation_1to5": 25,
    "industry_ecosystem_1to5": 20,
    "digital_campus_scale_1to5": 15,
    "evidence_transparency_1to5": 10,
}
data["recomputed_score"] = sum(data[column] / 5 * weight for column, weight in weights.items()).round(1)
print(data[["rank", "university", "weighted_score_100", "recomputed_score"]].to_string(index=False))
