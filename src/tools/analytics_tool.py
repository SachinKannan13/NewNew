from __future__ import annotations

from typing import Any

import pandas as pd

from src.tools.base import BaseTool, ToolResult


class AnalyticsTool(BaseTool):
    name = "analytics"

    async def run(self, payload: dict[str, Any]) -> ToolResult:
        result_df = payload.get("result_df")
        if result_df is None:
            result_df = pd.DataFrame()

        if result_df.empty:
            return ToolResult(
                name=self.name,
                success=True,
                output={"analytics_text": "No analytics available."},
            )

        parts = []
        numeric_cols = result_df.select_dtypes(include=["number"]).columns.tolist()
        if numeric_cols:
            col = numeric_cols[0]
            desc = result_df[col].describe()
            parts.append(
                f"{col}: min={desc.get('min', 0):.2f}, max={desc.get('max', 0):.2f}, "
                f"avg={desc.get('mean', 0):.2f}, std={desc.get('std', 0):.2f}"
            )

            if len(numeric_cols) > 1:
                c1, c2 = numeric_cols[:2]
                corr = result_df[[c1, c2]].corr().iloc[0, 1]
                parts.append(f"Correlation between {c1} and {c2}: {corr:.2f}")

            series = result_df[col]
            threshold_hi = series.mean() + 2 * series.std()
            anomalies = result_df[series > threshold_hi]
            if not anomalies.empty:
                parts.append(f"Detected {len(anomalies)} high-value anomalies in {col}.")

        text = " | ".join(parts) if parts else "No numeric analytics could be derived."
        return ToolResult(name=self.name, success=True, output={"analytics_text": text})
