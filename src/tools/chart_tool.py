from __future__ import annotations

from typing import Any

import pandas as pd

from src.tools.base import BaseTool, ToolResult


class ChartTool(BaseTool):
    name = "chart"

    async def run(self, payload: dict[str, Any]) -> ToolResult:
        result_df = payload.get("result_df")
        if result_df is None:
            result_df = pd.DataFrame()

        question_type: str = payload.get("question_type", "simple")

        if result_df.empty or len(result_df) < 2:
            return ToolResult(name=self.name, success=True, output={"chart": None})

        cols = result_df.columns.tolist()
        num_cols = result_df.select_dtypes(include=["number"]).columns.tolist()
        if not num_cols:
            return ToolResult(name=self.name, success=True, output={"chart": None})

        y_col = num_cols[0]
        x_col = next((c for c in cols if c != y_col), cols[0])

        chart_type = "bar"
        if question_type in {"trend"}:
            chart_type = "line"
        elif question_type in {"distribution", "breakdown"}:
            chart_type = "pie"

        chart = {
            "type": chart_type,
            "x": x_col,
            "y": y_col,
            "title": f"{y_col} by {x_col}",
            "data": result_df[[x_col, y_col]].head(100).to_dict(orient="records"),
            "image_url": None,
        }
        return ToolResult(name=self.name, success=True, output={"chart": chart})
