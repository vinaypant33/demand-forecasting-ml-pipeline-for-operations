"""The end-to-end run: backtest every candidate, pick the best, forecast, write outputs."""
from __future__ import annotations

import logging

import pandas as pd

from .backtest import backtest, fit_model, leaderboard
from .forecast import recursive_forecast
from .intervals import apply_intervals, coverage, fit_intervals
from .io import future_frame, load_history
from .metrics import by_group
from .outputs import new_run_dir, write_run

log = logging.getLogger("dfp")


def run(cfg: dict, promo_plan: pd.DataFrame | None = None, write: bool = True) -> dict:
    history = load_history(cfg["data"])
    log.info("loaded %d rows, %s to %s", len(history), history["date"].min().date(),
             history["date"].max().date())

    preds = backtest(history, cfg["models"], cfg["horizon"], cfg["folds"], cfg["params"])
    board = leaderboard(preds)
    best = board.loc[0, "model"]
    log.info("backtest leaderboard:\n%s", board.to_string(index=False))

    best_preds = preds[preds["model"] == best]
    lower, upper = cfg["interval"]
    table = fit_intervals(best_preds, lower, upper)
    hit_rate = coverage(best_preds, lower, upper) if cfg["folds"] > 1 else None

    model, categories = fit_model(best, history, cfg["params"].get(best))
    future = future_frame(history, cfg["horizon"], promo_plan)
    forecast = recursive_forecast(model, history, future, categories)
    forecast = apply_intervals(forecast, table, history["date"].max())

    result = {
        "history": history,
        "backtest": preds,
        "leaderboard": board,
        "by_site": by_group(best_preds, ["site"]),
        "intervals": table,
        "forecast": forecast,
        "model": model,
        "summary": {
            "best_model": best,
            "best_wape": float(board.loc[0, "wape"]),
            "interval_coverage_last_fold": hit_rate,
            "forecast_start": str(future["date"].min().date()),
            "forecast_end": str(future["date"].max().date()),
        },
    }
    if write:
        run_dir = new_run_dir(cfg["output_dir"])
        write_run(run_dir, config=cfg, history=history, model=model, summary=result["summary"],
                  tables={"forecast": forecast, "leaderboard": board, "by_site": result["by_site"],
                          "intervals": table, "backtest": preds})
        result["run_dir"] = run_dir
        log.info("wrote %s", run_dir)
    return result
