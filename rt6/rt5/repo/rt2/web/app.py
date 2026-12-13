#!/usr/bin/env python3
"""Веб-дашборд системы обнаружения аномалий.

Запуск:
    python web/app.py
    python web/app.py --data data/telemetry.csv --port 5000

Приложение работает локально, анализирует CSV-файл с телеметрией и
предоставляет REST API для онлайн-проверки отдельных окон.
"""
from __future__ import annotations

import argparse
import io
import json
import socket
import sys
import threading
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

from src.data import (
    ALL_FEATURES,
    FEATURES,
    TIME_FEATURES,
    add_time_features,
)
from src.detect import (
    compute_scores_with_features,
    load_model_bundle,
    select_threshold,
    top_features_labels,
)
from src.metrics import adjusted_point_metrics, event_metrics, predicted_episodes

APP_VERSION = "1.0.0"

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
STATE: dict = {}
STATE_LOCK = threading.RLock()
MODEL_PATH: Path = BASE_DIR / "models" / "model.pt"
REPORTS_DIR: Path = BASE_DIR / "reports"
_MODEL_BUNDLE: dict | None = None

METRIC_LABELS = {
    "cpu_percent": "CPU, %",
    "memory_mb": "Память, МБ",
    "latency_p95_ms": "Latency p95, мс",
    "request_rate_rps": "Запросы, rps",
    "error_rate_pct": "Ошибки, %",
    "queue_size": "Очередь, шт.",
    "disk_io_mbs": "Диск I/O, МБ/с",
    "gc_pause_ms": "GC-паузы, мс",
    "thread_pool_busy_pct": "Занятость пула, %",
    "network_kb_s": "Сеть, КБ/с",
    "hour_sin": "Время суток (sin)",
    "hour_cos": "Время суток (cos)",
    "is_weekend": "Выходной",
}

QUALITY_IMAGES = [
    ("score_timeline", "Оценка аномальности во времени", "score_timeline.png"),
    ("roc_pr", "ROC- и PR-кривые", "roc_pr_curves.png"),
    ("confusion", "Матрица ошибок", "confusion_matrix.png"),
    ("distribution", "Распределение ошибок реконструкции", "score_distribution.png"),
    ("metric_timeline", "Ключевые метрики телеметрии", "metric_timeline.png"),
    ("training", "История обучения модели", "training_history.png"),
]


def _default_metrics() -> list[dict]:
    return [{"key": name, "label": METRIC_LABELS.get(name, name)} for name in FEATURES]


def _state_df() -> pd.DataFrame | None:
    """Снимок текущего DataFrame под блокировкой (защита от гонок STATE)."""
    with STATE_LOCK:
        return STATE.get("df")


def _summary_window(summary: dict | None = None) -> int:
    if summary is None:
        with STATE_LOCK:
            data = STATE.get("summary")
    else:
        data = summary
    try:
        window = int((data or {}).get("window", 30))
    except (TypeError, ValueError):
        window = 30
    return max(window, 1)


def _threshold() -> float | None:
    with STATE_LOCK:
        summary = STATE.get("summary") or {}
        df = STATE.get("df")
    value = summary.get("threshold")
    if value is None:
        if df is not None and "threshold" in df.columns:
            values = pd.to_numeric(df["threshold"], errors="coerce").dropna()
            if len(values):
                value = float(values.iloc[0])
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _get_model() -> dict:
    """Лениво загружает чекпоинт модели для онлайн-обнаружения."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Файл модели не найден: {MODEL_PATH}")
        _MODEL_BUNDLE = load_model_bundle(MODEL_PATH)
    return _MODEL_BUNDLE


def prepare_telemetry(
    df: pd.DataFrame, summary: dict, labeled: bool
) -> pd.DataFrame:
    """Приводит столбцы к стандартному виду, при необходимости считает оценки."""
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if "is_anomaly" not in df.columns:
        df["is_anomaly"] = 0
    if "anomaly_type" not in df.columns:
        df["anomaly_type"] = ""
    if "anomaly_id" not in df.columns:
        df["anomaly_id"] = -1
    if "service" not in df.columns:
        df["service"] = "service-1"
    if "top_features" not in df.columns:
        df["top_features"] = ""

    if "score" not in df.columns:
        bundle = _get_model()
        df = add_time_features(df)
        scores, feature_errors = compute_scores_with_features(df, bundle)
        df["score"] = scores
        df["top_features"] = top_features_labels(
            feature_errors[:, : len(FEATURES)], FEATURES
        )
        labels = df["is_anomaly"].to_numpy(dtype=np.int64)
        threshold, method = select_threshold(scores, labels, mode="auto")
        stored_threshold = summary.get("threshold")
        if stored_threshold is not None:
            try:
                stored_threshold = float(stored_threshold)
            except (TypeError, ValueError):
                stored_threshold = None
        if stored_threshold is not None and np.isfinite(stored_threshold):
            threshold = stored_threshold
            method = str(summary.get("threshold_method", "manual"))
        df["threshold"] = threshold
        df["is_anomaly_pred"] = (
            np.isfinite(df["score"]) & (df["score"] >= threshold)
        ).astype(int)
        summary.setdefault("threshold", threshold)
        summary.setdefault("threshold_method", method)
        summary.setdefault("window", int(bundle["window"]))
        summary.setdefault("model_arch", bundle["arch"])
    else:
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
        if "is_anomaly_pred" not in df.columns:
            try:
                threshold = float(summary.get("threshold"))
            except (TypeError, ValueError):
                threshold = None
            if threshold is None and "threshold" in df.columns:
                values = pd.to_numeric(df["threshold"], errors="coerce").dropna()
                threshold = float(values.iloc[0]) if len(values) else None
            df["is_anomaly_pred"] = (
                np.isfinite(df["score"]) & (df["score"] >= threshold)
            ).astype(int) if threshold is not None else 0

    if "is_anomaly_pred" not in df.columns:
        df["is_anomaly_pred"] = 0
    if "threshold" not in df.columns:
        df["threshold"] = float(summary.get("threshold", 0.0) or 0.0)
    return df


def _load_frame(path: str | Path) -> tuple[pd.DataFrame, dict, bool]:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    labeled = "is_anomaly" in df.columns
    summary: dict = {}
    summary_path = Path(path).parent / "summary.json"
    if summary_path.exists():
        try:
            with open(summary_path, encoding="utf-8") as handle:
                summary = json.load(handle)
        except (OSError, json.JSONDecodeError):
            summary = {}
    df = prepare_telemetry(df, summary, labeled)
    return df, summary, labeled


def load_data(path: str | Path) -> None:
    df, summary, labeled = _load_frame(path)
    with STATE_LOCK:
        STATE["df"] = df
        STATE["summary"] = summary
        STATE["labeled"] = labeled
        STATE["source"] = Path(path).name
        STATE["metrics"] = _default_metrics()


def _metrics(df: pd.DataFrame) -> dict:
    window = _summary_window()
    part = df
    if "split" in df.columns and (df["split"] == "test").any():
        part = df[df["split"] == "test"]
    part = part.dropna(subset=["score"])
    if part.empty:
        return {}
    if not STATE.get("labeled", True):
        return {
            "labeled": False,
            "points": int(len(part)),
            "predicted_anomalies": int(part["is_anomaly_pred"].sum()),
            "episodes": len(predicted_episodes(part)),
        }
    adjusted = adjusted_point_metrics(part, window)
    events = event_metrics(part, window)
    return {
        **adjusted,
        "labeled": True,
        "points": int(len(part)),
        "true_anomalies": int(part["is_anomaly"].sum()),
        "predicted_anomalies": int(part["is_anomaly_pred"].sum()),
        "false_positives": adjusted.get("fp", 0),
        "detected_events": events["detected_events"],
        "total_events": events["total_events"],
        "false_alarm_episodes": events["false_alarm_episodes"],
    }


def _downsample(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    if len(df) <= limit:
        return df
    step = max(1, len(df) // limit)
    base = df.iloc[::step]
    hot = df[(df["is_anomaly_pred"] == 1) | (df["is_anomaly"] == 1)]
    out = pd.concat([base, hot]).drop_duplicates(subset=["timestamp"])
    return out.sort_values("timestamp")


@app.get("/")
def index():
    return render_template(
        "index.html",
        metrics=STATE.get("metrics") or _default_metrics(),
        feature_labels=METRIC_LABELS,
        app_version=APP_VERSION,
    )


@app.get("/api/health")
def api_health():
    return jsonify(
        {
            "status": "ok",
            "app": "anomaly-detector",
            "version": APP_VERSION,
            "data_loaded": STATE.get("df") is not None,
            "model_available": MODEL_PATH.exists(),
            "labeled": bool(STATE.get("labeled", False)),
            "source": STATE.get("source", ""),
        }
    )


@app.post("/api/detect")
def api_detect():
    """Онлайн-обнаружение: принимает JSON с новыми точками телеметрии.

    Формат запроса: ``{"rows": [{"timestamp": "...", "cpu_percent": ..., ...}]}``.
    Возвращает ошибку реконструкции и флаг аномальности для каждой точки.
    """
    payload = request.get_json(silent=True) or {}
    rows = payload.get("rows") or payload.get("data")
    if not isinstance(rows, list) or not rows:
        return jsonify({"error": "Ожидается JSON вида {\"rows\": [...]}"}), 400

    try:
        bundle = _get_model()
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    window = int(bundle["window"])

    try:
        df = pd.DataFrame(rows)
        missing = {"timestamp", *FEATURES} - set(df.columns)
        if missing:
            return jsonify({"error": "Нет столбцов: " + ", ".join(sorted(missing))}), 400
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if len(df) < window:
            return (
                jsonify(
                    {
                        "error": (
                            f"Нужно не менее {window} последовательных точек, "
                            f"получено {len(df)}"
                        )
                    }
                ),
                400,
            )
        df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
        df[FEATURES] = df[FEATURES].ffill().bfill()
        df = add_time_features(df)
        scores, feature_errors = compute_scores_with_features(df, bundle)
        top = top_features_labels(feature_errors[:, : len(FEATURES)], FEATURES)
    except Exception as exc:  # noqa: BLE001 - возвращаем понятную ошибку клиенту
        return jsonify({"error": f"Не удалось обработать данные: {exc}"}), 400

    threshold = _threshold()
    points = []
    for i, row in enumerate(df.itertuples(index=False)):
        score = None if not np.isfinite(scores[i]) else float(scores[i])
        points.append(
            {
                "t": row.timestamp.isoformat(),
                "s": score,
                "p": int(
                    score is not None and threshold is not None and score >= threshold
                ),
                "f": top[i],
            }
        )
    return jsonify(
        {
            "points": points,
            "threshold": threshold,
            "window": window,
            "features": FEATURES,
        }
    )


@app.get("/api/summary")
def api_summary():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "app": "anomaly-detector", "version": APP_VERSION})
    metrics = _metrics(df)
    summary = STATE.get("summary", {})
    return jsonify(
        {
            **metrics,
            "loaded": True,
            "labeled": bool(STATE.get("labeled", False)),
            "source": STATE.get("source", ""),
            "threshold": _threshold(),
            "threshold_method": summary.get("threshold_method"),
            "model_arch": summary.get("model_arch"),
            "window": _summary_window(),
            "period": [
                df["timestamp"].min().isoformat(),
                df["timestamp"].max().isoformat(),
            ],
            "service": str(df["service"].iloc[0]) if "service" in df else "",
        }
    )


@app.get("/api/series")
def api_series():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "points": [], "threshold": None})

    metric = request.args.get("metric", "cpu_percent")
    if metric not in FEATURES:
        metric = "cpu_percent"
    range_key = request.args.get("range", "all")
    part = df
    start = request.args.get("start")
    end = request.args.get("end")
    if start and end:
        try:
            start_ts = pd.to_datetime(start)
            end_ts = pd.to_datetime(end)
            part = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)]
        except (TypeError, ValueError):
            part = df
    elif range_key in ("24h", "72h"):
        hours = 24 if range_key == "24h" else 72
        cutoff = df["timestamp"].max() - pd.Timedelta(hours=hours)
        part = df[df["timestamp"] >= cutoff]

    limit = min(max(int(request.args.get("limit", 1500)), 100), 5000)
    part = _downsample(part, limit)

    points = [
        {
            "t": row.timestamp.isoformat(),
            "v": None
            if pd.isna(getattr(row, metric))
            else round(float(getattr(row, metric)), 3),
            "s": None if pd.isna(row.score) else float(row.score),
            "p": int(row.is_anomaly_pred),
            "y": int(row.is_anomaly),
        }
        for row in part.itertuples(index=False)
    ]
    return jsonify(
        {
            "loaded": True,
            "metric": metric,
            "label": METRIC_LABELS.get(metric, metric),
            "range": range_key,
            "points": points,
            "threshold": _threshold(),
        }
    )


@app.get("/api/anomalies")
def api_anomalies():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "events": [], "total": 0})

    episodes = predicted_episodes(df, gap_minutes=5, min_points=3)
    events: list[dict] = []
    for episode in episodes:
        window = df[(df["timestamp"] >= episode["start"]) & (df["timestamp"] <= episode["end"])]
        true_types = window.loc[window["is_anomaly"] == 1, "anomaly_type"]
        type_str = str(true_types.mode().iloc[0]) if len(true_types) else ""
        top_features = ""
        if "top_features" in window.columns:
            non_empty = window["top_features"].dropna().astype(str)
            non_empty = non_empty[non_empty.str.strip() != ""]
            if len(non_empty):
                top_features = str(non_empty.mode().iloc[0])
        events.append(
            {
                "start": episode["start"].isoformat(),
                "end": episode["end"].isoformat(),
                "duration_min": round(
                    (episode["end"] - episode["start"]).total_seconds() / 60.0, 1
                ),
                "max_score": round(float(episode["max_score"]), 6),
                "points": int(episode["points"]),
                "true_type": type_str,
                "top_features": top_features,
                "confirmed": bool(type_str) if STATE.get("labeled") else None,
            }
        )
    events.sort(key=lambda item: item["max_score"], reverse=True)
    return jsonify({"loaded": True, "events": events[:100], "total": len(events)})


@app.get("/api/quality")
def api_quality():
    """Метрики и графики, сформированные скриптом evaluate.py."""
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        return jsonify(
            {
                "available": False,
                "reason": "Отчёт ещё не сформирован. Выполните python evaluate.py.",
            }
        )
    try:
        with open(metrics_path, encoding="utf-8") as handle:
            metrics = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return jsonify({"available": False, "reason": f"Не удалось прочитать metrics.json: {exc}"})

    images = [
        {"key": key, "title": title, "url": f"/reports/{filename}"}
        for key, title, filename in QUALITY_IMAGES
        if (REPORTS_DIR / filename).exists()
    ]
    return jsonify(
        {
            "available": True,
            "metrics": metrics,
            "images": images,
            "report_url": "/reports/report.md"
            if (REPORTS_DIR / "report.md").exists()
            else None,
        }
    )


@app.get("/api/sample")
def api_sample():
    """Возвращает последние точки текущего ряда для онлайн-проверки."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 400
    try:
        n = int(request.args.get("n", 60))
    except (TypeError, ValueError):
        n = 60
    window = _summary_window()
    n = min(max(n, window), 500)
    part = df.tail(n)
    rows = []
    for row in part[["timestamp", *FEATURES]].itertuples(index=False):
        item = {"timestamp": row.timestamp.strftime("%Y-%m-%dT%H:%M:%S")}
        for name in FEATURES:
            value = getattr(row, name)
            item[name] = None if pd.isna(value) else float(value)
        rows.append(item)
    return jsonify({"rows": rows, "window": window})


@app.post("/api/load")
def api_load():
    """Загружает CSV с телеметрией пользователя и анализирует его моделью.

    Принимает multipart-форму с полем ``file``. Обязательные столбцы:
    ``timestamp`` и признаки телеметрии. Разметка ``is_anomaly`` необязательна.
    """
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "Выберите CSV-файл"}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Ожидается файл .csv"}), 400
    try:
        df = pd.read_csv(file)
    except Exception as exc:  # noqa: BLE001 - причина нужна пользователю
        return jsonify({"error": f"Не удалось прочитать CSV: {exc}"}), 400
    if "timestamp" not in df.columns:
        return jsonify({"error": "В CSV нет столбца timestamp"}), 400
    missing = set(FEATURES) - set(df.columns)
    if missing:
        return jsonify({"error": "Нет столбцов: " + ", ".join(sorted(missing))}), 400
    if "score" not in df.columns and not MODEL_PATH.exists():
        return jsonify({"error": f"Модель не найдена: {MODEL_PATH}"}), 503

    labeled = "is_anomaly" in df.columns
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    present = [name for name in FEATURES if name in df.columns]
    df[present] = df[present].apply(pd.to_numeric, errors="coerce")
    na_before = int(df[present].isna().sum().sum())
    df[present] = df[present].ffill().bfill()
    warnings_list: list[str] = []
    if na_before:
        warnings_list.append(f"Заполнено пропусков: {na_before} (ffill/bfill)")
    diffs = df["timestamp"].sort_values().diff().dropna()
    if len(diffs) and diffs.median() != pd.Timedelta(minutes=1):
        warnings_list.append("Шаг времени отличается от 1 минуты; оценки могут быть неточными")
    if labeled:
        df["is_anomaly"] = (
            pd.to_numeric(df["is_anomaly"], errors="coerce").fillna(0).astype(int)
        )
    window = _summary_window()
    if "score" not in df.columns:
        try:
            window = int(_get_model()["window"])
        except (FileNotFoundError, KeyError):
            window = 30
    if len(df) < window:
        return (
            jsonify(
                {
                    "error": (
                        f"Слишком мало строк: нужно не менее {window} "
                        "последовательных точек"
                    )
                }
            ),
            400,
        )

    summary: dict = {}
    try:
        df = prepare_telemetry(df, summary, labeled)
    except Exception as exc:  # noqa: BLE001 - причина нужна пользователю
        return jsonify({"error": f"Не удалось проанализировать данные: {exc}"}), 400
    with STATE_LOCK:
        STATE["df"] = df
        STATE["summary"] = summary
        STATE["labeled"] = labeled
        STATE["source"] = file.filename
        STATE["metrics"] = _default_metrics()
    return jsonify(
        {
            "points": int(len(df)),
            "labeled": labeled,
            "source": file.filename,
            "threshold": summary.get("threshold"),
            "predicted_anomalies": int(df["is_anomaly_pred"].sum()),
            "warnings": warnings_list,
        }
    )


@app.post("/api/threshold")
def api_threshold():
    """Изменяет порог аномальности и пересчитывает срабатывания."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500
    payload = request.get_json(silent=True) or {}
    try:
        value = float(payload.get("value"))
    except (TypeError, ValueError):
        return jsonify({"error": "Укажите числовой порог"}), 400
    if not np.isfinite(value) or value < 0:
        return jsonify({"error": "Порог должен быть неотрицательным числом"}), 400
    with STATE_LOCK:
        summary = STATE.setdefault("summary", {})
        summary["threshold"] = value
        summary["threshold_method"] = "manual"
        df = df.copy()
        df["threshold"] = value
        df["is_anomaly_pred"] = (
            np.isfinite(df["score"]) & (df["score"] >= value)
        ).astype(int)
        STATE["df"] = df
    return jsonify(
        {
            "threshold": value,
            "predicted_anomalies": int(df["is_anomaly_pred"].sum()),
        }
    )


def _csv_safe(value):
    """Нейтрализует формульные префиксы CSV-инъекций (=, +, -, @) в строковых ячейках."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


@app.get("/api/export")
def api_export():
    """Отдаёт текущие результаты обнаружения в формате CSV."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500
    columns = [
        column
        for column in (
            "timestamp",
            "service",
            *FEATURES,
            *TIME_FEATURES,
            "score",
            "is_anomaly",
            "is_anomaly_pred",
            "threshold",
            "split",
            "anomaly_type",
            "anomaly_id",
            "top_features",
        )
        if column in df.columns
    ]
    out = df[columns].copy()
    for col in ("service", "anomaly_type", "top_features"):
        if col in out.columns:
            out[col] = out[col].map(_csv_safe)
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    stem = Path(str(STATE.get("source", "data.csv"))).stem
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="detections_{stem}.csv"'},
    )


@app.get("/reports/<path:filename>")
def report_file(filename: str):
    """Отдаёт графики и файлы отчёта из каталога reports."""
    allowed = {".png", ".jpg", ".jpeg", ".svg", ".md", ".json", ".csv"}
    if Path(filename).suffix.lower() not in allowed:
        abort(404)
    target = (REPORTS_DIR / filename).resolve()
    if REPORTS_DIR.resolve() not in target.parents and target.parent != REPORTS_DIR.resolve():
        abort(404)
    return send_from_directory(REPORTS_DIR, filename)


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Файл слишком большой (максимум 64 МБ)"}), 413


def _default_data_path() -> Path | None:
    for candidate in (BASE_DIR / "reports" / "detections.csv", BASE_DIR / "data" / "telemetry.csv"):
        if candidate.exists():
            return candidate
    return None


def _free_port(preferred: int) -> int:
    """Возвращает preferred, если он свободен, иначе свободный порт ОС."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def main() -> None:
    global MODEL_PATH
    parser = argparse.ArgumentParser(description="Веб-дашборд аномалий")
    parser.add_argument("--data", default=None, help="CSV с телеметрией или результатами")
    parser.add_argument("--model", default=str(BASE_DIR / "models" / "model.pt"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--open", action="store_true", help="открыть браузер")
    args = parser.parse_args()

    MODEL_PATH = Path(args.model)
    data_path = Path(args.data) if args.data else _default_data_path()
    if data_path and data_path.exists():
        try:
            load_data(data_path)
            print(f"Данные: {data_path} ({len(STATE['df'])} точек)")
        except (ValueError, FileNotFoundError) as exc:
            print(f"Данные не загружены: {exc}")
    else:
        print("Данные не загружены: загрузите CSV в дашборде.")

    port = _free_port(args.port)
    if port != args.port:
        print(f"Порт {args.port} занят, использую свободный порт {port}")
    url = f"http://localhost:{port}"
    print(f"Дашборд: {url}")
    if args.open:
        webbrowser.open(url)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "ВНИМАНИЕ: дашборд слушает", args.host,
            "— доступен из сети, аутентификации нет. Только для доверенной сети.",
        )
    app.run(host=args.host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()