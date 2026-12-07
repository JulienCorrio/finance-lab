"""Optional local inference with the open-source Kronos market model."""
from __future__ import annotations

import random
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
KRONOS_ROOT = PROJECT_ROOT / "vendor" / "Kronos"
KRONOS_MODEL_REVISION = "f4e68697d9d5aed55cef5c96aabc3376bcad9f81"
KRONOS_TOKENIZER_REVISION = "26966d0035065a0cae0ebad7af8ece35bc1fb51c"
KRONOS_MAX_CONTEXT = 2048
_PREDICTION_LOCK = Lock()


class KronosUnavailableError(RuntimeError):
    """Raised when the optional Kronos code or model dependencies are missing."""


@lru_cache(maxsize=1)
def load_predictor() -> tuple[Any, str]:
    """Load the small pretrained model and return it with its compute device."""
    if not (KRONOS_ROOT / "model").is_dir():
        raise KronosUnavailableError(
            "Le module Kronos n'est pas installé. Dans le Terminal, lancez « python install_kronos.py » depuis le dossier du projet."
        )
    if str(KRONOS_ROOT) not in sys.path:
        sys.path.insert(0, str(KRONOS_ROOT))
    try:
        import torch
        from model import Kronos, KronosPredictor, KronosTokenizer
    except ImportError as exc:
        raise KronosUnavailableError(
            "Les dépendances de Kronos sont absentes. Activez l'environnement du projet puis lancez « python install_kronos.py »."
        ) from exc

    if torch.cuda.is_available():
        device = "cuda:0"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    try:
        tokenizer = KronosTokenizer.from_pretrained(
            "NeoQuasar/Kronos-Tokenizer-2k", revision=KRONOS_TOKENIZER_REVISION
        )
        model = Kronos.from_pretrained("NeoQuasar/Kronos-mini", revision=KRONOS_MODEL_REVISION)
        model = model.to(device)
        predictor = KronosPredictor(model, tokenizer, max_context=KRONOS_MAX_CONTEXT, device=device)
        return predictor, device
    except Exception as exc:
        raise KronosUnavailableError(
            f"Chargement du modèle Kronos impossible. Vérifiez la connexion Internet au premier chargement : {exc}"
        ) from exc


def forecast_ohlcv(
    prices: pd.DataFrame,
    predictor: Any,
    horizon: int,
    context_length: int = 400,
    seed: int = 42,
    sample_count: int = 20,
    calendar_name: str | None = None,
) -> pd.DataFrame:
    """Forecast daily OHLCV bars, using the official Kronos predictor interface."""
    if not 1 <= horizon <= 120:
        raise ValueError("L'horizon Kronos doit être compris entre 1 et 120 séances.")
    if sample_count < 1 or sample_count > 100:
        raise ValueError("Le nombre de tirages Kronos doit être compris entre 1 et 100.")
    columns = ["open", "high", "low", "close", "volume"]
    missing = [column for column in columns[:4] if column not in prices.columns]
    if missing:
        raise ValueError(f"Cours manquants pour Kronos : {', '.join(missing)}.")
    context_length = min(int(context_length), KRONOS_MAX_CONTEXT)
    if context_length < 120:
        raise ValueError("La fenêtre de contexte Kronos doit contenir au moins 120 séances.")
    frame = prices.copy().sort_index().tail(context_length)
    if "volume" not in frame:
        frame["volume"] = 0.0
    frame = frame[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(frame) < 120:
        raise ValueError("Kronos nécessite au moins 120 séances OHLCV valides.")
    x_timestamp = pd.Series(pd.to_datetime(frame.index).tz_localize(None)).reset_index(drop=True)
    last_date = pd.Timestamp(frame.index[-1]).tz_localize(None)
    calendar_note = "jours ouvrés génériques (jours fériés non retirés)"
    if calendar_name:
        try:
            import exchange_calendars as xcals

            calendar = xcals.get_calendar(calendar_name)
            start = (last_date + pd.Timedelta(days=1)).normalize()
            end = (last_date + pd.Timedelta(days=max(horizon * 3, 90))).normalize()
            sessions = pd.DatetimeIndex(calendar.sessions_in_range(start, end))
            # exchange_calendars versions differ on whether session labels carry UTC.
            # Compare date labels in a single timezone-neutral representation.
            if sessions.tz is not None:
                sessions = sessions.tz_localize(None)
            sessions = sessions.normalize()
            sessions = sessions[sessions > last_date.normalize()][:horizon]
            if len(sessions) < horizon:
                raise ValueError("Le calendrier n'a pas fourni assez de séances futures.")
            y_timestamp = pd.Series(pd.DatetimeIndex(sessions).tz_localize(None))
            calendar_note = f"calendrier boursier {calendar_name}"
        except Exception:
            y_timestamp = pd.Series(pd.bdate_range(last_date + pd.offsets.BDay(1), periods=horizon))
            calendar_note = f"jours ouvrés génériques ; calendrier {calendar_name} indisponible"
    else:
        y_timestamp = pd.Series(pd.bdate_range(last_date + pd.offsets.BDay(1), periods=horizon))
    try:
        import torch
    except ImportError as exc:
        raise KronosUnavailableError("PyTorch est requis pour générer la prévision Kronos.") from exc
    with _PREDICTION_LOCK, torch.inference_mode():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if getattr(torch.backends, "cudnn", None) and torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        result = predictor.predict(
            df=frame.reset_index(drop=True),
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=horizon,
            T=1.0,
            top_p=0.9,
            verbose=False,
            sample_count=sample_count,
        )
    forecast = pd.DataFrame(result).copy()
    forecast.index = pd.to_datetime(forecast.index, errors="coerce")
    forecast = forecast.loc[forecast.index.notna()]
    if len(forecast) != horizon or not set(columns[:4]).issubset(forecast) or not np.isfinite(forecast[columns[:4]]).all().all():
        raise ValueError("Kronos n'a pas renvoyé les chandeliers attendus.")
    forecast.attrs["calendar_note"] = calendar_note
    return forecast
