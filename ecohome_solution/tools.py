"""
Tools for EcoHome Energy Advisor Agent
"""
import os
import glob
import math
import random
import hashlib
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from models.energy import DatabaseManager

load_dotenv()

# Paths are resolved relative to this file so the tools work no matter
# which directory the notebook / script is started from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCUMENTS_DIR = os.path.join(DATA_DIR, "documents")
VECTORSTORE_DIR = os.path.join(DATA_DIR, "vectorstore")
DB_PATH = os.path.join(DATA_DIR, "energy_data.db")

VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"
# Cosine distance -> relevance score = 1 - distance, always in [0, 1]
CHROMA_COLLECTION_METADATA = {"hnsw:space": "cosine"}

# Initialize database manager
db_manager = DatabaseManager(DB_PATH)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _seeded_rng(*parts: Any) -> random.Random:
    """Deterministic RNG so the same location/date always yields the same mock
    data. This keeps the agent's answers (and the evaluation) reproducible."""
    key = "|".join(str(p).lower().strip() for p in parts)
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
    return random.Random(seed)


def _parse_date(date: Optional[str]) -> datetime:
    if not date:
        return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    return datetime.strptime(date, "%Y-%m-%d")


# Simulated rooftop PV system (matches the ~5 kWh/h peak used in 01_db_setup)
SOLAR_SYSTEM_KW = 5.0
SOLAR_PANEL_EFFICIENCY = 0.0063  # kWh produced per (W/m²) of irradiance for this system

CONDITIONS = {
    #               cloud factor on irradiance, weight, temp offset
    "sunny":         {"irradiance_factor": 1.00, "weight": 0.40, "temp_offset": 2.0},
    "partly_cloudy": {"irradiance_factor": 0.65, "weight": 0.30, "temp_offset": 0.0},
    "cloudy":        {"irradiance_factor": 0.30, "weight": 0.20, "temp_offset": -1.5},
    "rainy":         {"irradiance_factor": 0.10, "weight": 0.10, "temp_offset": -3.0},
}


def _mock_weather_day(location: str, day: datetime) -> Dict[str, Any]:
    """Generate a realistic, deterministic 24h forecast for one day."""
    rng = _seeded_rng("weather", location, day.strftime("%Y-%m-%d"))
    names = list(CONDITIONS.keys())
    day_condition = rng.choices(names, weights=[CONDITIONS[n]["weight"] for n in names])[0]

    # Seasonal daily mean: ~10°C in January, ~24°C in July (northern hemisphere)
    seasonal_mean = 17 + 7 * math.cos(2 * math.pi * (day.month - 7) / 12)
    base_temp = seasonal_mean + rng.uniform(-3, 3)  # daily mean °C
    amplitude = rng.uniform(3, 6)                   # day/night swing
    hourly: List[Dict[str, Any]] = []

    for hour in range(24):
        # Conditions can drift a bit through the day
        condition = day_condition
        if rng.random() < 0.15:
            condition = rng.choice(names)
        cfg = CONDITIONS[condition]

        # Temperature: daily cosine curve, warmest at 15:00, coldest at 03:00
        temp = base_temp + amplitude * math.cos(2 * math.pi * (hour - 15) / 24) + cfg["temp_offset"]

        # Solar irradiance: bell curve between 6:00 and 19:00, peak ~1000 W/m² at 12:30
        if 6 <= hour <= 19:
            sun_angle = max(0.0, 1 - abs(hour - 12.5) / 6.5)
            irradiance = 1000 * (sun_angle ** 1.5) * cfg["irradiance_factor"] * rng.uniform(0.9, 1.05)
        else:
            irradiance = 0.0

        expected_solar_kwh = min(SOLAR_SYSTEM_KW, irradiance * SOLAR_PANEL_EFFICIENCY)

        hourly.append({
            "hour": hour,
            "temperature_c": round(temp, 1),
            "condition": condition,
            "solar_irradiance": round(irradiance, 1),        # W/m²
            "expected_solar_generation_kwh": round(expected_solar_kwh, 2),
            "humidity": int(min(100, max(20, rng.gauss(70 if condition == "rainy" else 55, 10)))),
            "wind_speed": round(max(0.0, rng.gauss(12, 5)), 1),  # km/h
        })

    total_solar = sum(h["expected_solar_generation_kwh"] for h in hourly)
    best_solar = sorted(hourly, key=lambda h: h["expected_solar_generation_kwh"], reverse=True)[:4]
    return {
        "date": day.strftime("%Y-%m-%d"),
        "weekday": day.strftime("%A"),
        "condition": day_condition,
        "temp_min_c": min(h["temperature_c"] for h in hourly),
        "temp_max_c": max(h["temperature_c"] for h in hourly),
        "expected_solar_generation_kwh": round(total_solar, 2),
        "best_solar_hours": sorted(h["hour"] for h in best_solar),
        "hourly": hourly,
    }


def _live_weather(location: str, days: int) -> Optional[Dict[str, Any]]:
    """Optional: real forecast from Open-Meteo (free, no API key).
    Enabled with ECOHOME_LIVE_WEATHER=1. Returns None on any failure so the
    caller can fall back to mock data."""
    if os.getenv("ECOHOME_LIVE_WEATHER", "0") != "1":
        return None
    try:
        import httpx
        city = location.split(",")[0].strip()
        geo = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1}, timeout=10,
        ).json()
        if not geo.get("results"):
            return None
        lat, lon = geo["results"][0]["latitude"], geo["results"][0]["longitude"]
        data = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon, "forecast_days": days, "timezone": "auto",
                "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover,shortwave_radiation",
            },
            timeout=10,
        ).json()["hourly"]

        daily: Dict[str, List[Dict[str, Any]]] = {}
        for i, ts in enumerate(data["time"]):
            date, hh = ts.split("T")
            cloud = data["cloud_cover"][i]
            condition = "sunny" if cloud < 25 else "partly_cloudy" if cloud < 60 else "cloudy"
            irr = data["shortwave_radiation"][i] or 0.0
            daily.setdefault(date, []).append({
                "hour": int(hh[:2]),
                "temperature_c": data["temperature_2m"][i],
                "condition": condition,
                "solar_irradiance": irr,
                "expected_solar_generation_kwh": round(min(SOLAR_SYSTEM_KW, irr * SOLAR_PANEL_EFFICIENCY), 2),
                "humidity": data["relative_humidity_2m"][i],
                "wind_speed": data["wind_speed_10m"][i],
            })
        out = []
        for date, hourly in daily.items():
            d = datetime.strptime(date, "%Y-%m-%d")
            best = sorted(hourly, key=lambda h: h["expected_solar_generation_kwh"], reverse=True)[:4]
            conds = [h["condition"] for h in hourly if 8 <= h["hour"] <= 17]
            out.append({
                "date": date,
                "weekday": d.strftime("%A"),
                "condition": max(set(conds), key=conds.count),
                "temp_min_c": min(h["temperature_c"] for h in hourly),
                "temp_max_c": max(h["temperature_c"] for h in hourly),
                "expected_solar_generation_kwh": round(sum(h["expected_solar_generation_kwh"] for h in hourly), 2),
                "best_solar_hours": sorted(h["hour"] for h in best),
                "hourly": hourly,
            })
        return {"source": "open-meteo.com (live)", "days": out}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# External data tools
# ---------------------------------------------------------------------------
@tool
def get_weather_forecast(location: str, days: int = 3) -> Dict[str, Any]:
    """
    Get weather forecast for a specific location and number of days, including
    hourly temperature, conditions, solar irradiance and the expected solar
    generation (kWh) of the home's 5 kW rooftop PV system.

    Use it to predict when solar power will be available, and for HVAC / pool
    pump / EV scheduling that depends on temperature or sunshine.

    Args:
        location (str): Location to get weather for (e.g., "San Francisco, CA")
        days (int): Number of days to forecast starting today (1-7). Use 2 for "tomorrow".

    Returns:
        Dict[str, Any]: Weather forecast data. `current` holds conditions now and
        `hourly` holds today's 24 hourly entries; `daily_forecasts` holds one
        entry (with its own `hourly` list) per forecast day.
    """
    try:
        if not location or not str(location).strip():
            return {"error": "A location is required, e.g. 'San Francisco, CA'."}
        days = max(1, min(7, int(days)))
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

        live = _live_weather(location, days)
        if live:
            source, daily = live["source"], live["days"]
        else:
            source = "simulated forecast (mock data)"
            daily = [_mock_weather_day(location, today + timedelta(days=i)) for i in range(days)]

        now_hour = datetime.now().hour
        current_hour = daily[0]["hourly"][min(now_hour, len(daily[0]["hourly"]) - 1)]

        return {
            "location": location,
            "source": source,
            "forecast_days": days,
            "generated_at": datetime.now().isoformat(timespec="minutes"),
            "solar_system_kw": SOLAR_SYSTEM_KW,
            "current": {
                "temperature_c": current_hour["temperature_c"],
                "condition": current_hour["condition"],
                "humidity": current_hour["humidity"],
                "wind_speed": current_hour["wind_speed"],
            },
            # Full detail for today (as in the spec) ...
            "hourly": daily[0]["hourly"],
            # ... and a compact hourly view per day to keep multi-day responses small
            "daily_forecasts": [
                {**d, "hourly": [
                    {"hour": h["hour"], "temperature_c": h["temperature_c"], "condition": h["condition"],
                     "expected_solar_generation_kwh": h["expected_solar_generation_kwh"]}
                    for h in d["hourly"]
                ]}
                for d in daily
            ],
        }
    except Exception as e:
        return {"error": f"Failed to get weather forecast: {str(e)}"}


BASE_PRICE_PER_KWH = 0.15  # USD
TOU_PERIODS = {
    # period: (rate multiplier, demand charge USD/kW)
    "off_peak": (0.60, 0.00),
    "mid_peak": (1.00, 0.02),
    "peak":     (1.80, 0.08),
}
FEED_IN_TARIFF = 0.05  # USD paid per kWh exported to the grid


def _tou_period(hour: int, is_weekend: bool) -> str:
    if hour < 6 or hour >= 22:
        return "off_peak"
    if is_weekend:
        return "mid_peak"           # no on-peak on weekends
    if 16 <= hour < 21:
        return "peak"               # 4pm - 9pm
    return "mid_peak"


@tool
def get_electricity_prices(date: str = None) -> Dict[str, Any]:
    """
    Get time-of-use electricity prices for a specific date or the current day.

    Periods (weekdays): off_peak 22:00-06:00, mid_peak 06:00-16:00 and 21:00-22:00,
    peak 16:00-21:00. Weekends have no peak period. Off-peak hours have no demand charge.

    Args:
        date (str): Date in YYYY-MM-DD format (defaults to today)

    Returns:
        Dict[str, Any]: Pricing data with 24 `hourly_rates` (hour, rate, period,
        demand_charge) plus a `summary` with the cheapest / most expensive hours.
    """
    try:
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        day = _parse_date(date)
        is_weekend = day.weekday() >= 5
        rng = _seeded_rng("prices", date)

        # Daily market factor (±8%) so prices vary a little day to day
        market_factor = rng.uniform(0.92, 1.08)

        hourly_rates = []
        for hour in range(24):
            period = _tou_period(hour, is_weekend)
            multiplier, demand = TOU_PERIODS[period]
            rate = BASE_PRICE_PER_KWH * multiplier * market_factor * rng.uniform(0.97, 1.03)
            hourly_rates.append({
                "hour": hour,
                "time": datetime(2000, 1, 1, hour).strftime("%I %p").lstrip("0"),  # "7 PM", avoids 7 vs 19 mix-ups
                "rate": round(rate, 4),
                "period": period,
                "demand_charge": demand if period != "off_peak" else 0.0,
            })

        by_rate = sorted(hourly_rates, key=lambda r: r["rate"])
        avg = sum(r["rate"] for r in hourly_rates) / 24
        return {
            "date": date,
            "weekday": day.strftime("%A"),
            "is_weekend": is_weekend,
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "base_price": BASE_PRICE_PER_KWH,
            "feed_in_tariff": FEED_IN_TARIFF,
            "hourly_rates": hourly_rates,
            "summary": {
                "average_rate": round(avg, 4),
                "average_rate_by_period": {
                    p: round(sum(rs) / len(rs), 4) for p in TOU_PERIODS
                    if (rs := [r["rate"] for r in hourly_rates if r["period"] == p])
                },
                "min_rate": by_rate[0]["rate"],
                "max_rate": by_rate[-1]["rate"],
                "cheapest_hours": sorted(r["hour"] for r in by_rate[:6]),
                "most_expensive_hours": sorted(r["hour"] for r in by_rate[-5:]),
                "period_hours": {
                    p: [r["hour"] for r in hourly_rates if r["period"] == p] for p in TOU_PERIODS
                },
            },
        }
    except ValueError:
        return {"error": f"Invalid date '{date}'. Use YYYY-MM-DD format."}
    except Exception as e:
        return {"error": f"Failed to get electricity prices: {str(e)}"}


# ---------------------------------------------------------------------------
# Database tools
# ---------------------------------------------------------------------------
@tool
def query_energy_usage(start_date: str, end_date: str, device_type: str = None) -> Dict[str, Any]:
    """
    Query energy usage data from the database for a specific date range.

    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        device_type (str): Optional device type filter: "EV", "HVAC" or "appliance"

    Returns:
        Dict[str, Any]: Energy usage data with consumption details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

        records = db_manager.get_usage_by_date_range(start_dt, end_dt)

        if device_type:
            records = [r for r in records if (r.device_type or "").lower() == device_type.lower()]

        # Aggregates are far more useful to the LLM than hundreds of raw rows
        by_device: Dict[str, Dict[str, float]] = {}
        by_hour: Dict[int, float] = {}
        for r in records:
            d = by_device.setdefault(r.device_type or "unknown", {"consumption_kwh": 0.0, "cost_usd": 0.0})
            d["consumption_kwh"] += r.consumption_kwh
            d["cost_usd"] += r.cost_usd or 0
            by_hour[r.timestamp.hour] = by_hour.get(r.timestamp.hour, 0.0) + r.consumption_kwh
        for d in by_device.values():
            d["consumption_kwh"] = round(d["consumption_kwh"], 2)
            d["cost_usd"] = round(d["cost_usd"], 2)
        peak_hours = sorted(by_hour, key=by_hour.get, reverse=True)[:4]

        usage_data = {
            "start_date": start_date,
            "end_date": end_date,
            "device_type": device_type,
            "total_records": len(records),
            "total_consumption_kwh": round(sum(r.consumption_kwh for r in records), 2),
            "total_cost_usd": round(sum(r.cost_usd or 0 for r in records), 2),
            "device_breakdown": by_device,
            "highest_usage_hours": sorted(peak_hours),
            "records": []
        }

        # Cap raw records to keep the LLM context small
        for record in records[-48:]:
            usage_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "consumption_kwh": round(record.consumption_kwh, 3),
                "device_type": record.device_type,
                "device_name": record.device_name,
                "cost_usd": round(record.cost_usd or 0, 3)
            })
        usage_data["records_note"] = f"Showing the last {len(usage_data['records'])} of {len(records)} records"

        return usage_data
    except Exception as e:
        return {"error": f"Failed to query energy usage: {str(e)}"}

@tool
def query_solar_generation(start_date: str, end_date: str) -> Dict[str, Any]:
    """
    Query solar generation data from the database for a specific date range.

    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format

    Returns:
        Dict[str, Any]: Solar generation data with production details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

        records = db_manager.get_generation_by_date_range(start_dt, end_dt)

        by_hour: Dict[int, float] = {}
        by_weather: Dict[str, float] = {}
        for r in records:
            by_hour[r.timestamp.hour] = by_hour.get(r.timestamp.hour, 0.0) + r.generation_kwh
            w = r.weather_condition or "unknown"
            by_weather[w] = by_weather.get(w, 0.0) + r.generation_kwh
        best_hours = sorted(by_hour, key=by_hour.get, reverse=True)[:4]

        generation_data = {
            "start_date": start_date,
            "end_date": end_date,
            "total_records": len(records),
            "total_generation_kwh": round(sum(r.generation_kwh for r in records), 2),
            "average_daily_generation": round(sum(r.generation_kwh for r in records) / max(1, (end_dt - start_dt).days), 2),
            "best_generation_hours": sorted(best_hours),
            "generation_by_weather_kwh": {k: round(v, 2) for k, v in by_weather.items()},
            "records": []
        }

        for record in records[-39:]:
            generation_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "generation_kwh": round(record.generation_kwh, 3),
                "weather_condition": record.weather_condition,
                "temperature_c": round(record.temperature_c or 0, 1),
                "solar_irradiance": round(record.solar_irradiance or 0, 1)
            })
        generation_data["records_note"] = f"Showing the last {len(generation_data['records'])} of {len(records)} records"

        return generation_data
    except Exception as e:
        return {"error": f"Failed to query solar generation: {str(e)}"}

@tool
def get_recent_energy_summary(hours: int = 24) -> Dict[str, Any]:
    """
    Get a summary of recent energy usage and solar generation.

    Args:
        hours (int): Number of hours to look back (default 24)

    Returns:
        Dict[str, Any]: Summary of recent energy data
    """
    try:
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)

        weather_counts: Dict[str, int] = {}
        for r in generation_records:
            w = r.weather_condition or "unknown"
            weather_counts[w] = weather_counts.get(w, 0) + 1

        summary = {
            "time_period_hours": hours,
            "usage": {
                "total_consumption_kwh": round(sum(r.consumption_kwh for r in usage_records), 2),
                "total_cost_usd": round(sum(r.cost_usd or 0 for r in usage_records), 2),
                "device_breakdown": {}
            },
            "generation": {
                "total_generation_kwh": round(sum(r.generation_kwh for r in generation_records), 2),
                "average_weather": max(weather_counts, key=weather_counts.get) if weather_counts else "unknown"
            }
        }

        # Calculate device breakdown
        for record in usage_records:
            device = record.device_type or "unknown"
            if device not in summary["usage"]["device_breakdown"]:
                summary["usage"]["device_breakdown"][device] = {
                    "consumption_kwh": 0,
                    "cost_usd": 0,
                    "records": 0
                }
            summary["usage"]["device_breakdown"][device]["consumption_kwh"] += record.consumption_kwh
            summary["usage"]["device_breakdown"][device]["cost_usd"] += record.cost_usd or 0
            summary["usage"]["device_breakdown"][device]["records"] += 1

        # Round the breakdown values
        for device_data in summary["usage"]["device_breakdown"].values():
            device_data["consumption_kwh"] = round(device_data["consumption_kwh"], 2)
            device_data["cost_usd"] = round(device_data["cost_usd"], 2)

        consumption = summary["usage"]["total_consumption_kwh"]
        generation = summary["generation"]["total_generation_kwh"]
        summary["solar_coverage_percent"] = round(100 * generation / consumption, 1) if consumption else 0.0
        summary["net_grid_consumption_kwh"] = round(consumption - generation, 2)

        return summary
    except Exception as e:
        return {"error": f"Failed to get recent energy summary: {str(e)}"}


# ---------------------------------------------------------------------------
# RAG tool
# ---------------------------------------------------------------------------
_vectorstore: Optional[Chroma] = None


def _get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        base_url=VOCAREUM_BASE_URL,
        api_key=os.getenv("VOCAREUM_API_KEY"),
    )


def load_and_split_documents(documents_dir: str = DOCUMENTS_DIR,
                             chunk_size: int = 1000, chunk_overlap: int = 200):
    """Load every .txt file in the knowledge base folder and split it into chunks."""
    documents = []
    for doc_path in sorted(glob.glob(os.path.join(documents_dir, "*.txt"))):
        docs = TextLoader(doc_path, encoding="utf-8").load()
        for d in docs:
            d.metadata["source"] = os.path.basename(doc_path)
        documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def get_vectorstore(persist_directory: str = VECTORSTORE_DIR) -> Chroma:
    """Return the Chroma vector store, building it from the documents on first use."""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    # Initialize vector store directory if it doesn't exist
    os.makedirs(persist_directory, exist_ok=True)
    embeddings = _get_embeddings()

    store = None
    if os.path.exists(os.path.join(persist_directory, "chroma.sqlite3")):
        # Load existing vector store
        store = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings,
            collection_metadata=CHROMA_COLLECTION_METADATA,
        )
        # A failed earlier build (e.g. bad API key) can leave an empty store behind
        if store._collection.count() == 0:
            store = None

    if store is None:
        # Load and split documents, then create + persist the vector store
        splits = load_and_split_documents()
        if not splits:
            raise FileNotFoundError(f"No .txt documents found in {DOCUMENTS_DIR}")
        store = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=persist_directory,
            collection_metadata=CHROMA_COLLECTION_METADATA,
        )

    _vectorstore = store
    return _vectorstore


def reset_vectorstore_cache():
    """Forget the cached vector store (used after rebuilding it in 02_rag_setup)."""
    global _vectorstore
    _vectorstore = None


@tool
def search_energy_tips(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search the EcoHome knowledge base for energy-saving tips and best practices (RAG).
    Topics include HVAC, thermostats, EV charging, appliances, pool pumps, solar,
    batteries / energy storage, smart-home automation, time-of-use pricing and
    seasonal energy management.

    Args:
        query (str): Search query for energy tips
        max_results (int): Maximum number of results to return

    Returns:
        Dict[str, Any]: Relevant energy tips with their source document and relevance score
    """
    try:
        vectorstore = get_vectorstore()

        # Search for relevant documents (scores normalised to 0-1, higher = better)
        max_results = max(1, min(10, int(max_results)))
        docs_and_scores = vectorstore.similarity_search_with_relevance_scores(query, k=max_results)

        results = {
            "query": query,
            "total_results": len(docs_and_scores),
            "tips": []
        }

        for i, (doc, score) in enumerate(docs_and_scores):
            score = max(0.0, min(1.0, float(score)))
            results["tips"].append({
                "rank": i + 1,
                "content": doc.page_content,
                "source": os.path.basename(doc.metadata.get("source", "unknown")),
                "similarity": round(float(score), 3),
                "relevance_score": "high" if score >= 0.75 else "medium" if score >= 0.6 else "low",
            })

        return results
    except Exception as e:
        return {"error": f"Failed to search energy tips: {str(e)}"}


# ---------------------------------------------------------------------------
# Calculation tool
# ---------------------------------------------------------------------------
@tool
def calculate_energy_savings(device_type: str, current_usage_kwh: float,
                           optimized_usage_kwh: float, price_per_kwh: float = 0.12,
                           optimized_price_per_kwh: float = None,
                           uses_per_year: int = 365) -> Dict[str, Any]:
    """
    Calculate potential energy and cost savings from an optimization.

    Two kinds of savings are supported:
      * using less energy: set optimized_usage_kwh lower than current_usage_kwh
      * load shifting (same energy at a cheaper time): set optimized_usage_kwh equal
        to current_usage_kwh, price_per_kwh to the current (e.g. peak) rate and
        optimized_price_per_kwh to the new (e.g. off-peak or solar = 0) rate.

    Args:
        device_type (str): Type of device being optimized
        current_usage_kwh (float): Current energy usage per use/day in kWh
        optimized_usage_kwh (float): Optimized energy usage per use/day in kWh
        price_per_kwh (float): Current price per kWh (default 0.12)
        optimized_price_per_kwh (float): Price per kWh after optimization (defaults to price_per_kwh)
        uses_per_year (int): How many times per year this happens, for annual savings (default 365)

    Returns:
        Dict[str, Any]: Savings calculation results
    """
    try:
        if optimized_price_per_kwh is None:
            optimized_price_per_kwh = price_per_kwh
        current_cost = current_usage_kwh * price_per_kwh
        optimized_cost = optimized_usage_kwh * optimized_price_per_kwh

        savings_kwh = current_usage_kwh - optimized_usage_kwh
        savings_usd = current_cost - optimized_cost
        savings_percentage = (savings_usd / current_cost) * 100 if current_cost > 0 else 0
        annual_savings_usd = savings_usd * uses_per_year
        # US grid average ≈ 0.39 kg CO2 per kWh
        annual_co2_kg = max(0.0, savings_kwh) * uses_per_year * 0.39

        return {
            "device_type": device_type,
            "current_usage_kwh": current_usage_kwh,
            "optimized_usage_kwh": optimized_usage_kwh,
            "price_per_kwh": price_per_kwh,
            "optimized_price_per_kwh": optimized_price_per_kwh,
            "current_cost_usd": round(current_cost, 2),
            "optimized_cost_usd": round(optimized_cost, 2),
            "savings_kwh": round(savings_kwh, 2),
            "savings_usd": round(savings_usd, 2),
            "savings_percentage": round(savings_percentage, 1),
            "uses_per_year": uses_per_year,
            "annual_savings_usd": round(annual_savings_usd, 2),
            "annual_co2_reduction_kg": round(annual_co2_kg, 1),
        }
    except Exception as e:
        return {"error": f"Failed to calculate savings: {str(e)}"}


TOOL_KIT = [
    get_weather_forecast,
    get_electricity_prices,
    query_energy_usage,
    query_solar_generation,
    get_recent_energy_summary,
    search_energy_tips,
    calculate_energy_savings
]
