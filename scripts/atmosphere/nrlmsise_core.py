from dataclasses import dataclass
from datetime import datetime
import pandas as pd
from nrlmsise00 import msise_model

@dataclass(frozen=True)
class Forcing:
    f107: float = 150.0
    f107a: float = 150.0
    ap: float = 4.0

def nrlmsise_point(time_obj: datetime, lat: float, lon: float, alt_km: float,
                   forcing: Forcing = Forcing()) -> dict:
    d, t = msise_model(time=time_obj, alt=alt_km, lat=lat, lon=lon,
                       f107=forcing.f107, f107a=forcing.f107a, ap=forcing.ap)

    species = ['He', 'O', 'N2', 'O2', 'Ar', 'rho', 'H', 'N', 'AnomO']
    row = {
        "time": time_obj.isoformat(),
        "latitude": lat,
        "longitude": lon,
        "altitude_km": alt_km,
        "exospheric_temperature_K": float(t[0]),
        "altitude_temperature_K": float(t[1]),
    }

    for i, s in enumerate(species):
        if s == "rho":
            row["total_mass_density_kg_m3"] = float(d[i]) * 1000.0
        else:
            row[f"{s}_number_density_m3"] = float(d[i]) * 1e6
    return row

def nrlmsise_batch(points, forcing: Forcing = Forcing()) -> pd.DataFrame:
    rows = [nrlmsise_point(t, lat, lon, alt, forcing) for (t, lat, lon, alt) in points]
    return pd.DataFrame(rows)