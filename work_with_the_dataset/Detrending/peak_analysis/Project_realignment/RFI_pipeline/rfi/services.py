"""
rfi.services
============
Frequency allocations (services and transition gaps) and the service label of a
frequency or channel.
"""

from __future__ import annotations

import numpy as np



# from peak_power_timeseries.py
RFI_BANDS = {
    "Cellular GSM Uplink": (1.71, 1.785), "Cellular GSM Downlink": (1.805, 1.88),
    "DECT Phones": (1.88, 1.90), "UMTS Uplink": (1.92, 1.98), "UMTS Downlink": (2.11, 2.17),
    "Mobile Satellite": (2.00, 2.20), "Space Research / EESS": (2.20, 2.29),
    "IMT 2300 (4G/5G)": (2.30, 2.40), "Wi-Fi / Bluetooth (ISM)": (2.40, 2.483),
    "LTE / 5G (2600 band)": (2.50, 2.69), "Air Traffic Radar": (2.70, 2.90),
    "Weather Radar": (2.70, 3.00), "Microwave Backhaul": (3.00, 3.30), "5G NR (n78)": (3.30, 3.60),
}


# from peak_power_timeseries.py
TRANSITION_BANDS = {
    "Gap: GSM DL to GSM UL": (1.785, 1.805), "Gap: DECT to UMTS UL": (1.90, 1.92),
    "Gap: UMTS UL to MSS": (1.98, 2.00), "Gap: EESS to IMT-2300": (2.29, 2.30),
    "Gap: ISM to LTE 2600": (2.483, 2.50), "Gap: LTE 2600 to Radar": (2.69, 2.70),
}


# from peak_power_timeseries.py
ALL_BANDS = dict(sorted({**RFI_BANDS, **TRANSITION_BANDS}.items(), key=lambda kv: kv[1][0]))


# from peak_power_timeseries.py
def assign_band(f_khz: float) -> str:
    """Narrowest allocation containing f (overlapping bands resolve to the most specific)."""
    f_ghz = f_khz / 1e6
    hits = [(hi - lo, name) for name, (lo, hi) in ALL_BANDS.items() if lo <= f_ghz < hi]
    return min(hits)[1] if hits else 'Unallocated'


# from peak_power_timeseries.py
def channel_services(freq_khz: np.ndarray) -> np.ndarray:
    """
    Allocation of every channel: the narrowest band containing it (same rule as
    ``assign_band``), so overlapping allocations become a partition and no
    channel is counted twice.  Channels in no allocation are 'Unallocated'.
    """
    f = np.asarray(freq_khz) / 1e6
    label = np.full(len(f), 'Unallocated', dtype=object)
    width = np.full(len(f), np.inf)
    for name, (lo, hi) in ALL_BANDS.items():
        m = (f >= lo) & (f < hi) & ((hi - lo) < width)
        label[m], width[m] = name, hi - lo
    return label
