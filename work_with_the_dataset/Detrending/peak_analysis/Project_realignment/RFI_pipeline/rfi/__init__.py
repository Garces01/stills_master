"""
rfi - RFI detection, isolation and temporal occupancy for SKAMPI S-band data.

One module per step of the methodology (config.yaml holds every parameter):

    config      settings (config.yaml)
    data        Step 1  data selection                         (Section 1)
    baseline    Step 2  baseline estimation and detrending      (Section 2)
    detection   Step 3  thresholding and peak identification    (Section 3)
    isolation   Step 4  peak isolation and boundary (B99)        (Section 4)
    onoff       Step 5a per-spectrum ON/OFF test                (Sections 5.1-5.4)
    occupancy   Step 5b temporal occupancy                      (Sections 5.5-5.6)
    metrics     spectral metrics of each peak                   (Section 4.7)
    vm2r        power variability (VM2R / radiometer value) of channels and peaks
    pipeline    steps 1-5 chained; master table
    results     where outputs live, and loading them back
    noise, services, waterfall, plots   shared helpers
"""

from .config import load_config  # noqa: F401
