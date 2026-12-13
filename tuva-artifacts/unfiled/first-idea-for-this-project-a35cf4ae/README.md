## Task as understood
No session digest was available. The project infers basal temperature (Tb) over the Amundsen Sea Embayment (EPSG:3031) from radar thawed/frozen evidence. I checked whether the posterior Tb near the WAIS Divide borehole (coordinates in data/other-inputs) agrees with the borehole constraint; Talalay et al. 2020 (TC, doi 10.5194/tc-14-4021-2020) compiled Antarctic deep-borehole basal temperatures.
## What I did
- Surveyed the project files and found posterior_mean_Tb.tif, posterior_std_Tb.tif and pressure_melting_point.tif (256x256, EPSG:3031).
- Located the WAIS Divide coordinate on the raster grid using the GeoTIFF transform (y increases with row).
- Computed $T_{pmp}-T_b$ and posterior std within 15, 30 and 50 km of WAIS Divide, and mapped it (wais_check.py).
## Decisions and why
- Used the raster transform for indexing: src.utilities.load_ase_datasets needs files outside the project.
- Byrd station is outside the domain (x about -946 km, east of the -998 km edge), so I dropped it.
## What did not work
- load_ase_datasets failed: the thermal-model training coordinates sit outside the readable project.
## Result
WAIS Divide falls on a masked (NaN) pixel at the domain's eastern edge. No valid posterior pixel lies within 30 km. The 67 pixels within 50 km have posterior mean Tb 3.0 to about 12 K below melting (mean 8.3 K), with mean posterior std 0.78 K, and none are within 1 K of melting. The posterior is therefore consistent with the notebook's "frozen base" label for WAIS Divide, but it cannot be tested at the borehole itself. Across the domain, 36.8% of valid pixels are within 1 K of melting.
## Files
- wais_check.py: computation and figure
- wais_divide_dTpmp.png: map of posterior mean degrees below melting, with WAIS Divide marked
