# User guide

Start: `make setup`, `cd web && npm run build`, then `PYTHONPATH=src python -m uvicorn fireline.api.app:app --port 8000` and open http://127.0.0.1:8000. Everything shown is SYNTHETIC unless a view says otherwise.

Example scenario with a real fire: `/?seed=17&ws=10&wd=250&rh=12&ni=3`.

1. **Scenario**: click the map to place ignitions, edit the fleet, add wind or moisture events, save or load YAML. Undo and redo are available; invalid input is flagged inline.
2. **Forecast**: burn probability at 1 h, 3 h, 6 h or the full run, arrival-time bands, and the ranked vulnerable 8 by 8 regions. This is a physics ensemble, not a trained model.
3. **Operate**: pick a baseline and an optimised strategy, press Run simulation. Both maps use the same fire, weather and random stream. Scrub or play; the inspector explains why a unit was assigned. What-if reruns with changed settings and shows a diff. Keys: `L` layers; space plays.
4. **Compare**: results over 100 held-out synthetic scenarios with confidence intervals, paired tests, ablations, adaptability and sensitivity, with export.
5. **Data**: the FPA-FOD quality report, raw files and where each simulator layer comes from. **Model**: the real-data models, their baselines, reliability curve and the tile-classifier location control. These are not used by the simulator.

Light and dark themes via the moon button. Not available: map pan and zoom, brush select, drag-to-reassign.
