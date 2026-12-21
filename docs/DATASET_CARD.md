# Dataset card

Status: the team-supplied datasets are processed and used to train the models in `MODEL_CARD.md`. The simulator, agents, optimiser, evaluation and the Operate, Forecast and Compare pages still run on SYNTHETIC terrain from `src/fireline/data/synthetic.py` (`is_synthetic=True`, labelled in every view); they do not use these datasets.

## On disk, collected by `scripts/fetch_data.py` (listed in `data/MANIFEST.json`)
| File | What it is | Use so far |
|---|---|---|
| `data/raw/weather/open_meteo_2024-01-01_2024-01-03.json` | 72 hourly Open-Meteo rows (Nilgiris point), 3 days only | none |
| `data/raw/uci/forest_fires.zip` | UCI Forest Fires (Montesano, Portugal, 517 rows) | none |

The full 2019 to 2024 weather request, the DEM, WorldCover and OSM downloads failed; see `DATA_ISSUES.md`. FIRMS needs a key that has not been provided.

## Supplied by the team in `wildfire datasets/` (added 2026-12-20)
| Item | Observed facts | Processing |
|---|---|---|
| `FPA_FOD_20170508.sqlite` (about 796 MB) | SQLite/SpatiaLite, table `Fires`, 1,880,465 rows, `FIRE_YEAR` 1992 to 2015, 39 columns | `scripts/build_fpa_dataset.py` reads it read-only, drops 4 rows whose discovery year disagrees with the year field (no bad coordinates, no non-positive sizes, no duplicate IDs), writes `data/processed/fpa_fod.csv.gz` (1,880,461 rows) and `reports/data_quality.json` |
| `train/ valid/ test/` with `wildfire/` and `nowildfire/` (42,850 JPEGs, 350 × 350) | satellite tiles named `<lon>,<lat>.jpg`; train 15,750 / 14,500, valid 3,480 / 2,820, test 3,480 / 2,820 (wildfire / no-wildfire); no file name appears in two splits | `scripts/prep_images.py` caches 96 × 96 arrays (`data/processed/images_96.npz`); 2 truncated files decoded partially and listed in `reports/image_quality.json` |

Facts about FPA-FOD from the data: 46.9% of records lack a discovery time, 166,723 have cause "Missing/Undefined", 2.88% of fires are 100 acres or larger. Provenance and licence were not verified by me; the file name matches the US Forest Service FPA-FOD 2017 release.

**Image set is confounded with location.** Wildfire tiles lie at longitude -80 to -57 and latitude 45 to 58.5; no-wildfire tiles at -123 to -73 and 43.6 to 51.2. The train, valid and test splits are random over the same places, so neighbouring tiles can fall in different splits. A longitude/latitude-only model classifies the test tiles at 99.95% accuracy (`MODEL_CARD.md`). Image source, acquisition dates and whether positives show fire or burn scars are unknown.

## Splits and leakage
FPA-FOD: by discovery year (train 1992 to 2009, validation 2010 to 2012, test 2013 to 2015), never random. Test years were scored once. Images: the supplied split plus a tile-grouped split (0.5° cells) built to check for neighbour leakage.

## Limitations
No weather, terrain, fuel or 10-minute progression in either dataset, so neither can calibrate the simulator's spread model. FPA-FOD reporting practices changed over 1992 to 2015 and differ between agencies; no adjustment was made. Records are point ignitions with final size only.
