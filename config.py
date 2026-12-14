"""Project configuration. Update DATA_PATH if your CSV is stored elsewhere."""
DATA_PATH = "data/raw/urban_pluvial_flood_risk_dataset.csv"
TARGET_SOURCE = "risk_labels"
RISK_TAGS = ["low_lying", "extreme_rain_history", "ponding_hotspot", "sparse_drainage"]
NUMERIC_FEATURES = ["latitude", "longitude", "elevation_m", "drainage_density_km_per_km2", "storm_drain_proximity_m", "historical_rainfall_intensity_mm_hr", "return_period_years"]
CATEGORICAL_FEATURES = ["city_name", "admin_ward", "catchment_id", "dem_source", "land_use", "soil_group", "storm_drain_type", "rainfall_source"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
