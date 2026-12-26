from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WORK = ROOT / "work"
RESULTS = ROOT / "results"

TRAIN = DATA / "Training_Data"
TEST = DATA / "Testing_Data"

YIELD_FILE = TRAIN / "1_Training_Trait_Data_2014_2025.csv"
META_TRAIN = TRAIN / "2_Training_Meta_Data_2014_2025.csv"
META_TEST = TEST / "2_Testing_Meta_Data_2026.csv"
WEATHER_TRAIN = TRAIN / "4_Training_Weather_Data_2014_2025_full_year.csv"
WEATHER_TEST = TEST / "4_Testing_Weather_Data_2026_full_year.csv"
DNA_SMALL = TRAIN / "5_Genotype_Data_All_2014_2027_hybrids_2kSites.vcf"
DNA_BIG = TRAIN / "5_Genotype_Data_All_2014_2027_hybrids_400kSites.vcf.gz"
TEMPLATE = TEST / "1_Submission_Template_2026.csv"

NEEDED = [YIELD_FILE, META_TRAIN, META_TEST, WEATHER_TRAIN, WEATHER_TEST, DNA_SMALL, DNA_BIG, TEMPLATE]
