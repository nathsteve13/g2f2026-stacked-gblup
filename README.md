# Stacked GBLUP with G×E for G2F 2026

This model forecasts the yield of corn hybrids for the Genomes to Fields 2026 competition.
The score is the correlation inside each field, then the average over all fields.

## How to run

You need Python 3.12 and about 4 GB of free memory.

```
pip install -r requirements.txt
python run.py download "LINK OR ZIP OR FOLDER"
python run.py prepare
python run.py evaluate
python run.py predict
python run.py predict --lines
```

1. `download` puts the competition files in `data/` and checks that they are the right ones. The data is only for registered participants, so use the link you got from the organizers, or the zip you already have. Don't put the link in this repo.
2. `prepare` reads the DNA files.
3. `evaluate` tests the model on 2020 to 2024. Every year is forecast with only the years before it.
4. `predict` trains on 2014 to 2025 and writes `results/stacked_gblup_2026.csv`. Uploads to EvalAI must be set to Public.
5. `predict --lines` is the newer version with line values, see below. It writes `results/stacked_gblup_lines_2026.csv`.

The slow fits are saved in `work/fits`, so you can stop and start again. Delete that folder if you change the model or the data. You can also run the years apart, for example `python run.py evaluate --years 2020 2021`.

`python -m pytest` runs small tests on made up data, no download needed.

## Files

| File | What it does |
|---|---|
| `model/download.py` | get and check the data |
| `model/dna.py` | DNA files to similarity between hybrids, and DNA of the parents |
| `model/data.py` | yield, weather and places of the fields |
| `model/stacked.py` | the main part of the model |
| `model/small_models.py` | the three smaller models |
| `model/lines.py` | DNA groups and outside values of the parent lines, only for `--lines` |
| `outside/` | the outside values |
| `model/reml.py` | finds how much each part of the genetics counts |
| `model/score.py` | test on old years |
| `model/submit.py` | 2026 file in Mg/ha |

## The model

The model is a stacked ensemble of GBLUP models (linear mixed models on DNA) with genotype by environment effects (G×E). It is the average of two parts.

**The main part** has three steps:

1. Eleven DNA forecasts for each hybrid: three for yield, eight for other traits (flowering day, height, moisture and so on). To learn how to use them, we take out one old year at a time, hide a part of its lines, and forecast it.
2. One joint model of all hybrids in all fields. Two fields share more when they have the same climate, the same latitude, the same state or the same site.
3. A ridge regression puts step 1 and 2 together. The answer is averaged with step 2.

**The small models** are three simpler ones, averaged: DNA plus line and tester, DNA plus the climate of the site, and one DNA model per old field averaged inside the state.

## The version with line values

Most new hybrids of 2026 are crosses without a common tester, and for many of them we know little about one parent. So this version adds two things to the joint model (step 2), and it doesn't use the small models:

1. **DNA groups.** The parent lines are put in 12 groups by DNA. A group can do better or worse in some fields.
2. **Line values.** One number for each parent line, from public trials outside the competition. A hybrid gets the mean of its two parents.

The line value is the mean of up to three sources (`outside/line_values.csv`):

| Column | Source | Public since | License |
|---|---|---|---|
| `testcross` | Beckett, doi:10.5061/dryad.h825302 | 2019 | CC0 |
| `testcross` | Purdue, doi:10.4231/D2JJ-Y263 and doi:10.4231/PQFT-7G59 | 2020 and 2023 | CC0 |
| `patent` | yield tables in US patents of the lines | 1991 to 2012 | public record |
| `inbred` | yield of the lines in Lincoln 2020, Mural et al., doi:10.5524/102234 | 2022 | CC0 |

- 238 lines have at least one source. The others get a guess from their DNA (`outside/dna_guess.txt`, one number per line in the order of the DNA files). It was fitted on the outside values only, no yield of the competition is used.
- The Purdue markers were moved to the newer genome with chain files of Ensembl Plants (free to use).
- From patents we only use comparisons where both hybrids share a parent, and only tables with 10 or more locations. Patent owners choose their own comparisons, so these numbers can be too friendly.
- Every line value is kept between -1 and 1.
- This repo has the finished line values, not the code that read them out of the sources.

## Score

Correlation inside each field, average over all fields of the year:

| Model | 2020 | 2021 | 2022 | 2023 | 2024 | Mean |
|---|---|---|---|---|---|---|
| **stacked GBLUP** | 0.205 | 0.373 | 0.406 | 0.471 | 0.390 | **0.369** |
| only main part | 0.206 | 0.365 | 0.403 | 0.472 | 0.390 | 0.367 |
| only small models | 0.193 | 0.365 | 0.396 | 0.458 | 0.372 | 0.357 |
| simple DNA model | 0.162 | 0.344 | 0.367 | 0.447 | 0.344 | 0.333 |

The version with line values was not tested on these years. We tested it on 2014 to 2019, with hybrids hidden and mixed so it looks like 2026:

| Model | Score |
|---|---|
| only main part | 0.441 |
| main part with DNA groups and line values | 0.447 |

The gain is 0.006 with a standard error of 0.003, so it is not proven. We tried about 30 changes on this same test and kept the two best, so the real gain is probably smaller.

Hybrids without DNA get the average of the field. We looked at 2020 to 2024 while choosing the model, so these scores are a bit too good.

## Where the ideas come from

All the code here was written for this project. No code from other teams is used. Most methods are known ones, and the way we put them together is our own.

| Part | Source |
|---|---|
| DNA models (GBLUP) | VanRaden 2008, doi:10.3168/jds.2007-0980 |
| Gaussian similarity from DNA, with the median distance | de los Campos et al. 2010, doi:10.1017/S0016672310000285; Bandeira e Sousa et al. 2017, doi:10.1534/g3.117.042341 |
| Marker filter (missing, rare, almost the same) | Lopez-Cruz et al. 2023, doi:10.1038/s41467-023-42687-4 |
| REML | Gilmour, Thompson and Cullis 1995, doi:10.2307/2533274 |
| REML for one field | Endelman 2011, doi:10.3835/plantgenome2011.08.0024 |
| One value per hybrid first, with weights | Piepho et al. 2012, doi:10.1002/bimj.201100219 |
| Line and tester DNA | Technow et al. 2014, doi:10.1534/genetics.114.165860 |
| DNA and environment together | Jarquin et al. 2014, doi:10.1007/s00122-013-2243-1; Lopez-Cruz et al. 2015, doi:10.1534/g3.114.016097; Rogers and Holland 2022, doi:10.1093/g3journal/jkab440 |
| Ridge on top of other forecasts | Wolpert 1992, doi:10.1016/S0893-6080(05)80023-1 |
| Averaging different models | Washburn et al. 2025 (the 2022 competition), doi:10.1093/genetics/iyae195 |

Two ideas come from reading the 2024 example script of the organizers (`G2F_GxE_2024/script_model.R` in github.com/alenxav/Lectures) and the bWGR package (doi:10.1093/bioinformatics/btz794): averaging field models inside a state, and using the DNA similarity squared. We only took the idea. Our way to fit it is different and we didn't copy their code.

The normal version only uses data from the competition. The version with line values also uses the outside sources in the table above.
