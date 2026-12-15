# Wildfire Risk Classification in the Legal Amazon

Machine learning pipeline that classifies wildfire risk (low, medium or high) for fire events detected by satellite in the nine states of Brazil's Legal Amazon.

Undergraduate research project (PIBIC scholarship) at the Federal University of Pará (UFPA), from September 2025 to August 2026.

## Results

Trained and tested on 8,331 real fire events from January 5 to June 2, 2026, with an 80/20 stratified split.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Neural network (MLP, scikit-learn) | **75.7%** | 0.618 |
| Random Forest (300 trees) | 72.2% | **0.620** |
| Neural network (MLP, Keras, class weights) | 62.4% | 0.529 |

**Medium risk is the hard class.** The scikit-learn network finds 92% of the low-risk events and 64% of the high-risk ones, but only 26% of the medium-risk ones. Medium is 13% of the data and overlaps with the classes on both sides.

### From synthetic to real data

The first version used a synthetic dataset of 1,000 records and reached up to 95% accuracy. That number did not hold on real data, so the results above are the ones that count.

### What did not work

Creating synthetic samples of the medium class (SMOTE, training set only) did not help. The Random Forest F1 for that class stayed about the same (0.37 to 0.36), and the neural network got worse (macro F1 from 0.618 to 0.605). The change was reverted.

## Data

| Source | Used for |
|---|---|
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) (VIIRS) | Satellite fire detections, grouped into events by place and day |
| [Open-Meteo](https://open-meteo.com/) (ERA5) | Daily temperature, rain, humidity and wind, by state |
| [INPE Fire Risk](https://dataserver-coids.inpe.br/queimadas/queimadas/riscofogo_meteorologia/observado/risco_fogo/) | The label: official risk index, read at the location of each event |

INPE publishes five risk categories. The project groups them into three: minimum and low become **low**, medium stays **medium**, and high and critical become **high**.

## Pipeline

| Script | What it does |
|---|---|
| `08_baixar_firms.py` | Downloads fire detections from NASA FIRMS |
| `09_baixar_clima_e_desmatamento.py` | Downloads weather data and, if available, deforestation alerts |
| `11_baixar_risco_inpe.py` | Downloads the INPE index and reads it at each event |
| `10_montar_dataset_real.py` | Joins the sources into one dataset |
| `01_eda.py` | Exploratory analysis |
| `02_preprocessing.py` | Cleaning, date features and one-hot encoding |
| `03_train_model.py` | Random Forest baseline |
| `05_train_mlp_sklearn.py` | Neural network, comparing 7 configurations |
| `06_train_mlp_keras.py` | Neural network in Keras, with training curves |
| `07_generate_report.py` | Interactive HTML report with map and model comparison |

The code comments and the report are in Portuguese.

## Run it

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cd scripts
```

The processed data is already in `saida/`, so you can train and build the report directly:

```bash
python 02_preprocessing.py
python 03_train_model.py
python 05_train_mlp_sklearn.py
python 06_train_mlp_keras.py
python 07_generate_report.py
```

To download the data again, get a free [FIRMS key](https://firms.modaps.eosdis.nasa.gov/api/map_key/) and set it first:

```bash
export FIRMS_MAP_KEY=your-key      # Windows PowerShell: $env:FIRMS_MAP_KEY="your-key"
python 08_baixar_firms.py
python 09_baixar_clima_e_desmatamento.py
python 11_baixar_risco_inpe.py
python 10_montar_dataset_real.py
python 01_eda.py
```

The published report is `index.html`. Running `07_generate_report.py` writes a new one to `saida/relatorio_queimadas.html`.

## Limitations

- **Weather is by state, not by event.** All events in a state on the same day share the same weather values.
- **Biome is approximate.** Each state gets a single predominant biome.
- **Burned area is an estimate** based on the number and intensity of detections, not a measured product.
- **Land use and deforestation carry no information yet.** Land use is not classified, and deforestation is zero for every event in the current dataset.
- **The split is random, not by date.** Events close in time can be in both training and test, so accuracy on future months may be lower.
- **It covers January to June only**, so most of the Amazon dry season is missing.

## Next steps

- Split by date to measure performance on future periods
- Add land use from MapBiomas and a full year of data
- Forecast monthly fire counts with a time-series model

## Author

Gustavo Balbi Queiroz · [LinkedIn](https://www.linkedin.com/in/gustavo-balbi) · [Portfolio](https://gustavobalbi.vercel.app)
