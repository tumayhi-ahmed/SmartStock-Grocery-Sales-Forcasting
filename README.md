# SmartStock dashboard: Ayman Grocers

Interactive dashboard for the CDS590 consultancy practicum project **SmartStock** by Tumayhi Ahmed
(Universiti Sains Malaysia, supervisor PM Dr. Cheah Yu-N), carried out with Ayman Grocers, Penang.

## Pages

| Page | What it shows |
|---|---|
| Overview | Sales, receipts and the top items |
| Sales forecast | Daily store sales for any chosen dates (LSTM), and the accuracy of all five store-sales models |
| Item forecast | Choose an item and a future week to see how much should sell, with the history and a SHAP explanation |
| Sales seasons | Sales against normal, festival effects and calendar tests (Objective 1) |
| Weekly order | Next week's forecast and a suggested action for every item |
| Model accuracy | Accuracy of the item models (Objective 2) |

## Run it locally

```
pip install -r requirements.txt
streamlit run app/ayman_dashboard.py
```

## Folder structure

```
app/ayman_dashboard.py        the Streamlit app (entry point)
app/sales_forecast.py         LSTM forecasts of daily store sales
data/processed/ayman/         cleaned daily and weekly sales (aggregated; no receipts or customer data)
data/calendars/               Penang public holidays, festivals, school holidays, Ramadan, pay-days
outputs/ayman/obj1/           Objective 1 results (sales seasons, store-sales models, trained LSTM)
outputs/ayman/obj2/           Objective 2 results (item forecasts, back-test, SHAP)
```

The results are produced by the analysis scripts of the project (cleaning, EDA, Objective 1 and Objective 2),
which are not needed to run the dashboard.

The sales data belongs to Ayman Grocers and is shared under a non-disclosure agreement; keep this repository private.
