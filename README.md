# Box Office Earnings Estimator

**Project by Varad Kulkarni**  
**Certificate Program in Business Analytics in Gen and Agentic AI**

## Project summary

I built a linear regression model to estimate a movie's worldwide box-office gross before release. The model uses production budget, release timing, sequel status, and MPAA rating. I compare its results with an average-based baseline and measure performance with MAE and R-squared.

The estimator returns a point prediction and an approximate error range based on historical test errors for movies in similar budget groups.

## Project files

- notebooks/box_office_estimator.ipynb: complete analysis, visualizations, model comparison, error analysis, and estimator example.
- src/box_office.py: data preparation, feature engineering, model fitting, and reusable estimator.
- run_project.py: command-line program that trains the models and saves outputs.
- download_data.py: downloads the movie dataset.
- data/movies_project.csv: input dataset.

## Method

The target is worldwide gross, converted to USD millions. Model features are budget in USD millions, summer release, holiday release, sequel, and rated_r. The rated_r feature is 1 for an R rating and 0 for every other or missing rating.

I define summer releases as May through August and holiday releases as November and December. Sequel status is identified from numeric or installment markers in the title.

Rows missing a title, release date, budget, or gross are removed. Movies with budget below USD 1 million and movies with non-positive gross are also removed. Large-gross movies remain in the data.

I split the data into 70% training and 30% test data using a fixed random seed. The average baseline predicts the training-set mean. I compare it with a budget-only linear regression and a full linear regression using all five features.

## Findings

After cleaning 3,201 records, I retained 2,957 movies. The average baseline had test MAE of USD 93.65 million and R-squared of approximately 0.00. The budget-only model had MAE of USD 66.42 million and R-squared of 0.437. The full model had MAE of USD 65.74 million and R-squared of 0.466.

The full model's budget coefficient was 2.797. In this dataset, an additional USD 1 million of budget was associated with about USD 2.80 million in predicted gross, holding the other features fixed.

The average absolute error was USD 34.96 million for the under-USD-20-million budget group, USD 65.00 million for the USD-20-million-to-under-USD-60-million group, and USD 139.68 million for the USD-60-million-and-above group.

## Limitations

The model uses only a small set of pre-release features. It does not include cast, director, marketing, distribution, competition, or audience response. Seasonal and sequel features use simple rules. Rare blockbuster outcomes produce large errors, and the historical error range cannot guarantee a new movie's earnings.

## Run in VS Code

Open this folder in VS Code. In the PowerShell terminal, run:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python run_project.py

The command saves model metrics, predictions, coefficients, budget-band errors, a cleaning summary, and the fitted model in outputs.

To run the notebook, open notebooks/box_office_estimator.ipynb, select the .venv Python environment as its kernel, and choose Run All.

## Upload to GitHub

Create an empty GitHub repository. In the VS Code terminal, run:

    git init
    git add .
    git commit -m "Build movie box office estimator project"
    git branch -M main
    git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
    git push -u origin main

Replace the example remote address with the URL of your repository. The CSV is excluded from Git commits; download_data.py retrieves the dataset after cloning.

## Data source

The movie dataset is sourced from the public movies.csv gist:  
https://gist.github.com/jheer/4dee9b65d5f4cab64235e28d0e4010dc
