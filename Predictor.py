import pandas as pd
import numpy as np
import nflreadpy as nfl
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score, precision_score
import createCSV as csv
###pd.set_option('display.max_rows', None)
###pd.set_option('display.max_columns', None)

class ML:

    def __init__(self):
        self.data = None
        self.train_data = None
        self.test_data = None
        self.predictors = None
        self.rf = None
        self.pred = None
    
    def load_data(self, filename):
        self.data = pd.read_csv(filename)
        self.object_convert()
        self.train_test_split()

    def create_data(self, seasons, test = False, test_size=0.2):
        nfl_data = csv.NFL()
        nfl_data.fetch_nfl_data(seasons)
        self.data = nfl_data.data
        self.object_convert()
        if test:
            self.train_test_split(test_size=test_size)

    def object_convert(self):
        self.data['team_num'] = self.data['team'].astype('category').cat.codes
        self.data['opponent_team_num'] = self.data['opponent_team'].astype('category').cat.codes
        self.data['season_type_num'] = self.data['season_type'].astype('category').cat.codes

    def train_test_split(self, test_size=0.2):
        if self.data is None:
            raise ValueError("Data not loaded. Please load data before splitting.")
        
        self.train_data = self.data[self.data['week'] < (self.data['week'].max() 
                                                     * (1 - test_size))]
        self.test_data = self.data[self.data['week'] >= (self.data['week'].max()
                                                     * (1 - test_size))]

    def fit_model(self, predictors=['venue', 'opponent_team_num', 'week'
                                    , 'offensive_score_rolling', 'defensive_score_rolling',
                                    'special_teams_score_rolling'],
                   n_estimators=50, min_samples_split=10, random_state=1):

        if self.train_data is None or self.test_data is None:
            raise ValueError("Train and test data not available. " \
            "Please split the data first.")

        self.predictors = predictors
        self.rf = RandomForestClassifier(n_estimators=n_estimators,
                                          min_samples_split=min_samples_split,
                                            random_state=random_state)
        self.rf.fit(self.train_data[self.predictors], self.train_data['result'])

    def test_predict(self):

        if self.test_data is None or self.predictors is None:
            raise ValueError("Test data or predictors not available. "
                                "Please ensure data is split and model is fitted.")

        self.pred = self.rf.predict(self.test_data[self.predictors])
        accuracy = accuracy_score(self.test_data['result'], self.pred)
        print(f"Model Accuracy: {accuracy}")

        combined = pd.DataFrame(dict(actual=self.test_data['result'],
                                      prediction=self.pred))
        print(pd.crosstab(index=combined['actual'], columns=combined['prediction'],
                      rownames=['Actual'], colnames=['Predicted'], margins=True))

    def extra_stats(self):
        if self.test_data is None or self.pred is None:
            raise ValueError("Test data or predictions not available. "
                                "Please ensure data is split and predictions are made.")
        precision = precision_score(self.test_data['result'], self.pred)
        print(f"Precision Score: {precision}")
        importances = pd.Series(self.rf.feature_importances_, index=self.predictors)
        print(importances.sort_values(ascending=False))

    def actual_predict(self, predictors = ['venue', 'opponent_team_num', 'week'
                                    , 'offensive_score_rolling', 'defensive_score_rolling',
                                    'special_teams_score_rolling'],
                                    n_estimators=50, min_samples_split=10, random_state=1):
        if self.data is None:
            raise ValueError("Data  not available."
                                "Please ensure data is loaded.")
        next_week = self.data.loc[self.data['result'].isna(), 'week'].min()
        
        self.train_data = self.data[(self.data['week'] < (next_week)) |
                                    (self.data['season'] < 2025)]
        self.test_data = self.data[(self.data['week'] == (next_week)) &
                                    (self.data['season'] == 2025)]

        self.fit_model(predictors, n_estimators, min_samples_split, random_state)
        
        home_games = self.test_data[self.test_data['venue'] == 1].copy()
        predictions = self.rf.predict(home_games[self.predictors])
        
        results = pd.DataFrame({
            'home_team': home_games['team'].values,
            'away_team': home_games['opponent_team'].values, 
            'prediction': predictions
        })
        
        results['predicted_winner'] = np.where(
            results['prediction'] == 1, 
            results['home_team'],
            np.where(results['prediction'] == -1, 
                    results['away_team'], 
                    'Tie')
        )
        
        print(results[['home_team', 'away_team', 'predicted_winner']])

### Example Usage for actual Prediction:

ml = ML()
ml.create_data(2025)
ml.actual_predict()

### Example Usage for testing with historical data:

ml = ML()
ml.create_data(seasons=[2021, 2022, 2023, 2024], test=True)
ml.fit_model()
ml.test_predict()




