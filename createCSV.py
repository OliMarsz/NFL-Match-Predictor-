import pandas as pd
import nflreadpy as nfl
import numpy as np
###pd.set_option('display.max_columns', None)
###pd.set_option('display.max_rows', None)

class NFL:
    def __init__(self):
        self.data = None
        self.schedules = None

    def fetch_nfl_data(self, seasons):
        NFLdata = nfl.load_team_stats(seasons=seasons)
        self.data = NFLdata.to_pandas()
        self.add_results(seasons) 
        self.add_next()
        self.add_allowed()
        self.add_cumulative()
        self.add_rolling()
    
    def add_results(self, seasons):

        if self.data is None:
            raise ValueError("Data not loaded. Please load data before adding results.")
        
        schedule_data = nfl.load_schedules(seasons)
        schedule_data = schedule_data.to_pandas()
        home_result = np.where(
            schedule_data["home_score"] > schedule_data["away_score"], 1,
            np.where(schedule_data["home_score"] < schedule_data["away_score"], 
                     -1, 0)
        )
        away_result = np.where(
            schedule_data["home_score"] > schedule_data["away_score"], -1,
            np.where(schedule_data["home_score"] < schedule_data["away_score"], 
                     1, 0)
        )
        results_home = pd.DataFrame({
            "season": schedule_data["season"].values,
            "week": schedule_data["week"].values,
            "team": schedule_data["home_team"].values,
            "venue": 1,
            "result": home_result
            })
        
        results_away = pd.DataFrame({
            "season": schedule_data["season"].values,
            "week": schedule_data["week"].values,
            "team": schedule_data["away_team"].values,
            "venue": 0,
            "result": away_result
            })

        results_data = pd.concat([results_home, results_away], ignore_index=True)

        self.data = pd.merge(self.data, results_data,
                             on=["season", "week", "team"], how="left")
        
    def add_allowed(self):
        if self.data is None:
            raise ValueError("Data not loaded. Please load data before adding "
            "allowed stats.")
        
        offensive_cols = ['passing_tds', 'passing_yards', 'rushing_yards', 'rushing_tds']
        curr_stats = self.data[['season', 'week', 'team', 'opponent_team'] + offensive_cols].copy()
        opp_stats = curr_stats.rename(columns={'team': 'opponent_team', 'opponent_team': 'team'})
        opp_stats = opp_stats.rename(columns={col: f"allowed_{col}" for col in offensive_cols})
        opp_stats = opp_stats.drop(columns=['opponent_team'])

        self.data = pd.merge(self.data, opp_stats, on=['season', 'week', 'team'], how='left')   

    def add_cumulative(self):
        if self.data is None:
            raise ValueError("Data not loaded. Please load data before adding " \
            "cumulative stats.")
        
        cols = self.data.columns[5:]
        cumulative_data = self.data.copy()
        exclude = [86, 87, 88]
        cols = [c for i, c in enumerate(self.data.columns) 
                if 5 <= i and i not in exclude]
        cumulative_data[cols] = cumulative_data.groupby(['season', 'team'])[
            cols].cumsum()
        cumulative_data[cols] = cumulative_data[cols].div(cumulative_data.
                                    groupby(['season', 'team'])["week"].cumcount() + 1, axis=0
                                    )
    
        scores = pd.DataFrame({
            'offensive_score': (
            cumulative_data['passing_yards'] / 25 +
            cumulative_data['passing_tds'] * 4 +
            cumulative_data['rushing_yards'] / 8 +
            cumulative_data['rushing_tds'] * 6 +
            cumulative_data['receiving_yards'] / 8 +
            cumulative_data['receiving_tds'] * 6 +
            cumulative_data['passing_first_downs'] * 0.5 +
            cumulative_data['rushing_first_downs'] * 1 +
            cumulative_data['receiving_first_downs'] * 1 -
            cumulative_data['passing_interceptions'] * 4 -
            cumulative_data['sacks_suffered'] * 2 -
            cumulative_data['sack_yards_lost'] / 8 -
            cumulative_data['rushing_fumbles'] * 3 -
            cumulative_data['receiving_fumbles'] * 3
            ),
            'defensive_score': (
            cumulative_data['def_tackles_solo'] * 0.5 +
            cumulative_data['def_tackles_for_loss'] * 2 +
            cumulative_data['def_sacks'] * 3 +
            cumulative_data['def_qb_hits'] * 1 +
            cumulative_data['def_interceptions'] * 4 +
            cumulative_data['def_pass_defended'] * 1 +
            cumulative_data['def_fumbles_forced'] * 2 +
            cumulative_data['def_tds'] * 6 +
            cumulative_data['def_safeties'] * 4 -
            cumulative_data['allowed_passing_yards'] / 20 -
            cumulative_data['allowed_rushing_yards'] / 10 -
            cumulative_data['allowed_passing_tds'] * 3 -
            cumulative_data['allowed_rushing_tds'] * 4
        ),
            'special_teams_score': (
            cumulative_data['punt_return_yards'] / 10 +
            cumulative_data['kickoff_return_yards'] / 20 +
            cumulative_data['special_teams_tds'] * 6 +
            cumulative_data['fg_made'] * 3 +
            cumulative_data['fg_made_50_59'] * 1 +
            cumulative_data['fg_made_60_'] * 2 +
            cumulative_data['pat_made'] * 1 -
            cumulative_data['fg_missed'] * 2 -
            cumulative_data['fg_blocked'] * 1 -
            cumulative_data['pat_missed'] * 2 -
            cumulative_data['pat_blocked'] * 1
        )
        }, index=cumulative_data.index)

        self.data = pd.concat([self.data, scores], axis=1)

    def add_rolling(self):
        if self.data is None:
            raise ValueError("Data not loaded. Please load data before adding "
                             "rolling stats.")
        
        cols = self.data.columns[5:]
        cumulative_data = self.data.copy()
        exclude = [86, 87, 88]
        cols = [c for i, c in enumerate(self.data.columns) 
                if 5 <= i and i not in exclude]
        cumulative_data = cumulative_data.sort_values(by=['season', 'team', 'week'])
        cumulative_data[cols] = cumulative_data.groupby(['season', 'team'])[
            cols].rolling(3, closed= 'left', 
                          min_periods=1).mean().reset_index(level=['season','team'], drop=True)
        
    
        scores = pd.DataFrame({
            'offensive_score_rolling': (
            cumulative_data['passing_yards'] / 25 +
            cumulative_data['passing_tds'] * 4 +
            cumulative_data['rushing_yards'] / 8 +
            cumulative_data['rushing_tds'] * 6 +
            cumulative_data['receiving_yards'] / 8 +
            cumulative_data['receiving_tds'] * 6 +
            cumulative_data['passing_first_downs'] * 0.5 +
            cumulative_data['rushing_first_downs'] * 1 +
            cumulative_data['receiving_first_downs'] * 1 -
            cumulative_data['passing_interceptions'] * 4 -
            cumulative_data['sacks_suffered'] * 2 -
            cumulative_data['sack_yards_lost'] / 8 -
            cumulative_data['rushing_fumbles'] * 3 -
            cumulative_data['receiving_fumbles'] * 3
            ),
            'defensive_score_rolling': (
            cumulative_data['def_tackles_solo'] * 0.5 +
            cumulative_data['def_tackles_for_loss'] * 2 +
            cumulative_data['def_sacks'] * 3 +
            cumulative_data['def_qb_hits'] * 1 +
            cumulative_data['def_interceptions'] * 4 +
            cumulative_data['def_pass_defended'] * 1 +
            cumulative_data['def_fumbles_forced'] * 2 +
            cumulative_data['def_tds'] * 6 +
            cumulative_data['def_safeties'] * 4 -
            cumulative_data['allowed_passing_yards'] / 20 -
            cumulative_data['allowed_rushing_yards'] / 10 -
            cumulative_data['allowed_passing_tds'] * 3 -
            cumulative_data['allowed_rushing_tds'] * 4
        ),
            'special_teams_score_rolling': (
            cumulative_data['punt_return_yards'] / 10 +
            cumulative_data['kickoff_return_yards'] / 20 +
            cumulative_data['special_teams_tds'] * 6 +
            cumulative_data['fg_made'] * 3 +
            cumulative_data['fg_made_50_59'] * 1 +
            cumulative_data['fg_made_60_'] * 2 +
            cumulative_data['pat_made'] * 1 -
            cumulative_data['fg_missed'] * 2 -
            cumulative_data['fg_blocked'] * 1 -
            cumulative_data['pat_missed'] * 2 -
            cumulative_data['pat_blocked'] * 1
        )
        }, index=cumulative_data.index)

        self.data = pd.concat([self.data, scores], axis=1)
        
    def create_csv(self, filename):
        self.data.to_csv(f"C:\\Users\\Oliver\\Downloads\\Machine Learning\\{filename}.csv",
                          index=False
                          )
        
    def add_next(self):
        if self.data is None:
            raise ValueError("Data not loaded. Please load data before adding next opponent.")

        schedules = nfl.load_schedules(seasons = [2025])
        schedules = schedules.to_pandas()
        next_week = schedules.loc[schedules['result'].isna(), 'week'].min()
        upcoming_games_schedule = schedules[(schedules['result'].isna()) & 
                                   (schedules['week'] == next_week)]
                                   
        home_teams = pd.DataFrame({
            'season': upcoming_games_schedule['season'],
            'week': upcoming_games_schedule['week'],
            'team': upcoming_games_schedule['home_team'],
            'season_type': upcoming_games_schedule['game_type'],
            'opponent_team': upcoming_games_schedule['away_team'],
            'venue': 1,

        })
        away_teams = pd.DataFrame({
            'season': upcoming_games_schedule['season'],
            'week': upcoming_games_schedule['week'],
            'team': upcoming_games_schedule['away_team'],
            'season_type': upcoming_games_schedule['game_type'],
            'opponent_team': upcoming_games_schedule['home_team'],
            'venue': 0,
        })

        upcoming_games = pd.concat([home_teams, away_teams], ignore_index=True)
        upcoming_games = upcoming_games.groupby(['team']).first().reset_index()
        self.data = pd.concat([self.data, upcoming_games], ignore_index=True)
        

class NFLTeam(NFL):
    def __init__(self, team: str):
        self.team = team
        self.data = None
        self.schedules = None
        self.players = None
        
    def create_csv(self, filename):
        self.data.to_csv(f"C:\\Users\\Oliver\\Downloads\\Machine Learning\\{filename}.csv", 
                         index=False
                         )
    
    def fetch_team_data(self, seasons):
        NFLdata = super().fetch_nfl_data(seasons)
        self.data = NFLdata[NFLdata['team'].str.contains(self.team, case=False, na=False)]

### Used for testing individual season 

### = NFL()
###X.fetch_nfl_data(seasons=[2025])
###X.create_csv('nfl_data_20253')
