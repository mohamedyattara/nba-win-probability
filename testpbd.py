from nba_api.stats.endpoints import playbyplayv3

game_id = "0022200001"

pbp = playbyplayv3.PlayByPlayV3(game_id=game_id)

df = pbp.get_data_frames()[0]

print(df.head())