import pandas as pd
from pathlib import Path
from typing import Optional
import pickle


class TennisDataLoader:
    """Loads and processes ATP tennis match data"""
    
    def __init__(self, data_dir: str = "data/jeffsackmann/tennis_atp"):
        self.data_dir = Path(data_dir)
        self.players_df = None
        self.matches_df = None
        self.player_id_to_idx = {}
        self.idx_to_player_id = {}
        self.player_hand_map = {}
        self.player_height_map = {}
        
    def load_players(self) -> pd.DataFrame:
        """Load player metadata"""
        players_path = self.data_dir / "atp_players.csv"
        self.players_df = pd.read_csv(players_path, dtype={'wikidata_id': str})
        
        # Clean and process player data
        self.players_df['hand'] = self.players_df['hand'].fillna('R')
        self.players_df['height'] = self.players_df['height'].fillna(
            self.players_df['height'].median()
        )
        
        print(f"Loaded {len(self.players_df)} players")
        return self.players_df
    
    def load_matches(self, start_year: int = 2000, end_year: int = 2024,
                     include_doubles: bool = False) -> pd.DataFrame:
        """Load match data for specified years
        
        Args:
            start_year: First year to load
            end_year: Last year to load (inclusive)
            include_doubles: If True, include doubles matches. If False, only singles.
        
        Returns:
            DataFrame with all loaded matches
        """
        match_files = []
        
        # Match file types to include
        # Main tour, Futures, and Qualifying/Challenger matches
        match_types = ['atp_matches', 'atp_matches_futures', 'atp_matches_qual_chall']
        
        if include_doubles:
            match_types.append('atp_matches_doubles')
        
        for year in range(start_year, end_year + 1):
            for match_type in match_types:
                match_file = self.data_dir / f"{match_type}_{year}.csv"
                if match_file.exists():
                    match_files.append(match_file)
        
        if not match_files:
            raise ValueError(f"No match files found for years {start_year}-{end_year}")
        
        # Load and concatenate all match data
        dfs = []
        for file in match_files:
            df = pd.read_csv(file)
            dfs.append(df)
        
        self.matches_df = pd.concat(dfs, ignore_index=True)
        print(f"Loaded {len(self.matches_df)} matches from {start_year} to {end_year}")
        print(f"  Match types: {', '.join(match_types)}")
        
        return self.matches_df
    
    def preprocess_matches(self, min_matches_per_player: int = 10) -> pd.DataFrame:
        """Clean and preprocess match data"""
        df = self.matches_df.copy()
        
        # Remove rows with missing critical data
        df = df.dropna(subset=['winner_id', 'loser_id', 'surface', 'score'])
        
        # Filter players with minimum match count
        winner_counts = df['winner_id'].value_counts()
        loser_counts = df['loser_id'].value_counts()
        all_counts = winner_counts.add(loser_counts, fill_value=0)
        valid_players = all_counts[all_counts >= min_matches_per_player].index
        
        df = df[df['winner_id'].isin(valid_players) & 
                df['loser_id'].isin(valid_players)]
        
        # Encode surface: Hard=0, Clay=1, Grass=2, Carpet=3
        # Carpet courts were common in the 70s-90s but are now rare
        surface_map = {'Hard': 0, 'Clay': 1, 'Grass': 2, 'Carpet': 3}
        df['surface_encoded'] = df['surface'].map(surface_map)
        df = df.dropna(subset=['surface_encoded'])
        df['surface_encoded'] = df['surface_encoded'].astype(int)
        
        # Encode court type: Outdoor=0, Indoor=1
        # Note: Raw data lacks court_type field, so we infer from tournament names
        # This heuristic is based on well-known indoor tournaments
        # Additionally, Carpet surface was historically played indoors
        df['court_type'] = 0  # Default to outdoor
        indoor_keywords = ['indoor', 'indoors', 'marseille', 'rotterdam', 'memphis', 
                          'montpellier', 'metz', 'basel', 'vienna', 'paris masters', 'stockholm']
        for keyword in indoor_keywords:
            df.loc[df['tourney_name'].str.lower().str.contains(keyword, na=False), 
                   'court_type'] = 1
        # Carpet surface is almost always indoor
        df.loc[df['surface'] == 'Carpet', 'court_type'] = 1
        
        # Calculate complexity from score (total games)
        df['complexity'] = df['score'].apply(self._calculate_complexity)
        
        # Filter out matches with invalid complexity
        df = df[df['complexity'] > 0]
        
        # Add age processing
        df['winner_age'] = df['winner_age'].fillna(df['winner_age'].median())
        df['loser_age'] = df['loser_age'].fillna(df['loser_age'].median())
        
        # Normalize ages: center at 25 (typical peak), scale unit is 10 years
        df['winner_age_norm'] = (df['winner_age'] - 25.0) / 10.0
        df['loser_age_norm'] = (df['loser_age'] - 25.0) / 10.0
        
        print(f"After preprocessing: {len(df)} matches, {len(valid_players)} players")
        print(f"  Age range: {df['winner_age'].min():.1f} - {df['winner_age'].max():.1f} years")
        
        self.matches_df = df
        return df
    
    def _calculate_complexity(self, score_str: str) -> int:
        """Calculate total games from score string"""
        try:
            # Examples: "6-4 6-4", "7-6(5) 6-4", "6-4 3-6 6-3"
            total_games = 0
            sets = score_str.replace('(', ' ').replace(')', ' ').split()
            
            for item in sets:
                if '-' in item:
                    games = item.split('-')
                    if len(games) == 2:
                        total_games += int(games[0]) + int(games[1])
            
            return total_games
        except Exception:
            return 0
    
    def build_player_mappings(self):
        """Create player ID to index mappings and feature maps"""
        # Get unique players from matches
        all_player_ids = pd.concat([
            self.matches_df['winner_id'],
            self.matches_df['loser_id']
        ]).unique()
        
        # Create index mapping
        self.player_id_to_idx = {pid: idx for idx, pid in enumerate(sorted(all_player_ids))}
        self.idx_to_player_id = {idx: pid for pid, idx in self.player_id_to_idx.items()}
        
        # Create hand and height maps using match data (fallback to player data)
        # Maps are indexed by player INDEX, not player ID
        for pid in all_player_ids:
            idx = self.player_id_to_idx[pid]
            
            hand = None
            height = None
            
            # Try to get from matches (winner side)
            winner_rows = self.matches_df[self.matches_df['winner_id'] == pid]
            if len(winner_rows) > 0:
                hand = winner_rows.iloc[0]['winner_hand']
                height = winner_rows.iloc[0]['winner_ht']
            
            # Try loser side if not found
            if pd.isna(hand) or pd.isna(height):
                loser_rows = self.matches_df[self.matches_df['loser_id'] == pid]
                if len(loser_rows) > 0:
                    if pd.isna(hand):
                        hand = loser_rows.iloc[0]['loser_hand']
                    if pd.isna(height):
                        height = loser_rows.iloc[0]['loser_ht']
            
            # Fallback to player database if still missing
            if (pd.isna(hand) or pd.isna(height)) and self.players_df is not None:
                player_row = self.players_df[self.players_df['player_id'] == pid]
                if len(player_row) > 0:
                    if pd.isna(hand):
                        hand = player_row.iloc[0]['hand']
                    if pd.isna(height):
                        height = player_row.iloc[0]['height']
            
            # Final defaults if still missing
            if pd.isna(hand):
                hand = 'R'
            if pd.isna(height):
                height = 185.0
            
            # Convert hand to index: R=0, L=1 - store by player INDEX
            self.player_hand_map[idx] = 0 if (hand == 'R') else 1
            self.player_height_map[idx] = float(height)
        
        print(f"Built mappings for {len(self.player_id_to_idx)} players")
    
    def prepare_training_data(self) -> pd.DataFrame:
        """Prepare final training dataset with encoded features"""
        df = self.matches_df.copy()
        
        # Map player IDs to indices
        df['player_a_idx'] = df['winner_id'].map(self.player_id_to_idx)
        df['player_b_idx'] = df['loser_id'].map(self.player_id_to_idx)
        df['winner_is_a'] = 1  # Winner is always player A in this setup
        df['age_a'] = df['winner_age_norm']  # Player A's normalized age
        df['age_b'] = df['loser_age_norm']    # Player B's normalized age
        
        # Also create reversed version (loser as player A) for data augmentation
        df_reversed = df.copy()
        df_reversed['player_a_idx'] = df['player_b_idx']
        df_reversed['player_b_idx'] = df['player_a_idx']
        df_reversed['winner_is_a'] = 0
        df_reversed['age_a'] = df['loser_age_norm']  # Reversed: loser is now A
        df_reversed['age_b'] = df['winner_age_norm']  # Reversed: winner is now B
        
        # Combine both versions
        final_df = pd.concat([df, df_reversed], ignore_index=True)
        
        # Shuffle
        final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Drop rows with NaN complexity (defensive programming for old data)
        final_df = final_df.dropna(subset=['complexity'])
        
        # Ensure complexity is numeric and positive
        final_df = final_df[final_df['complexity'] > 0]
        
        # Cap extremely high complexity values (games > 100 are outliers/errors)
        final_df['complexity'] = final_df['complexity'].clip(upper=100)
        
        # Quantize complexity into bins (better than z-scaling for discrete game counts)
        # Bins: 0-18 games (quick), 19-24 (normal), 25-30 (long), 31+ (very long)
        # Use cut with explicit handling of edge cases
        final_df['complexity_norm'] = pd.cut(
            final_df['complexity'],
            bins=[-float('inf'), 18, 24, 30, float('inf')],
            labels=[0, 1, 2, 3],
            include_lowest=True
        )
        
        # Fill any remaining NaN with default category (should not happen, but defensive)
        final_df['complexity_norm'] = final_df['complexity_norm'].fillna(1)  # Default to "normal"
        
        # Convert to int safely
        final_df['complexity_norm'] = final_df['complexity_norm'].astype(int)
        
        # Final sanity check - drop any rows that still have issues
        final_df = final_df.dropna(subset=['complexity_norm'])
        
        return final_df
    
    def save_mappings(self, path: str = "data/player_mappings.pkl"):
        """Save player mappings for later use"""
        mappings = {
            'player_id_to_idx': self.player_id_to_idx,
            'idx_to_player_id': self.idx_to_player_id,
            'player_hand_map': self.player_hand_map,
            'player_height_map': self.player_height_map
        }
        with open(path, 'wb') as f:
            pickle.dump(mappings, f)
        print(f"Saved player mappings to {path}")
    
    def load_mappings(self, path: str = "data/player_mappings.pkl"):
        """Load player mappings"""
        with open(path, 'rb') as f:
            mappings = pickle.load(f)
        self.player_id_to_idx = mappings['player_id_to_idx']
        self.idx_to_player_id = mappings['idx_to_player_id']
        self.player_hand_map = mappings['player_hand_map']
        self.player_height_map = mappings['player_height_map']
        print(f"Loaded player mappings from {path}")
    
    def get_num_players(self) -> int:
        """Get total number of unique players"""
        return len(self.player_id_to_idx)
    
    def get_player_name(self, player_id: int) -> Optional[str]:
        """Get player name from ID"""
        if self.players_df is None:
            return None
        
        player_row = self.players_df[self.players_df['player_id'] == player_id]
        if len(player_row) > 0:
            row = player_row.iloc[0]
            return f"{row['name_first']} {row['name_last']}"
        return None
