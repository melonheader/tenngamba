import marimo

__generated_with = "0.19.9"
app = marimo.App()


@app.cell
def _():
    import os
    from pathlib import Path
    ##
    import pandas as pd

    return Path, os, pd


@app.cell
def _(Path, os):
    os.chdir(Path.cwd().parents[1])
    os.getcwd()
    return


@app.cell
def _(pd):
    ## Load in the WTP data
    links = ['http://tennis-data.co.uk/2000/2000.xls', 'http://tennis-data.co.uk/2001/2001.xls', 
             'http://tennis-data.co.uk/2002/2002.xls', 'http://tennis-data.co.uk/2003/2003.xls', 
             'http://tennis-data.co.uk/2004/2004.xls', 'http://tennis-data.co.uk/2005/2005.xls', 
             'http://tennis-data.co.uk/2006/2006.xls', 'http://tennis-data.co.uk/2007/2007.xls', 
             'http://tennis-data.co.uk/2008/2008.xls', 'http://tennis-data.co.uk/2009/2009.xls', 
             'http://tennis-data.co.uk/2010/2010.xls', 'http://tennis-data.co.uk/2011/2011.xls', 
             'http://tennis-data.co.uk/2012/2012.xls', 'http://tennis-data.co.uk/2013/2013.xlsx', 
             'http://tennis-data.co.uk/2014/2014.xlsx', 'http://tennis-data.co.uk/2015/2015.xlsx', 
             'http://tennis-data.co.uk/2016/2016.xlsx', 'http://tennis-data.co.uk/2017/2017.xlsx', 
             'http://tennis-data.co.uk/2018/2018.xlsx', 'http://tennis-data.co.uk/2019/2019.xlsx', 
             'http://tennis-data.co.uk/2020/2020.xlsx', 'http://tennis-data.co.uk/2021/2021.xlsx', 
             'http://tennis-data.co.uk/2022/2022.xlsx', 'http://tennis-data.co.uk/2023/2023.xlsx',
             'http://tennis-data.co.uk/2024/2024.xlsx', 'http://tennis-data.co.uk/2025/2025.xlsx',
             'http://tennis-data.co.uk/2026/2026.xlsx']
    ds_size = 0
    for link in links:
        ds_size += pd.read_excel(link).shape[0]
    return (links,)


@app.cell
def _(links, pd):
    pd.read_excel(links[0])
    return


@app.cell
def _():
    ## data preprocess
    ## Shall we start with Mr. Sackmann ratings?


    return


app._unparsable_cell(
    r"""
    import torch
    from torch.utils.data import Dataset, DataLoader, random_split
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    # --- Dummy Example Dataset ---
    class TennisDataset(Dataset):
        def __init__(self, data):
            self.data = data  # assume a list of dicts

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            sample = self.data[idx]
            return {
                'player_a': torch.tensor(sample['player_a'], dtype=torch.long),
                'player_b': torch.tensor(sample['player_b'], dtype=torch.long),
                'surface': torch.tensor(sample['surface'], dtype=torch.long),
                'court': torch.tensor(sample['court'], dtype=torch.long),
                'winner': torch.tensor(sample['winner'], dtype=torch.float32),
                'complexity': torch.tensor(sample['complexity'], dtype=torch.float32),
            }

    # --- Sample Fake Data for Illustration ---
    dummy_data = [{
        'player_a': 0, 'player_b': 1,
        'surface': 0, 'court': 1,
        'winner': 1, 'complexity': 3.5
    } for _ in range(1000)]

    dataset = TennisDataset(dummy_data)
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)

    # --- Initialize Model + Trainer ---
    from model import TennisMatchModel
    from trainer import TennisMatchTrainer

    num_players = 100
    player_hand_map = {i: i % 2 for i in range(num_players)}  # 0=R, 1=L
    player_elo_map = {i: 1500 + 50 * (i % 10) for i in range(num_players)}

    model = TennisMatchModel(
        num_players=num_players,
        player_hand_map=player_hand_map,
        player_elo_map=player_elo_map
    )

    lit_model = TennisMatchTrainer(model=model, lr=1e-3, refresh_every_n_epochs=5)

    trainer = Trainer(max_epochs=20, logger=CSVLogger(\"logs/\"), callbacks=[ModelCheckpoint(monitor=\"val/total_loss\")])
    trainer.fit(lit_model, train_loader, val_loader)
    trainer.test(lit_model, dataloaders=test_loader)

    """,
    name="_"
)


if __name__ == "__main__":
    app.run()
