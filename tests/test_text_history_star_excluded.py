import pandas as pd

from src.text_history_star_excluded import build_star_excluded_fold_specs


def test_build_star_excluded_fold_specs_splits_stars_and_controls():
    examples = pd.DataFrame(
        {
            "player_a_name": ["Star A", "Star B", "Control A", "Control B"],
            "player_b_name": ["Control C", "Control D", "Star C", "Star D"],
        }
    )

    folds = build_star_excluded_fold_specs(
        examples,
        {"Star A", "Star B", "Star C", "Star D"},
        folds=2,
    )

    assert len(folds) == 2
    assert folds[0]["heldout_star_player_names"]
    assert folds[0]["eval_control_player_names"]
    assert set(folds[0]["heldout_star_player_names"]).isdisjoint(
        folds[1]["heldout_star_player_names"]
    )
