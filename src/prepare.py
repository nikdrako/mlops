from pathlib import Path
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    input_path = Path("data/raw/house_rent.csv")
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    test_size = params["test_size"]
    random_state = params["random_state"]
    sample_size = params["sample_size"]

    df = pd.read_csv(input_path)

    # Sample to manageable size (original is 10M rows)
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=random_state)

    # Drop columns not useful for prediction
    df = df.drop(columns=['Property ID', 'Posted On', 'Area Locality'])

    # Parse Floor column into floor_num and total_floors
    def parse_floor(val):
        try:
            parts = str(val).split(' out of ')
            floor_num = parts[0].strip()
            total = int(parts[1]) if len(parts) > 1 else None
            if floor_num.lower() == 'ground':
                floor_num = 0
            else:
                floor_num = int(floor_num)
            return pd.Series([floor_num, total])
        except (ValueError, IndexError):
            return pd.Series([None, None])

    df[['Floor_Num', 'Total_Floors']] = df['Floor'].apply(parse_floor)
    df = df.drop(columns=['Floor'])

    # Building age
    df['Building_Age'] = 2022 - df['Year Built']
    df = df.drop(columns=['Year Built'])

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
    )


    train_df.to_csv(output_dir / 'train.csv', index=False)
    test_df.to_csv(output_dir / 'test.csv', index=False)

    print('Train shape:', train_df.shape)
    print('Test shape:', test_df.shape)


if __name__ == '__main__':
    main()
