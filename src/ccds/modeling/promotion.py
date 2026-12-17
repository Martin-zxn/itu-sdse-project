import json
import os
from urllib.request import urlopen


def should_promote(train_model_score, prod_model_score):
    if not 0 <= train_model_score <= 1:
        raise ValueError("Invalid training F1-score")

    if prod_model_score is None:
        return True

    if not 0 <= prod_model_score <= 1:
        raise ValueError("Invalid production F1-score")

    return train_model_score > prod_model_score


def main():
    train_model_score = float(os.environ["TRAIN_MODEL_SCORE"])
    endpoint = os.environ["PROD_ENDPOINT"]

    # Get the score of the currently deployed model.
    with urlopen(f"{endpoint}/version", timeout=30) as response:
        production = json.load(response)

    if not production.get("model_version") or production["model_version"] == "unknown":
        raise ValueError("Production model version is unavailable")

    prod_model_score = production.get("test_f1_score")

    print(f"Training F1-score: {train_model_score}")
    print(f"Production F1-score: {prod_model_score}")

    promote = should_promote(train_model_score, prod_model_score)

    if promote:
        print("Promoting the trained model.")
    else:
        print("Keeping the current production model.")

    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"promote={str(promote).lower()}\n")


if __name__ == "__main__":
    main()