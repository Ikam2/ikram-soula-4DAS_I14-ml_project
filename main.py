"""Point d'entrée du pipeline : exécute les étapes via des arguments en ligne de commande."""

import argparse

import pandas as pd

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline ML - Diabetes 130-US Hospitals"
    )
    parser.add_argument("--prepare", action="store_true", help="Prépare les données")
    parser.add_argument(
        "--train", action="store_true", help="Entraîne le modèle et le sauvegarde"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évalue le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Calcule les scores de risque et les enregistre",
    )
    parser.add_argument(
        "--save", action="store_true", help="Entraîne puis sauvegarde le modèle"
    )
    parser.add_argument(
        "--load", action="store_true", help="Charge le modèle sauvegardé"
    )
    args = parser.parse_args()

    if args.prepare:
        x_train, x_test, y_train, y_test = prepare_data()
        print(f"Train : {x_train.shape} | Test : {x_test.shape}")
        print("Data prepared.")

    if args.train:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.predict:
        x_train, x_test, y_train, y_test = prepare_data()
        scores = predict(x_test)
        pd.Series(scores, index=x_test.index, name="risk_score").to_csv(
            "predictions.csv"
        )
        print(f"Predictions saved to predictions.csv ({len(scores)} patients).")

    if args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.load:
        model = load_model()
        print("Model loaded.")


if __name__ == "__main__":
    main()
