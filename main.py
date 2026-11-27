
import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict
)


def main():
    """Declaration des arguments et execution des etapes du pipeline."""

    # Declaration des arguments
    parser = argparse.ArgumentParser()

    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--save", action="store_true", help="Save the model")
    parser.add_argument("--load", action="store_true", help="Load the model")
    parser.add_argument("--predict", action="store_true", help="Make predictions")

    args = parser.parse_args()

    # Prepare data
    if args.prepare:
        prepare_data()
        print("Data prepared.")

    # Train model
    if args.train:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    # Evaluate model
    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    # Make predictions
    if args.predict:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        preds = predict(x_test)
        print("First 10 predictions:", preds[:10])

    # Save model
    if args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model saved.")

    # Load model
    if args.load:
        model = load_model()
        print("Model loaded successfully.")


if __name__ == "__main__":
    main()

