from sklearn.datasets import make_classification

from model_pipeline import train_model, evaluate_model


def test_train_and_evaluate():
    x, y = make_classification(n_samples=200, n_features=8, random_state=1)
    model = train_model(x, y)
    accuracy = evaluate_model(model, x, y)
    assert 0.0 <= accuracy <= 1.0
