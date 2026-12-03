import os

import numpy as np
import pandas as pd
import pytest

import model_pipeline as mp


@pytest.fixture
def data():
    x = pd.DataFrame({"race": ["A", "B"] * 20, "age": list(range(40))})
    y = np.array([0, 0, 0, 1] * 10)
    return x, y


@pytest.fixture
def model(data):
    return mp.train_model(*data)


class FakeModel:
    def predict_proba(self, x):
        return np.full((len(x), 2), 0.5)


def test_map_admission():
    assert mp.map_admission(1) == "Emergency"
    assert mp.map_admission(99) == "Inconnu"


def test_map_discharge():
    assert mp.map_discharge(1) == "Home"
    assert mp.map_discharge(999) == "Other"


def test_map_source():
    assert mp.map_source(7) == "Emergency room"
    assert mp.map_source(999) == "Inconnu"


def test_group_specialty():
    assert mp.group_specialty("Surgery-General") == "Surgery"
    assert mp.group_specialty("") == "Other"


def test_group_icd9():
    assert mp.group_icd9("250.83") == "Diabète"
    assert mp.group_icd9(np.nan) == "Aucun"
    assert mp.group_icd9("V45") == "Autre"
    assert mp.group_icd9("460") == "Respiratoire"


@pytest.mark.skipif(not os.path.exists("data/diabetic_data.csv"), reason="no data")
def test_prepare_data():
    x_train, x_test, y_train, y_test = mp.prepare_data()
    assert len(x_train) + len(x_test) == 69977
    assert len(x_train) == len(y_train)


def test_prepare_data_bad_file(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(AssertionError):
        mp.prepare_data(path)


def test_make_prep(data):
    x, _ = data
    prep = mp.make_prep(x).fit(x)
    assert prep.transform(x).shape == (40, 3)
    unknown = pd.DataFrame({"race": ["Z"], "age": [5]})
    assert prep.transform(unknown)[0, :2].sum() == 0


def test_train_model(model, data):
    assert len(model.predict(data[0])) == 40


def test_train_model_one_positive(data):
    x, _ = data
    y = np.array([1] + [0] * 39)
    assert len(mp.train_model(x, y).predict(x)) == 40


def test_top10():
    assert mp.top10([1] + [0] * 9, np.arange(10, 0, -1)) == 1.0
    assert mp.top10([0], [0.3]) == 0.0


def test_evaluate_model(model, data):
    result = mp.evaluate_model(model, *data)
    assert 0 <= result["roc_auc"] <= 1


def test_evaluate_model_constant_scores(data):
    result = mp.evaluate_model(FakeModel(), *data)
    assert result["roc_auc"] == 0.5


def test_save_model(tmp_path):
    path = tmp_path / "m.joblib"
    mp.save_model({"v": 1}, path)
    assert path.exists()
    mp.save_model({"v": 2}, path)
    assert mp.load_model(path) == {"v": 2}


def test_load_model(tmp_path):
    path = tmp_path / "m.joblib"
    mp.save_model([1, 2], path)
    assert mp.load_model(path) == [1, 2]
    with pytest.raises(FileNotFoundError):
        mp.load_model(tmp_path / "absent.joblib")


def test_predict(model, data, tmp_path):
    path = tmp_path / "m.joblib"
    mp.save_model(model, path)
    scores = mp.predict(data[0], path)
    assert ((scores >= 0) & (scores <= 1)).all()
    with pytest.raises(FileNotFoundError):
        mp.predict(data[0], tmp_path / "absent.joblib")
