from ccds.modeling.promotion import should_promote


def test_promotes_better_model():
    assert should_promote(0.95, 0.90) is True


def test_keeps_model_when_scores_are_equal():
    assert should_promote(0.90, 0.90) is False


def test_keeps_model_when_new_score_is_lower():
    assert should_promote(0.85, 0.90) is False


def test_promotes_when_production_score_is_missing():
    assert should_promote(0.90, None) is True