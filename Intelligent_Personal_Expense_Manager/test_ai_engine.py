from ai_engine import ExpenseAI

def test_category_model_predicts_food():
    ai = ExpenseAI()
    assert ai.predict_category("campus lunch") == "Food"

def test_category_model_predicts_transport():
    ai = ExpenseAI()
    assert ai.predict_category("bus pass") == "Transport"
