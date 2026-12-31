from itoa.simulation.scenarios import validate_scenarios

def test_ten_scenarios():
    assert len(validate_scenarios())==10
