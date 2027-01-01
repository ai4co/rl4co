import pytest
import torch

from rl4co.envs import PCTSPEnv, SPCTSPEnv


@pytest.mark.parametrize("env_cls", [PCTSPEnv, SPCTSPEnv])
@pytest.mark.parametrize(
    ("required_prize", "depot_allowed"),
    [(0.5, True), (1.0, True), (1.5, False)],
)
def test_pctsp_uses_configured_prize_for_depot_and_validation(
    env_cls, required_prize, depot_allowed
):
    env = env_cls(generator_params={"num_loc": 2, "prize_required": required_prize})
    data = env.generator([1])
    prizes = torch.tensor([[0.75 if required_prize < 1.0 else 1.25, 0.125]])
    data.set("deterministic_prize", prizes)
    data.set("stochastic_prize", prizes)
    initial_state = env.reset(data)

    state = env.step(initial_state.clone().set("action", torch.tensor([1])))["next"]
    assert state["action_mask"][0, 0].item() == depot_allowed

    partial_tour = torch.tensor([[1, 0]])
    if depot_allowed:
        assert torch.isfinite(
            env.get_reward(initial_state, partial_tour, check_solution=True)
        ).all()
    else:
        with pytest.raises(AssertionError, match="Total prize"):
            env.get_reward(initial_state, partial_tour, check_solution=True)

    # The all-visited fallback still permits returning to the depot when
    # the realized prizes cannot meet the requested target.
    state = env.step(state.set("action", torch.tensor([2])))["next"]
    assert state["action_mask"][0, 0].item()
    full_tour = torch.tensor([[1, 2, 0]])
    assert torch.isfinite(env.get_reward(initial_state, full_tour, check_solution=True)).all()
