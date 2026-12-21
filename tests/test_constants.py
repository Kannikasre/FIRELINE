"""Constraint C1: grid, resolution and time step are fixed by the brief."""
from fireline.core.config import load_sim_constants


def test_brief_constants() -> None:
    c = load_sim_constants()
    assert (c.rows, c.cols) == (64, 64)
    assert c.cell_size_m == 100
    assert c.step_minutes == 10


def test_window_size_and_steps() -> None:
    c = load_sim_constants()
    assert c.rows * c.cell_size_m == 6400
    assert c.steps_per_episode == 144
