"""Wspólny styl wykresów do pracy."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

LABEL_COLORS = {"bonafide": "#2a78d6", "spoof": "#eb6834"}
LABEL_NAMES = {"bonafide": "prawdziwe", "spoof": "fałszywe"}
NEUTRAL_COLOR = "#dcdbd7"
REFERENCE_COLOR = "#52514e"


def decimal_comma(value: float, digits: int = 2) -> str:
    """Formatuje liczbę z przecinkiem dziesiętnym, np. 0,83."""
    return f"{value:.{digits}f}".replace(".", ",")


def style_axes(ax: plt.Axes, categorical_y: bool = False) -> None:
    """Usuwa górną i prawą ramkę oraz ustawia przecinek dziesiętny na osiach liczbowych."""
    ax.spines[["top", "right"]].set_visible(False)
    # :g pomija zbędne zera, np. 0.50 -> 0.5
    formatter = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(formatter)
    if not categorical_y:
        ax.yaxis.set_major_formatter(formatter)
