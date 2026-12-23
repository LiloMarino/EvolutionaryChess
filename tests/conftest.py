import os
import shutil
from pathlib import Path

import pytest

from evochess.training.train import STOCKFISH_ENV

# A variável sai do ambiente antes de qualquer fixture, inclusive as de módulo: ela liga o
# Stockfish em todo treino criado, e aqui só diz aos testes do motor onde ele está.
STOCKFISH = Path(
    os.environ.pop(STOCKFISH_ENV, None) or shutil.which("stockfish") or "/usr/games/stockfish"
)


@pytest.fixture
def stockfish_path() -> Path:
    """O executável do Stockfish; sem ele instalado, o teste é pulado."""
    if not STOCKFISH.is_file():
        pytest.skip(f"Stockfish não instalado em {STOCKFISH}")
    return STOCKFISH
