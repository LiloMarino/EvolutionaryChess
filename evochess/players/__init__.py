"""Jogadores: interface Player e implementações."""

from evochess.players.base import Player
from evochess.players.human_player import GameAbandoned, HumanPlayer
from evochess.players.material_player import MaterialPlayer
from evochess.players.network_player import NetworkPlayer
from evochess.players.random_player import RandomPlayer
from evochess.players.stockfish_player import StockfishPlayer

__all__ = [
    "GameAbandoned",
    "HumanPlayer",
    "MaterialPlayer",
    "NetworkPlayer",
    "Player",
    "RandomPlayer",
    "StockfishPlayer",
]
