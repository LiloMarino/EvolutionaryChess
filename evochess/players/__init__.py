"""Jogadores: interface Player e implementações."""

from evochess.players.base import Player
from evochess.players.network_player import NetworkPlayer
from evochess.players.random_player import RandomPlayer

__all__ = ["NetworkPlayer", "Player", "RandomPlayer"]
