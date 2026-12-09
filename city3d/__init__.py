"""FLOODLINE AI 3D client: procedural Panda3D city, flood water and HUD.

The 2D Pygame application (``main.py``) stays untouched as a fallback.  This
package only reads the game state (``game.CityMap``), the trained OpenVINO
model (``ai.FloodPredictor``) and the numerical simulator
(``simulation.flood_engine``).
"""
