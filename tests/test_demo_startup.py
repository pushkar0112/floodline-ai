def test_game_renders_historical_frame(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER","dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER","dummy")
    import pygame
    import pytest
    from main import run_game
    frames = []
    flip = pygame.display.flip

    def render():
        flip()
        frames.append(pygame.display.get_caption()[0])
        if len(frames)==1:
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN,key=pygame.K_t))
        elif len(frames) in (2,3):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN,key=pygame.K_g))
        else:
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    monkeypatch.setattr(pygame.display,"flip",render)
    with pytest.raises(SystemExit) as ended:
        run_game()
    assert ended.value.code is None
    assert any("ERA5 estimate" in frame for frame in frames)

