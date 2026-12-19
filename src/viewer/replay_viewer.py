from pathlib import Path
import pandas as pd
import pygame

# --- Configuration ---
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "tracks_with_teams.csv"
WINDOW_W, WINDOW_H = 1100, 650
MARGIN = 40
FPS = 25

# Colors
PITCH_GREEN = (34, 110, 56)
LINE_WHITE = (235, 235, 235)
TEAM_COLORS = {
    0: (165, 42, 58),     # Team 0 (maroon/red)
    1: (245, 245, 245),   # Team 1 (white)
    -1: (180, 180, 180),  # Unassigned player
}
REF_COLOR = (255, 215, 0)
GK_COLOR = (50, 200, 255)
BALL_COLOR = (255, 240, 80)
BALL_INTERP_COLOR = (255, 140, 40)


def draw_pitch(surface: pygame.Surface) -> pygame.Rect:
    surface.fill((20, 30, 24))
    pitch = pygame.Rect(MARGIN, MARGIN, WINDOW_W - 2 * MARGIN, WINDOW_H - 2 * MARGIN)
    pygame.draw.rect(surface, PITCH_GREEN, pitch, border_radius=6)
    pygame.draw.rect(surface, LINE_WHITE, pitch, 2)
    pygame.draw.line(surface, LINE_WHITE, (pitch.centerx, pitch.top), (pitch.centerx, pitch.bottom), 2)
    pygame.draw.circle(surface, LINE_WHITE, pitch.center, 65, 2)
    return pitch


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {DATA_PATH}. Download tracks_with_teams.csv there first.")

    df = pd.read_csv(DATA_PATH)
    total_frames = int(df["frame"].max()) + 1

    # Normalize pixel coordinates to fit the Pygame pitch rectangle
    min_x, max_x = df["cx"].min(), df["cx"].max()
    min_y, max_y = df["cy"].min(), df["cy"].max()
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)

    frames = {int(f): group for f, group in df.groupby("frame")}

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Football Tactical Analytics — Replay Viewer")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)

    frame_idx = 0
    paused = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    frame_idx = 0
                elif event.key == pygame.K_RIGHT:
                    frame_idx = min(total_frames - 1, frame_idx + 1)
                elif event.key == pygame.K_LEFT:
                    frame_idx = max(0, frame_idx - 1)

        pitch = draw_pitch(screen)

        if frame_idx in frames:
            for _, row in frames[frame_idx].iterrows():
                px = int(pitch.left + ((row["cx"] - min_x) / span_x) * pitch.width)
                py = int(pitch.top + ((row["cy"] - min_y) / span_y) * pitch.height)
                cls = row["class_name"]

                if cls == "ball":
                    color = BALL_INTERP_COLOR if row.get("is_interpolated", False) else BALL_COLOR
                    pygame.draw.circle(screen, color, (px, py), 6)
                    pygame.draw.circle(screen, (0, 0, 0), (px, py), 6, 1)
                elif cls == "referee":
                    pygame.draw.circle(screen, REF_COLOR, (px, py), 8)
                elif cls == "goalkeeper":
                    pygame.draw.circle(screen, GK_COLOR, (px, py), 10)
                else:
                    color = TEAM_COLORS.get(int(row["team"]), TEAM_COLORS[-1])
                    pygame.draw.circle(screen, color, (px, py), 9)
                    pygame.draw.circle(screen, (20, 20, 20), (px, py), 9, 1)

        status = "PAUSED" if paused else "PLAYING"
        hud = font.render(
            f"Frame {frame_idx}/{total_frames - 1} [{status}]  |  SPACE: Play/Pause  LEFT/RIGHT: Step  R: Restart",
            True,
            (240, 240, 240),
        )
        screen.blit(hud, (MARGIN, 12))

        pygame.display.flip()
        clock.tick(FPS)

        if not paused:
            frame_idx = (frame_idx + 1) % total_frames

    pygame.quit()


if __name__ == "__main__":
    main()