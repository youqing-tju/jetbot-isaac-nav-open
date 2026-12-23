"""Build the matched Office A/B/C comparison video command."""

from __future__ import annotations


def build_command(a, b, c, output):
    filters = (
        "[0:v]scale=960:540,setsar=1,"
        "drawtext=text='A  Nav2':x=18:y=18:fontsize=26:fontcolor=white:"
        "box=1:boxcolor=black@0.65[a];"
        "[1:v]scale=960:540,setsar=1,"
        "drawtext=text='B  Nav2 + PPO':x=18:y=18:fontsize=26:fontcolor=white:"
        "box=1:boxcolor=black@0.65[b];"
        "[2:v]scale=960:540,setsar=1,pad=1920:540:(ow-iw)/2:0:black,"
        "drawtext=text='C  Route PPO':x=18:y=18:fontsize=26:fontcolor=white:"
        "box=1:boxcolor=black@0.65[c];"
        "[a][b]hstack=2[top];"
        "[top][c]vstack=2[out]"
    )
    return [
        "ffmpeg", "-y",
        "-i", str(a), "-i", str(b), "-i", str(c),
        "-filter_complex", filters,
        "-map", "[out]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ]
