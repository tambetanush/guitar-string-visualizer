import os
import subprocess

video = "full output.mp4"
audio = "E:\\Projects\\Guitar String Visualizer\\Audio\\King Size Bed Mastering Edit 1 Export 1.mp3"

output = os.path.splitext(video)[0] + "_new_audio.mp4"

cmd = [
    "ffmpeg",
    "-y",
    "-i", video,
    "-i", audio,
    "-c:v", "copy",
    "-map", "0:v:0",
    "-map", "1:a:0",
    "-shortest",
    output
]

subprocess.run(cmd, check=True)

print("Saved:", output)
