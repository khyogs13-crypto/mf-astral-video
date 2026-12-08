#!/bin/sh
# Build the Astral Age pilot video from code: render frames, synth the
# score, encode video.mp4, then make the 8-still sheet exactly the way
# the bounty rules prescribe.
set -e
cd "$(dirname "$0")"
python3 render.py frames
python3 make_audio.py audio.wav
ffmpeg -v error -y -framerate 15 -i frames/frame-%04d.png -i audio.wav \
  -c:v libx264 -pix_fmt yuv420p -crf 20 -preset medium \
  -c:a aac -b:a 160k -movflags +faststart -shortest video.mp4
ffprobe -v error -show_entries format=duration,size \
  -show_entries stream=codec_name,width,height -of default=noprint_wrappers=1 video.mp4
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do
  T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }')
  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 \
    -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png
done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg
rm -f still-*.png
ffprobe -v error -show_entries stream=width,height -of csv=p=0 keyframes.jpg
ls -la video.mp4 keyframes.jpg
