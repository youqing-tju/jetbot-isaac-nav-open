#!/bin/bash
# Record the cloud desktop (DISPLAY :1) to mp4 while an episode leg runs.
#   record_demo.sh start /path/out.mp4     # background, writes demo.pid
#   record_demo.sh stop                    # SIGINT ffmpeg so the mp4 finalizes
set -e
source /home/admin/factory_slam/common.sh

case "${1:-}" in
  start)
    OUT="${2:?usage: record_demo.sh start OUT.mp4}"
    if [[ -f "$FACTORY_LOCK_DIR/demo.pid" ]]; then
      echo 'demo recorder already running' >&2
      exit 1
    fi
    desktop_environment
    SIZE=$(xdpyinfo | awk '/dimensions/{print $2; exit}')
    mkdir -p "$(dirname "$OUT")"
    # fragmented mp4: the moov atom is written up front, so the file stays
    # playable even if the recorder is killed without a graceful stop
    nohup ffmpeg -hide_banner -loglevel error -f x11grab -video_size "$SIZE" \
      -framerate 15 -i "$DISPLAY" -c:v libx264 -preset veryfast -pix_fmt yuv420p \
      -movflags frag_keyframe+empty_moov -y "$OUT" >/dev/null 2>&1 &
    printf '%s %s\n' "$!" "$(awk '{print $22}' /proc/$!/stat)" > "$FACTORY_LOCK_DIR/demo.pid"
    echo "recording $DISPLAY ($SIZE) -> $OUT"
    ;;
  stop)
    NAV_REPO="${NAV_REPO:-/home/admin/jetbot-isaac-nav}"
    python3 "$NAV_REPO/nav2_factory/stop_nav.py" demo
    rm -f "$FACTORY_LOCK_DIR/demo.pid"
    ;;
  *)
    echo 'usage: record_demo.sh start OUT.mp4 | stop' >&2
    exit 1
    ;;
esac
