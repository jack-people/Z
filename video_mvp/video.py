"""Timestamp-based, bounded decoding for a single stream of video slices."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from pathlib import Path
import struct

import av
import numpy as np

HZ = 30
STEP = Fraction(1, HZ)
OVERLAP = Fraction(1, 1000)
WIDTH, HEIGHT = 32, 24
RATE = 12000
SAMPLES = RATE // HZ
# Version, width, height, RGB byte length, mono PCM rate, PCM byte length.
HEADER = struct.Struct("<4sHHIII")


@dataclass(frozen=True)
class VideoSlice:
    index: int
    start: Fraction
    end: Fraction
    frame_pts: Fraction
    payload: bytes

    def metadata(self):
        return dict(index=self.index, start_sec=float(self.start), end_sec=float(self.end),
                    frame_pts_sec=float(self.frame_pts), payload_bytes=len(self.payload))


def pack(rgb: bytes, pcm: bytes = b"") -> bytes:
    if len(rgb) != WIDTH * HEIGHT * 3 or len(pcm) not in (0, 2 * SAMPLES):
        raise ValueError("Invalid RGB or PCM length")
    return HEADER.pack(b"VS01", WIDTH, HEIGHT, len(rgb), RATE if pcm else 0, len(pcm)) + rgb + pcm


def unpack(payload: bytes) -> tuple[bytes, bytes]:
    if len(payload) < HEADER.size:
        raise ValueError("Truncated slice header")
    magic, w, h, nr, rate, na = HEADER.unpack_from(payload)
    if ((magic, w, h, nr) != (b"VS01", WIDTH, HEIGHT, WIDTH * HEIGHT * 3)
            or (rate, na) not in ((0, 0), (RATE, 2 * SAMPLES))
            or len(payload) != HEADER.size + nr + na):
        raise ValueError("Invalid slice header or length")
    offset = HEADER.size + nr
    return payload[HEADER.size:offset], payload[offset:]


def _audio(path, origin, count):
    # Use the same time origin as video, preserving leading silence and gaps.
    with av.open(str(path)) as src:
        if not src.streams.audio:
            return None
        rate = src.streams.audio[0].cctx.sample_rate
        if not 0 < rate <= 384000:
            raise ValueError("Unsupported source audio sample rate")
        # Downmix only. A conventional rate converter filters across future ticks.
        mono = av.AudioResampler(format="s16", layout="mono")
        raw = np.zeros(ceil(Fraction(count * rate, HZ)), dtype="<i2")

        def write(frame):
            if frame.pts is None:
                raise ValueError("Missing audio timestamp")
            if frame.sample_rate != rate:
                raise ValueError("Audio sample rate changed within the video")
            pos = ceil((frame.pts * frame.time_base - origin) * rate)
            first, last = max(0, pos), min(len(raw), pos + frame.samples)
            if first < last:
                raw[first:last] = frame.to_ndarray().reshape(-1)[first-pos:last-pos]
            return pos + frame.samples >= len(raw)

        for frame in src.decode(audio=0):
            if any(write(f) for f in mono.resample(frame)):
                break
        else:
            for converted in mono.resample(None):
                write(converted)

        # Each 12 kHz bin uses native samples inside its own half-open interval.
        # Use integer arithmetic so 44.1 kHz and other rates do not drift.
        n = count * SAMPLES
        if rate <= RATE:
            return raw[np.arange(n, dtype=np.int64) * rate // RATE]
        edges = (np.arange(n + 1, dtype=np.int64) * rate + RATE - 1) // RATE
        sums = np.empty(len(raw) + 1, dtype=np.int64)
        sums[0] = 0
        np.cumsum(raw, dtype=np.int64, out=sums[1:])
        return np.rint(np.diff(sums[edges]) / np.diff(edges)).astype("<i2")


def read_video(path: Path, limit: int = 300, *, on_tick=None) -> list[VideoSlice]:
    """Sample the last displayed RGB frame at each 30 Hz tick, never the next frame."""
    if not 1 <= limit <= 1800:
        raise ValueError("limit must be between 1 and 1800 slices")
    samples = []
    with av.open(str(path)) as src:
        if not src.streams.video:
            raise ValueError("No video stream")
        stream = src.streams.video[0]
        stream.cctx.thread_count = 1
        frames = src.decode(video=0)
        first = next(frames, None)
        if first is None or first.pts is None:
            raise ValueError("Missing video frames or timestamp")
        origin = first.pts * first.time_base
        current, pts = first, origin
        duration = 1 / Fraction(stream.average_rate or HZ)

        def emit_before(stop):
            rgb = None
            while len(samples) < limit and origin + len(samples) * STEP < stop:
                if rgb is None:
                    rgb = current.reformat(width=WIDTH, height=HEIGHT, format="rgb24").to_ndarray().tobytes()
                if on_tick is not None:
                    on_tick(len(samples), current)
                samples.append((pts, rgb))

        for frame in frames:
            if frame.pts is None:
                raise ValueError("Missing video timestamp")
            upcoming = frame.pts * frame.time_base
            if upcoming < pts:
                raise ValueError("Non-monotonic video timestamps")
            emit_before(upcoming)
            if len(samples) >= limit:
                break
            if upcoming > pts:
                duration = upcoming - pts
            current, pts = frame, upcoming
        if current.duration:
            duration = current.duration * current.time_base
        clip_end = pts + duration
        if len(samples) < limit:
            emit_before(clip_end)
        else:
            # A later frame is available even if the caller only requested a prefix.
            clip_end = upcoming + (frame.duration * frame.time_base or duration)

    audio = _audio(path, origin, len(samples))
    slices = []
    for i, (stamp, rgb) in enumerate(samples):
        start = origin + i * STEP
        # Keep the 1 ms window margin in metadata only. The bytes used for
        # prediction cover at most [start, start + STEP), never the next tick.
        pcm = b"" if audio is None else audio[i*SAMPLES:(i+1)*SAMPLES].tobytes()
        slices.append(VideoSlice(i, start, min(start + STEP + OVERLAP, clip_end),
                                 stamp, pack(rgb, pcm)))
    return slices


def make_demo(path: Path, frames: int, phase: float, fps: int = HZ):
    """Write an actual silent H.264 MP4 of a moving disk and a second moving bar."""
    y, x = np.mgrid[:120, :160]
    with av.open(str(path), "w") as dest:
        video = dest.add_stream("libx264", rate=fps)
        video.cctx.width, video.cctx.height, video.cctx.pix_fmt = 160, 120, "yuv420p"
        video.cctx.options = {"crf": "12", "preset": "veryfast"}
        video.cctx.thread_count = 1
        for i in range(frames):
            angle = 2 * np.pi * i / fps + phase
            cx, cy = 80 + 49*np.cos(angle), 60 + 32*np.sin(angle)
            rgb = np.full((120, 160, 3), (20, 29, 47), dtype=np.uint8)
            rgb[(x-cx)**2 + (y-cy)**2 < 19**2] = (239, 135, 57)
            left = int(65 - 52*np.sin(0.5*angle))
            rgb[100:108, left:left+32] = (87, 209, 201)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in video.encode(frame):
                dest.mux(packet)
        for packet in video.encode():
            dest.mux(packet)
