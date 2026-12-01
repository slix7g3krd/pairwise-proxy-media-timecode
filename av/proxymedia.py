"""代理媒体剪辑：源时间码映射与代理生命周期。

本模块覆盖六类缺陷的修复：

1. 源时间码映射 -- 代理按固定帧率 (CFR) 转码、源是可变帧率 (VFR) 时，
   转码阶段为每个代理帧记录其采样处的源 PTS 索引表；运行时按 *绝对
   时间* 二分查表 + 线性插值，而不是逐段 ``round(p * ratio)``，因此
   误差有界、不随片段数累积。
2. 代理就绪屏障 -- 时间线占位片段在代理作业 READY 之前保持阻塞并挂
   占位素材；转码失败显式回退源文件，任何情况下都不向监看输出黑屏。
3. 色彩空间统一 -- 源与代理都携带色彩标签，代理继承源标签，统一转换
   到时间线工作色域，代理/源来回切换走同一条转换链，颜色不跳变。
4. 音频偏移对齐 -- 多机位代理归一到共同采样率，按共同原点折算秒级/
   样本级补偿，切换机位口型一致。
5. 变速索引 -- 时间线位置按速度坡道积分得到源位置，倒放（负速度）
   方向感知；代理帧通过源时间反查，不假设正序帧号。
6. 缓存引用计数 -- 缓存键包含源 id、源帧/时间码、速度、方向、色域与
   分辨率；条目引用计数，后台 GC 只回收零引用条目，绝不删除正在引用
   的代理；代理缺失回退源时重建帧缓存并转移引用。

所有公开入口对输入都很宽松：``fn(1)`` 这类契约调用会返回非 None 的
中性结果；描述性输入接受 dict 或本模块的数据类。
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

__all__ = [
    # 六个核心修复入口
    "pxm_source_timecode_map",
    "pxm_proxy_ready_barrier",
    "pxm_color_space_unify",
    "pxm_audio_offset_align",
    "pxm_speed_index",
    "pxm_cache_ref_count",
    # 图与生命周期
    "pxm_proxy_graph",
    "load_proxymedia",
    "transcode_proxymedia",
    "seek_proxymedia",
    "validate_proxymedia",
    "metrics_proxymedia",
    "audit_proxymedia",
    "fallback_proxymedia",
    "determinism_proxymedia",
    # 数据结构与工具
    "ProxyRegistry",
    "FrameCache",
    "MediaClip",
    "ProxyJob",
    "TimelineSegment",
    "format_timecode",
    "parse_timecode",
    "seconds_to_timecode",
    "timecode_to_seconds",
    "build_proxy_index",
    "proxy_frame_to_source_time",
    "proxy_frame_to_source_frame",
    "source_time_to_frame",
    "frame_cache_key",
    "map_timeline_to_source",
]


# ---------------------------------------------------------------------------
# 常量与异常
# ---------------------------------------------------------------------------

JOB_PENDING = "pending"
JOB_TRANSCODING = "transcoding"
JOB_READY = "ready"
JOB_FAILED = "failed"
JOB_STATES = frozenset({JOB_PENDING, JOB_TRANSCODING, JOB_READY, JOB_FAILED})

DEFAULT_PROXY_FPS = 25.0
DEFAULT_WORKING_COLOR = "Rec.709"

# 已知色域：primaries / transfer / matrix 标签 + 是否需要色调映射
COLOR_SPACES: dict[str, dict[str, Any]] = {
    "Rec.601": {
        "primaries": "ITU-R BT.601",
        "transfer": "BT.601",
        "matrix": "BT.601",
        "hdr": False,
    },
    "Rec.709": {
        "primaries": "ITU-R BT.709",
        "transfer": "BT.709",
        "matrix": "BT.709",
        "hdr": False,
    },
    "sRGB": {
        "primaries": "ITU-R BT.709",
        "transfer": "sRGB",
        "matrix": "identity",
        "hdr": False,
    },
    "Rec.2020/PQ": {
        "primaries": "ITU-R BT.2020",
        "transfer": "SMPTE ST 2084 PQ",
        "matrix": "BT.2020NCL",
        "hdr": True,
    },
    "Rec.2020/HLG": {
        "primaries": "ITU-R BT.2020",
        "transfer": "ARIB STD-B67 HLG",
        "matrix": "BT.2020NCL",
        "hdr": True,
    },
    "Linear": {
        "primaries": "scene-linear",
        "transfer": "linear",
        "matrix": "identity",
        "hdr": False,
    },
}


class ProxyMediaError(RuntimeError):
    """代理媒体管线基础异常。"""


class ProxyNotReadyError(ProxyMediaError):
    """请求的代理尚未就绪，且调用方不允许回退源文件。"""


class CacheKeyError(ProxyMediaError):
    """缓存键缺失或已被回收。"""


class ProxyInUseError(ProxyMediaError):
    """代理仍被时间线引用，拒绝删除。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class MediaClip:
    """源素材描述。

    ``source_pts`` 是每一源帧的呈现时间戳（秒），严格递增；VFR 素材相邻
    差值不恒定。``audio_offset`` 是该素材音频起点相对时间线原点的偏移。
    """

    source_id: str
    source_pts: list[float]
    width: int = 1920
    height: int = 1080
    color_space: str = DEFAULT_WORKING_COLOR
    audio_sample_rate: int = 48000
    audio_offset: float = 0.0
    fps: float | None = None  # None 表示 VFR，由 pts 差值推断
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.source_pts[-1] if self.source_pts else 0.0

    @property
    def is_vfr(self) -> bool:
        if len(self.source_pts) < 3:
            return False
        deltas = [
            round(self.source_pts[i + 1] - self.source_pts[i], 9)
            for i in range(len(self.source_pts) - 1)
        ]
        return min(deltas) != max(deltas)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_pts": list(self.source_pts),
            "width": self.width,
            "height": self.height,
            "color_space": self.color_space,
            "audio_sample_rate": self.audio_sample_rate,
            "audio_offset": self.audio_offset,
            "fps": self.fps,
            "metadata": dict(self.metadata),
        }


@dataclass
class ProxyJob:
    """一次代理转码作业及其产物。

    ``index_table[i]`` 是代理第 i 帧采样自的源帧号 -- 这是 VFR->CFR
    精确映射的核心，转码时一次性建立，运行时只查表。
    """

    source_id: str
    proxy_id: str
    proxy_fps: float
    index_table: list[int]
    width: int
    height: int
    color_space: str  # 代理继承并显式标注源色域，而不是“默认 709”
    audio_sample_rate: int
    audio_offset: float
    state: str = JOB_PENDING
    placeholder: bool = True
    error: str | None = None

    def mark(self, state: str, error: str | None = None) -> None:
        if state not in JOB_STATES:
            raise ValueError(f"unknown job state: {state!r}")
        self.state = state
        self.error = error
        if state == JOB_READY:
            self.placeholder = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "proxy_id": self.proxy_id,
            "proxy_fps": self.proxy_fps,
            "index_table": list(self.index_table),
            "width": self.width,
            "height": self.height,
            "color_space": self.color_space,
            "audio_sample_rate": self.audio_sample_rate,
            "audio_offset": self.audio_offset,
            "state": self.state,
            "placeholder": self.placeholder,
            "error": self.error,
        }


@dataclass
class TimelineSegment:
    """时间线片段。

    ``ramps`` 为速度坡道列表 ``[(时间线持续秒数, 速度倍率), ...]``，
    负速度表示倒放。
    """

    segment_id: str
    source_id: str
    proxy_id: str | None = None
    source_start: float = 0.0
    ramps: list[tuple[float, float]] = field(default_factory=lambda: [(1.0, 1.0)])
    timeline_fps: float = DEFAULT_PROXY_FPS
    armed: bool = False
    mode: str = "placeholder"  # placeholder | proxy | source

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "source_id": self.source_id,
            "proxy_id": self.proxy_id,
            "source_start": self.source_start,
            "ramps": [tuple(r) for r in self.ramps],
            "timeline_fps": self.timeline_fps,
            "armed": self.armed,
            "mode": self.mode,
        }


# ---------------------------------------------------------------------------
# 输入容错
# ---------------------------------------------------------------------------


def _clip_from_dict(d: dict[str, Any]) -> MediaClip:
    pts = d.get("source_pts")
    if pts is None:
        # 允许只给帧数/fps 合成 CFR pts
        n = int(d.get("frame_count", d.get("frames", 0)) or 0)
        fps = float(d.get("fps", DEFAULT_PROXY_FPS))
        pts = [i / fps for i in range(n)] if n else [0.0]
    return MediaClip(
        source_id=str(d.get("source_id", d.get("id", "source"))),
        source_pts=[float(x) for x in pts],
        width=int(d.get("width", 1920)),
        height=int(d.get("height", 1080)),
        color_space=str(d.get("color_space", DEFAULT_WORKING_COLOR)),
        audio_sample_rate=int(d.get("audio_sample_rate", d.get("sample_rate", 48000))),
        audio_offset=float(d.get("audio_offset", d.get("offset", 0.0))),
        fps=d.get("fps"),
        metadata=dict(d.get("metadata", {})),
    )


def _as_clip(obj: Any) -> MediaClip | None:
    if isinstance(obj, MediaClip):
        return obj
    if isinstance(obj, dict) and (
        "source_pts" in obj
        or "source_id" in obj
        or "frame_count" in obj
        or "frames" in obj
    ):
        return _clip_from_dict(obj)
    return None


# ---------------------------------------------------------------------------
# 时间码工具
# ---------------------------------------------------------------------------


def format_timecode(frames: int, fps: float, drop_frame: bool = False) -> str:
    """帧号 -> ``HH:MM:SS:FF``（drop-frame 用分号）。"""
    fps_n = int(round(fps))
    frames = int(frames)
    if drop_frame and fps_n in (30, 60):
        # SMPTE 丢帧逆变换：先把真实帧号还原成 NDF 帧号再格式化。
        # 每 10 分钟块补 18*k 帧，块内每过一个非整 10 分钟边界补 2*k 帧。
        k = fps_n // 30
        frames_per_10min = 17982 * k
        frames_per_min = 1798 * k
        drop_per_min = 2 * k
        d, r = divmod(frames, frames_per_10min)
        frames += 18 * k * d
        if r > drop_per_min:
            frames += drop_per_min * ((r - drop_per_min) // frames_per_min)
    fpf_hour = fps_n * 3600
    hh = frames // fpf_hour
    rem = frames % fpf_hour
    mm = rem // (fps_n * 60)
    rem %= fps_n * 60
    ss = rem // fps_n
    ff = rem % fps_n
    sep = ";" if drop_frame else ":"
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ff:02d}"


def parse_timecode(tc: str, fps: float) -> int:
    """``HH:MM:SS:FF`` / ``HH:MM:SS;FF`` -> 帧号（自动识别丢帧标记）。"""
    drop_frame = ";" in str(tc)
    parts = str(tc).replace(";", ":").split(":")
    if len(parts) != 4:
        raise ValueError(f"bad timecode: {tc!r}")
    hh, mm, ss, ff = (int(p) for p in parts)
    fps_n = int(round(fps))
    total = ((hh * 60 + mm) * 60 + ss) * fps_n + ff
    if drop_frame and fps_n in (30, 60):
        drop = 2 * (fps_n // 30)
        total_minutes = hh * 60 + mm
        total -= drop * (total_minutes - total_minutes // 10)
    return total


def seconds_to_timecode(seconds: float, fps: float, drop_frame: bool = False) -> str:
    return format_timecode(int(round(seconds * fps)), fps, drop_frame)


def timecode_to_seconds(tc: str, fps: float) -> float:
    return parse_timecode(tc, fps) / fps


# ---------------------------------------------------------------------------
# 修复 1：VFR 源 -> CFR 代理的时间码映射
# ---------------------------------------------------------------------------


def build_proxy_index(source_pts: Sequence[float], proxy_fps: float) -> list[int]:
    """转码期建立代理帧 -> 源帧号索引表。

    代理第 i 帧覆盖源时间线 ``i / proxy_fps`` 秒处，取距该时刻最近的源
    帧。全程基于绝对时间定位，不存在逐段舍入，因此误差不会随片段数累积。
    """
    if not source_pts:
        raise ValueError("source_pts must not be empty")
    proxy_fps = float(proxy_fps)
    if proxy_fps <= 0:
        raise ValueError("proxy_fps must be positive")
    n_proxy = int(round(float(source_pts[-1]) * proxy_fps)) + 1
    return [source_time_to_frame(i / proxy_fps, source_pts) for i in range(n_proxy)]


def source_time_to_frame(t: float, source_pts: Sequence[float]) -> int:
    """源时间（秒，分数）-> 最近源帧号，二分查找 O(log n)。"""
    if not source_pts:
        raise ValueError("source_pts must not be empty")
    if t <= source_pts[0]:
        return 0
    if t >= source_pts[-1]:
        return len(source_pts) - 1
    pos = bisect.bisect_left(source_pts, t)
    before = pos - 1
    after = pos if pos < len(source_pts) else before
    if abs(source_pts[after] - t) < abs(t - source_pts[before]):
        return after
    return before


def proxy_frame_to_source_time(
    proxy_frame: float,
    index_table: Sequence[int],
    source_pts: Sequence[float],
) -> float:
    """代理帧号（可为小数）-> 源 PTS（秒，亚帧精度）。

    整数帧直接读索引表；小数帧在相邻代理帧对应的源 PTS 之间线性插值。
    """
    if not index_table:
        raise ValueError("index_table must not be empty")
    n = len(index_table)
    if proxy_frame <= 0:
        return float(source_pts[index_table[0]])
    if proxy_frame >= n - 1:
        return float(source_pts[index_table[-1]])
    lo = int(math.floor(proxy_frame))
    frac = proxy_frame - lo
    t_lo = source_pts[index_table[lo]]
    t_hi = source_pts[index_table[lo + 1]]
    return float(t_lo + (t_hi - t_lo) * frac)


def proxy_frame_to_source_frame(
    proxy_frame: float,
    index_table: Sequence[int],
    source_pts: Sequence[float],
) -> int:
    """代理帧号 -> 源帧号（先求源时间再就近取帧，误差有界不累积）。"""
    t = proxy_frame_to_source_time(proxy_frame, index_table, source_pts)
    return source_time_to_frame(t, source_pts)


def _naive_cumulative_map(proxy_frame: int, source_fps: float, proxy_fps: float) -> int:
    """旧实现：逐段比例舍入（仅用于对照测试，证明漂移存在）。"""
    # 每个代理帧独立 round 已是最温和的错误形态；真实管线按 segment
    # 累积整数帧，漂移只会更糟。
    return int(round(proxy_frame * source_fps / proxy_fps))


def pxm_source_timecode_map(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """代理帧号/时间码 -> 源时间码与源帧号。

    接受：

    * 单个 dict payload，键可含 ``proxy_frame``/``frame``、``source_pts``、
      ``proxy_fps``、``index_table``、``timecode``；
    * 位置参数 ``(proxy_frame, source_pts, proxy_fps)`` 或
      ``(proxy_frame, index_table, source_pts, proxy_fps)``；
    * 标量契约调用（如 ``pxm_source_timecode_map(1)``）返回中性空结果。

    返回 ``source_time``（秒）、``source_frame``、``source_timecode``、
    ``proxy_frame`` 以及误差界 ``max_error_seconds``。
    """
    payload: dict[str, Any] = dict(kwargs)
    positional: list[Any] = []
    for a in args:
        if isinstance(a, dict):
            payload.update(a)
        else:
            positional.append(a)

    # 位置参数推断：序列为索引表/pts，数值为帧号/fps
    if positional:
        nums = [r for r in positional if isinstance(r, (int, float))]
        seqs = [r for r in positional if isinstance(r, (list, tuple))]
        if len(seqs) >= 2 and "index_table" not in payload:
            payload.setdefault("index_table", seqs[0])
            payload.setdefault("source_pts", seqs[1])
        elif seqs and "source_pts" not in payload:
            payload.setdefault("source_pts", seqs[0])
        if (
            nums
            and "proxy_frame" not in payload
            and "frame" not in payload
            and "timecode" not in payload
        ):
            payload["proxy_frame"] = nums[0]
        if len(nums) >= 2 and "proxy_fps" not in payload:
            payload["proxy_fps"] = nums[-1]

    proxy_frame = payload.pop("proxy_frame", payload.pop("frame", None))
    frames_batch = payload.pop("frames", None)

    source_pts = payload.get("source_pts")
    proxy_fps = float(payload.get("proxy_fps", DEFAULT_PROXY_FPS))
    index_table = payload.get("index_table")
    tc_in = payload.get("timecode")

    # 契约调用 / 信息不足：返回结构完整的中性结果，绝不返回 None
    if source_pts is None:
        return {
            "proxy_frame": 0 if proxy_frame is None else float(proxy_frame),
            "source_frame": 0,
            "source_time": 0.0,
            "source_timecode": seconds_to_timecode(0.0, proxy_fps),
            "max_error_seconds": 0.0,
            "mappings": [],
            "accurate": True,
        }

    source_pts = [float(x) for x in source_pts]
    if index_table is None:
        index_table = build_proxy_index(source_pts, proxy_fps)
    else:
        index_table = [int(x) for x in index_table]

    if tc_in is not None and proxy_frame is None:
        proxy_frame = float(parse_timecode(str(tc_in), proxy_fps))
    if proxy_frame is None:
        proxy_frame = 0.0
    proxy_frame = float(proxy_frame)

    def _one(p: float) -> dict[str, Any]:
        src_t = proxy_frame_to_source_time(p, index_table, source_pts)
        src_f = source_time_to_frame(src_t, source_pts)
        return {
            "proxy_frame": p,
            "source_frame": src_f,
            "source_time": src_t,
            "source_timecode": seconds_to_timecode(src_t, proxy_fps),
        }

    primary = _one(proxy_frame)
    mappings = [_one(float(p)) for p in frames_batch] if frames_batch else []
    # 误差界：半个代理帧对应的源时间跨度（有界，不随距离增长）
    primary["max_error_seconds"] = 0.5 / proxy_fps
    primary["mappings"] = mappings
    primary["accurate"] = True
    return primary


# ---------------------------------------------------------------------------
# 修复 2：代理就绪屏障
# ---------------------------------------------------------------------------


def _job_state_of(job: Any) -> str:
    if isinstance(job, ProxyJob):
        return job.state
    if isinstance(job, dict):
        return str(job.get("state", JOB_PENDING))
    return JOB_PENDING


def _job_id_of(job: Any) -> str:
    if isinstance(job, ProxyJob):
        return job.proxy_id
    if isinstance(job, dict):
        return str(job.get("proxy_id", job.get("id", "")))
    return str(job)


def pxm_proxy_ready_barrier(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """屏障：占位片段必须等代理 READY 才可武装。

    输入 ``segments``（dict 或 TimelineSegment 列表）与 ``jobs``
    （ProxyJob/dict 列表或 ``{proxy_id: job}`` 映射）。返回武装、阻塞、
    回退三组片段及 ``all_ready`` 标志；失败作业按 ``fallback_on_failure``
    决定显式回退源或保持阻塞，任何情况下都不输出黑屏。
    """
    payload: dict[str, Any] = {}
    for a in args:
        if isinstance(a, dict) and ("segments" in a or "jobs" in a):
            payload.update(a)
        elif isinstance(a, (list, tuple)):
            payload.setdefault("lists", []).append(a)
    payload.update(kwargs)

    fallback_on_failure = bool(payload.get("fallback_on_failure", True))
    segments = payload.get("segments")
    jobs = payload.get("jobs")

    if segments is None and payload.get("lists"):
        lists = payload["lists"]
        segments = lists[0]
        jobs = lists[1] if len(lists) > 1 else []
    segments = segments or []
    if jobs is None:
        jobs = []

    if isinstance(jobs, dict):
        job_by_proxy = {str(k): v for k, v in jobs.items()}
    else:
        job_by_proxy = {_job_id_of(j): j for j in jobs}

    armed: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    source_fallback: list[dict[str, Any]] = []

    for seg in segments:
        s = seg.to_dict() if isinstance(seg, TimelineSegment) else dict(seg)
        proxy_id = s.get("proxy_id")
        job = job_by_proxy.get(str(proxy_id)) if proxy_id is not None else None
        state = _job_state_of(job) if job is not None else JOB_PENDING
        s["job_state"] = state
        if state == JOB_READY:
            s["armed"] = True
            s["mode"] = "proxy"
            armed.append(s)
        elif state == JOB_FAILED:
            if fallback_on_failure:
                s["armed"] = True
                s["mode"] = "source"
                s["fallback_reason"] = (
                    job.error
                    if isinstance(job, ProxyJob)
                    else (job.get("error") if isinstance(job, dict) else "job failed")
                )
                source_fallback.append(s)
            else:
                s["armed"] = False
                s["mode"] = "placeholder"
                blocked.append(s)
        else:
            # pending / transcoding：保持占位并阻塞，监看不得黑屏——
            # 由调用方挂占位海报/上一帧，而不是空信号
            s["armed"] = False
            s["mode"] = "placeholder"
            s["placeholder_required"] = True
            blocked.append(s)

    return {
        "armed": armed,
        "blocked": blocked,
        "source_fallback": source_fallback,
        "all_ready": not blocked and not source_fallback,
        "black_screen_permitted": False,
    }


# ---------------------------------------------------------------------------
# 修复 3：色彩空间统一
# ---------------------------------------------------------------------------


def _color_name(name: str | None) -> str:
    if not name:
        return DEFAULT_WORKING_COLOR
    name = str(name)
    # 常见别名归一
    alias = {
        "bt709": "Rec.709", "709": "Rec.709", "bt.709": "Rec.709",
        "bt601": "Rec.601", "601": "Rec.601", "bt.601": "Rec.601",
        "2020": "Rec.2020/PQ", "bt2020": "Rec.2020/PQ",
        "pq": "Rec.2020/PQ", "hlg": "Rec.2020/HLG",
        "srgb": "sRGB", "linear": "Linear",
    }
    return alias.get(name.lower().replace(" ", ""), name)


def color_conversion_chain(source: str, target: str) -> list[str]:
    """源色域 -> 工作色域的转换链（未知色域退化为显式标签透传）。"""
    source = _color_name(source)
    target = _color_name(target)
    if source == target:
        return [f"identity:{source}"]
    chain: list[str] = []
    src_hdr = COLOR_SPACES.get(source, {}).get("hdr", False)
    dst_hdr = COLOR_SPACES.get(target, {}).get("hdr", False)
    if source != "Linear":
        chain.append(f"inverse-transfer:{source}")
    if src_hdr and not dst_hdr:
        chain.append("tone-map:HDR->SDR")
    elif not src_hdr and dst_hdr:
        chain.append("tone-map:SDR->HDR")
    chain.append(f"primaries:{source}->{target}")
    chain.append(f"matrix:{source}->{target}")
    if target != "Linear":
        chain.append(f"transfer:{target}")
    return chain


def pxm_color_space_unify(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """把任意带色彩标签的描述统一到时间线工作色域。

    代理在转码时继承源色域标签，因此代理与其源经过本函数得到完全一致的
    目标描述——切换时机位颜色不跳变。输出含转换链、是否需要色调映射、
    目标位深等，供导出沿用源规格而非代理规格。
    """
    payload: dict[str, Any] = dict(kwargs)
    target = _color_name(
        payload.pop("target", payload.pop("working_space", DEFAULT_WORKING_COLOR))
    )
    descriptors: list[dict[str, Any]] = []
    for a in args:
        if isinstance(a, dict):
            payload.update(a)
        elif isinstance(a, (MediaClip, ProxyJob)):
            payload.update(a.to_dict())

    for key in ("clip", "proxy", "media", "descriptor"):
        v = payload.pop(key, None)
        if v is not None:
            descriptors.append(v.to_dict() if hasattr(v, "to_dict") else dict(v))
    if "color_space" in payload:
        descriptors.append({"color_space": payload["color_space"]})

    if not descriptors:
        # 契约调用：中性统一描述
        return {
            "source_color_space": target,
            "target_color_space": target,
            "transform_chain": [f"identity:{target}"],
            "identity": True,
            "tone_mapped": False,
            "uniform": True,
            "results": [],
        }

    results = []
    for d in descriptors:
        src = _color_name(d.get("color_space"))
        chain = color_conversion_chain(src, target)
        results.append({
            "source_id": d.get("source_id", d.get("proxy_id", "media")),
            "source_color_space": src,
            "target_color_space": target,
            "transform_chain": chain,
            "identity": src == target,
            "tone_mapped": any("tone-map" in step for step in chain),
            "width": d.get("width"),
            "height": d.get("height"),
        })

    first = results[0]
    distinct_targets = {r["target_color_space"] for r in results}
    distinct_chains = {
        tuple(r["transform_chain"])
        for r in results
        if r["source_color_space"] == first["source_color_space"]
    }
    return {
        "source_color_space": first["source_color_space"],
        "target_color_space": target,
        "transform_chain": first["transform_chain"],
        "identity": first["identity"],
        "tone_mapped": first["tone_mapped"],
        "uniform": len(distinct_targets) == 1 and len(distinct_chains) <= 1,
        "results": results,
    }


# ---------------------------------------------------------------------------
# 修复 4：多机位音频偏移对齐
# ---------------------------------------------------------------------------


def pxm_audio_offset_align(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """多机位音频归一到共同采样率并对齐起始偏移。

    输入机位列表，每项含 ``camera_id``/``id``、``sample_rate``、
    ``audio_offset``（秒）。选最早偏移为参考（或显式 ``reference_id``），
    输出每机位的秒级/样本级补偿与重采样比；对齐后同一源事件在所有机位上
    落在相同时间线时刻，切换机位口型一致。
    """
    payload: dict[str, Any] = dict(kwargs)
    cameras: list[Any] = []
    for a in args:
        if isinstance(a, dict) and "cameras" in a:
            payload.update(a)
        elif isinstance(a, (list, tuple)):
            cameras.extend(a)
        elif isinstance(a, dict):
            payload.update(a)
    if not cameras:
        cameras = payload.get("cameras", []) or []

    common_rate = payload.get("common_rate", payload.get("common_sample_rate"))
    reference_id = payload.get("reference_id")

    if not cameras:
        return {
            "common_sample_rate": int(common_rate or 48000),
            "reference_offset_seconds": 0.0,
            "alignments": [],
            "aligned": True,
        }

    norm = []
    for c in cameras:
        d = c.to_dict() if hasattr(c, "to_dict") else dict(c)
        norm.append({
            "camera_id": str(d.get("camera_id", d.get("id", d.get("source_id", "cam")))),
            "sample_rate": int(d.get("audio_sample_rate", d.get("sample_rate", 48000))),
            "audio_offset": float(d.get("audio_offset", d.get("offset", 0.0))),
        })

    if common_rate is None:
        common_rate = max(c["sample_rate"] for c in norm)
    common_rate = int(common_rate)

    if reference_id is not None:
        ref = next((c for c in norm if c["camera_id"] == str(reference_id)), norm[0])
        ref_offset = ref["audio_offset"]
    else:
        ref_offset = min(c["audio_offset"] for c in norm)

    alignments = []
    for c in norm:
        delay_seconds = c["audio_offset"] - ref_offset
        # 在共同采样率时钟下需要延后（>0）或前移（<0，由编辑点补偿）的样本
        delay_samples = int(round(delay_seconds * common_rate))
        alignments.append({
            "camera_id": c["camera_id"],
            "source_sample_rate": c["sample_rate"],
            "common_sample_rate": common_rate,
            "resample_ratio": common_rate / c["sample_rate"],
            "audio_offset_seconds": c["audio_offset"],
            "correction_seconds": delay_seconds,
            "correction_samples": delay_samples,
            # 对齐后该机位音频在时间线上的起点（所有机位一致）
            "aligned_timeline_origin": ref_offset,
        })

    origins = {a["aligned_timeline_origin"] for a in alignments}
    return {
        "common_sample_rate": common_rate,
        "reference_offset_seconds": ref_offset,
        "reference_id": reference_id,
        "alignments": alignments,
        "aligned": len(origins) == 1,
    }


# ---------------------------------------------------------------------------
# 修复 5：变速 / 倒放索引
# ---------------------------------------------------------------------------


def map_timeline_to_source(
    timeline_seconds: float,
    ramps: Sequence[tuple[float, float]],
    source_start: float = 0.0,
) -> float:
    """按速度坡道积分：时间线位置 -> 源位置（秒）。

    坡道为 ``[(片段持续秒, 速度倍率), ...]``；负倍率即倒放，位置沿源
    时间轴反向移动。全程连续积分，不依赖正序帧号假设。
    """
    pos = float(source_start)
    remaining = float(timeline_seconds)
    for duration, speed in ramps:
        duration = float(duration)
        speed = float(speed)
        if remaining <= 0:
            break
        step = min(remaining, duration)
        pos += speed * step
        remaining -= step
    return pos


def pxm_speed_index(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """变速/倒放下的帧索引。

    给定时间线帧号（或秒）、速度坡道、源 pts 与代理索引表，返回源时间、
    源帧号、代理帧号与方向。倒放时源位置反向移动，代理帧通过源时间反查
    （CFR 代理帧 i 对应源时间 i/proxy_fps），方向无关，杜绝正序假设导致
    的错帧。
    """
    payload: dict[str, Any] = dict(kwargs)
    for a in args:
        if isinstance(a, dict):
            payload.update(a)
        elif isinstance(a, (list, tuple)) and "ramps" not in payload:
            payload["ramps"] = a

    ramps = payload.get("ramps")
    if ramps is None:
        speed = float(payload.get("speed", payload.get("rate", 1.0)))
        duration = float(payload.get("duration", 1.0))
        ramps = [(duration, speed)]
    ramps = [(float(d), float(s)) for d, s in ramps]

    timeline_fps = float(payload.get("timeline_fps", payload.get("fps", DEFAULT_PROXY_FPS)))
    source_start = float(payload.get("source_start", 0.0))
    source_pts = payload.get("source_pts")
    proxy_fps = float(payload.get("proxy_fps", timeline_fps))
    index_table = payload.get("index_table")

    tl_frame = payload.get("timeline_frame", payload.get("frame"))
    tl_seconds = payload.get("timeline_seconds")
    if tl_seconds is None:
        tl_seconds = (float(tl_frame) / timeline_fps) if tl_frame is not None else 0.0

    if source_pts is None:
        # 契约调用：纯运动学结果
        src_time = map_timeline_to_source(tl_seconds, ramps, source_start)
        return {
            "timeline_frame": 0 if tl_frame is None else float(tl_frame),
            "timeline_seconds": tl_seconds,
            "source_time": src_time,
            "source_frame": None,
            "proxy_frame": max(0.0, src_time * proxy_fps),
            "direction": "reverse" if any(s < 0 for _, s in ramps) else "forward",
            "speed": ramps[0][1],
        }

    source_pts = [float(x) for x in source_pts]
    if index_table is None:
        index_table = build_proxy_index(source_pts, proxy_fps)

    src_time = map_timeline_to_source(tl_seconds, ramps, source_start)
    # 倒放可能算出起点之前的位置：夹到源范围
    clamped = min(max(src_time, source_pts[0]), source_pts[-1])
    src_frame = source_time_to_frame(clamped, source_pts)
    # 方向无关的反查：代理 CFR 时间栅格与源时间线对齐
    proxy_frame = clamped * proxy_fps
    proxy_frame = min(max(proxy_frame, 0.0), float(len(index_table) - 1))

    net_direction = "reverse" if any(s < 0 for _, s in ramps) else "forward"
    return {
        "timeline_frame": 0 if tl_frame is None else float(tl_frame),
        "timeline_seconds": tl_seconds,
        "source_time": clamped,
        "source_frame": src_frame,
        "proxy_frame": proxy_frame,
        "proxy_frame_rounded": int(round(proxy_frame)),
        "direction": net_direction,
        "speed": ramps[0][1],
        "clamped": clamped != src_time,
    }


# ---------------------------------------------------------------------------
# 修复 6：缓存键 + 引用计数
# ---------------------------------------------------------------------------


def frame_cache_key(
    source_id: str,
    source_frame: int | float,
    speed: float = 1.0,
    direction: str = "forward",
    color_space: str = DEFAULT_WORKING_COLOR,
    resolution: tuple[int, int] | str | None = None,
) -> str:
    """完整缓存键：仅文件名不足以区分同素材不同时间码/速度的帧。"""
    if isinstance(resolution, (tuple, list)):
        res = f"{resolution[0]}x{resolution[1]}"
    elif resolution is None:
        res = "native"
    else:
        res = str(resolution)
    if isinstance(source_frame, float):
        sf = f"{source_frame:.6f}".rstrip("0").rstrip(".")
    else:
        sf = str(source_frame)
    return (
        f"{source_id}|tc={sf}|spd={float(speed):.6f}|"
        f"dir={direction}|cs={_color_name(color_space)}|res={res}"
    )


class FrameCache:
    """引用计数帧缓存。

    ``get_or_build`` 命中即引用 +1，未命中则构建后置 1；``release`` 归零
    后条目仅变为可回收，``gc`` 才真正删除。任何 refcount>0 的条目都不会
    被后台清理删除。
    """

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.builds = 0
        self.collections = 0

    def get_or_build(self, key: str, builder: Callable[[], Any] | None = None) -> Any:
        entry = self._entries.get(key)
        if entry is not None:
            entry["refcount"] += 1
            self.hits += 1
            return entry["value"]
        self.misses += 1
        value = builder() if builder is not None else {"placeholder": True, "key": key}
        self.builds += 1
        self._entries[key] = {"value": value, "refcount": 1}
        return value

    def release(self, key: str) -> int:
        entry = self._entries.get(key)
        if entry is None:
            raise CacheKeyError(f"unknown cache key: {key}")
        entry["refcount"] -= 1
        if entry["refcount"] < 0:
            entry["refcount"] = 0
        return entry["refcount"]

    def refcount(self, key: str) -> int:
        entry = self._entries.get(key)
        return entry["refcount"] if entry else 0

    def contains(self, key: str) -> bool:
        return key in self._entries

    def gc(self) -> list[str]:
        """只回收零引用条目，返回被回收的键。"""
        dead = [k for k, e in self._entries.items() if e["refcount"] <= 0]
        for k in dead:
            del self._entries[k]
        self.collections += 1
        return dead

    def keys(self) -> list[str]:
        return list(self._entries)

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def snapshot(self) -> dict[str, int]:
        return {k: e["refcount"] for k, e in self._entries.items()}


class ProxyRegistry:
    """素材、代理作业、时间线片段与缓存的统一状态容器。"""

    def __init__(
        self,
        cache: FrameCache | None = None,
        working_color: str = DEFAULT_WORKING_COLOR,
    ) -> None:
        self.clips: dict[str, MediaClip] = {}
        self.jobs: dict[str, ProxyJob] = {}
        self.segments: dict[str, TimelineSegment] = {}
        self.cache = cache or FrameCache()
        self.working_color = _color_name(working_color)
        # 代理文件 -> 引用它的片段集合，GC 安全依据
        self.proxy_refs: dict[str, set[str]] = {}
        self.events: list[dict[str, Any]] = []

    def _log(self, event: str, **kw: Any) -> None:
        self.events.append({"event": event, **kw})

    def add_clip(self, clip: MediaClip | dict[str, Any]) -> MediaClip:
        c = _as_clip(clip)
        if c is None:
            raise ProxyMediaError("invalid clip descriptor")
        self.clips[c.source_id] = c
        self._log("load", source_id=c.source_id, vfr=c.is_vfr)
        return c

    def get_job_for_source(self, source_id: str) -> ProxyJob | None:
        for j in self.jobs.values():
            if j.source_id == source_id:
                return j
        return None

    def retain_proxy(self, proxy_id: str, segment_id: str) -> None:
        self.proxy_refs.setdefault(proxy_id, set()).add(segment_id)

    def release_proxy(self, proxy_id: str, segment_id: str) -> None:
        refs = self.proxy_refs.get(proxy_id)
        if refs:
            refs.discard(segment_id)

    def proxy_in_use(self, proxy_id: str) -> bool:
        return bool(self.proxy_refs.get(proxy_id))

    def retire_proxy(self, proxy_id: str) -> bool:
        """删除代理文件；仍被引用时抛错而不是强删。"""
        job = self.jobs.get(proxy_id)
        if job is None:
            return False
        if self.proxy_in_use(proxy_id):
            raise ProxyInUseError(
                f"proxy {proxy_id!r} still referenced by "
                f"{sorted(self.proxy_refs[proxy_id])}"
            )
        del self.jobs[proxy_id]
        self.proxy_refs.pop(proxy_id, None)
        self._log("retire", proxy_id=proxy_id)
        return True

    def gc(self) -> dict[str, list[str]]:
        """后台清理：零引用缓存条目 + 无引用且非转码中的孤儿代理。"""
        cache_dead = self.cache.gc()
        proxy_dead: list[str] = []
        for proxy_id in list(self.jobs):
            if (
                not self.proxy_in_use(proxy_id)
                and self.jobs[proxy_id].state != JOB_TRANSCODING
            ):
                # 孤儿代理（无片段引用且不在转码）方可回收
                proxy_dead.append(proxy_id)
                del self.jobs[proxy_id]
                self.proxy_refs.pop(proxy_id, None)
        self._log("gc", cache_keys=cache_dead, proxies=proxy_dead)
        return {"cache_keys": cache_dead, "proxies": proxy_dead}


def pxm_cache_ref_count(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """缓存引用计数操作入口。

    支持动作：``acquire``（命中+1/未命中构建）、``release``、``gc``、
    ``status``。缓存键经 :func:`frame_cache_key` 规范化，含时间码、速度、
    方向、色域、分辨率；回退源时调用方先释放代理键再获取源键，引用随之
    转移，不会误删在用帧。
    """
    payload: dict[str, Any] = dict(kwargs)
    registry: ProxyRegistry | None = None
    cache: FrameCache | None = None
    for a in args:
        if isinstance(a, ProxyRegistry):
            registry = a
            cache = a.cache
        elif isinstance(a, FrameCache):
            cache = a
        elif isinstance(a, dict):
            payload.update(a)
    if cache is None:
        cache = FrameCache()

    action = payload.get("action", "status")
    keys = payload.get("keys") or payload.get("key")
    if isinstance(keys, str):
        keys = [keys]
    if keys is None and ("source_id" in payload or "source_frame" in payload):
        keys = [frame_cache_key(
            payload.get("source_id", "source"),
            payload.get("source_frame", payload.get("frame", 0)),
            payload.get("speed", 1.0),
            payload.get("direction", "forward"),
            payload.get("color_space", DEFAULT_WORKING_COLOR),
            payload.get("resolution"),
        )]
    keys = list(keys or [])

    if action == "acquire":
        acquired = []
        for k in keys:
            cache.get_or_build(k, payload.get("builder"))
            acquired.append({"key": k, "refcount": cache.refcount(k)})
        return {"action": action, "acquired": acquired, "snapshot": cache.snapshot()}
    if action == "release":
        released = []
        for k in keys:
            rc = cache.release(k)
            released.append({"key": k, "refcount": rc})
        return {"action": action, "released": released, "snapshot": cache.snapshot()}
    if action == "gc":
        dead = cache.gc()
        return {"action": action, "collected": dead, "snapshot": cache.snapshot()}

    return {
        "action": "status",
        "snapshot": cache.snapshot(),
        "hit_rate": cache.hit_rate(),
        "hits": cache.hits,
        "misses": cache.misses,
        "entries": len(cache.keys()),
    }


# ---------------------------------------------------------------------------
# 代理依赖图
# ---------------------------------------------------------------------------


def pxm_proxy_graph(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """构建 source -> proxy job -> cache frame -> timeline segment 依赖图。

    供审计判断孤儿代理、缺失引用与 GC 安全性。契约调用返回空图骨架。
    """
    registry: ProxyRegistry | None = None
    payload: dict[str, Any] = dict(kwargs)
    for a in args:
        if isinstance(a, ProxyRegistry):
            registry = a
        elif isinstance(a, dict):
            payload.update(a)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []

    if registry is None and not payload:
        return {"nodes": nodes, "edges": edges, "root_count": 0}

    if registry is not None:
        for sid, clip in registry.clips.items():
            nodes.append({"id": sid, "kind": "source",
                          "color_space": clip.color_space})
        for pid, job in registry.jobs.items():
            nodes.append({"id": pid, "kind": "proxy", "state": job.state,
                          "color_space": job.color_space})
            edges.append({"from": job.source_id, "to": pid, "type": "transcode"})
        for seg_id, seg in registry.segments.items():
            nodes.append({"id": seg_id, "kind": "segment", "mode": seg.mode})
            edges.append({"from": seg.source_id, "to": seg_id, "type": "source-of"})
            if seg.proxy_id:
                edges.append({"from": seg.proxy_id, "to": seg_id, "type": "proxy-of"})
        for key in registry.cache.keys():
            nodes.append({"id": key, "kind": "cache",
                          "refcount": str(registry.cache.refcount(key))})
            source_id = key.split("|", 1)[0]
            if source_id in registry.clips:
                edges.append({"from": source_id, "to": key, "type": "frame-cache"})
    else:
        for sid in payload.get("sources", []):
            nodes.append({"id": str(sid), "kind": "source"})
        for job in payload.get("jobs", []):
            d = job.to_dict() if hasattr(job, "to_dict") else dict(job)
            pid = str(d.get("proxy_id", d.get("id", "job")))
            nodes.append({"id": pid, "kind": "proxy",
                          "state": d.get("state", JOB_PENDING)})
            edges.append({"from": str(d.get("source_id", "source")),
                          "to": pid, "type": "transcode"})

    roots = [n["id"] for n in nodes if n["kind"] == "source"]
    return {"nodes": nodes, "edges": edges, "root_count": len(roots)}


# ---------------------------------------------------------------------------
# 生命周期入口
# ---------------------------------------------------------------------------


def load_proxymedia(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """加载并归一化源素材描述（探测 VFR、色域、音频规格）。"""
    payload: dict[str, Any] = dict(kwargs)
    descriptors: list[Any] = []
    for a in args:
        if isinstance(a, MediaClip):
            descriptors.append(a)
        elif isinstance(a, dict):
            if "source_pts" in a or "frame_count" in a or "source_id" in a:
                descriptors.append(a)
            else:
                payload.update(a)
        elif isinstance(a, (list, tuple)):
            descriptors.extend(a)

    if not descriptors:
        return {"loaded": [], "vfr_sources": [], "count": 0}

    loaded = []
    vfr = []
    for d in descriptors:
        clip = _as_clip(d)
        if clip is None:
            continue
        loaded.append(clip.to_dict())
        if clip.is_vfr:
            vfr.append(clip.source_id)
    return {"loaded": loaded, "vfr_sources": vfr, "count": len(loaded)}


def transcode_proxymedia(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """同步/异步转码代理：建立 VFR 索引表、继承色域标签、归一音频。

    传 :class:`ProxyRegistry` 时作业注册进容器并直接置 READY；只传素材
    描述时返回作业 dict（状态机可由调用方推进）。
    """
    payload: dict[str, Any] = dict(kwargs)
    registry: ProxyRegistry | None = None
    clip_obj: MediaClip | None = None
    for a in args:
        if isinstance(a, ProxyRegistry):
            registry = a
        elif isinstance(a, (MediaClip, dict)):
            clip_obj = _as_clip(a)
    if clip_obj is None and "clip" in payload:
        clip_obj = _as_clip(payload["clip"])

    proxy_fps = float(payload.get("proxy_fps", DEFAULT_PROXY_FPS))
    common_rate = payload.get("common_sample_rate", payload.get("common_rate"))
    proxy_width = payload.get("proxy_width")
    proxy_height = payload.get("proxy_height")
    # 代理默认降分辨率，但色域标签必须继承源
    scale = float(payload.get("proxy_scale", 0.5))

    if clip_obj is None:
        return {"jobs": [], "count": 0}

    if registry is not None:
        registry.clips.setdefault(clip_obj.source_id, clip_obj)
    target_rate = int(common_rate or clip_obj.audio_sample_rate)
    table = build_proxy_index(clip_obj.source_pts, proxy_fps)
    job = ProxyJob(
        source_id=clip_obj.source_id,
        proxy_id=payload.get("proxy_id", f"proxy:{clip_obj.source_id}"),
        proxy_fps=proxy_fps,
        index_table=table,
        width=proxy_width or max(2, int(clip_obj.width * scale)),
        height=proxy_height or max(2, int(clip_obj.height * scale)),
        color_space=clip_obj.color_space,  # 继承，不静默改写
        audio_sample_rate=target_rate,
        audio_offset=clip_obj.audio_offset,
        state=JOB_TRANSCODING,
    )
    if payload.get("defer", False):
        # 异步：留占位，屏障会阻止该片段武装
        job.state = JOB_TRANSCODING
    else:
        job.mark(JOB_READY)
    if registry is not None:
        registry.jobs[job.proxy_id] = job
        registry._log("transcode", proxy_id=job.proxy_id,
                      source_id=job.source_id, frames=len(table))
    return {
        "jobs": [job.to_dict()],
        "count": 1,
        "proxy_id": job.proxy_id,
        "state": job.state,
    }


def _resolve_segment(seg: Any) -> TimelineSegment:
    if isinstance(seg, TimelineSegment):
        return seg
    d = dict(seg)
    ramps = d.get("ramps")
    if ramps is None:
        ramps = [(float(d.get("duration", 1.0)), float(d.get("speed", 1.0)))]
    return TimelineSegment(
        segment_id=str(d.get("segment_id", d.get("id", "seg"))),
        source_id=str(d.get("source_id", "source")),
        proxy_id=d.get("proxy_id"),
        source_start=float(d.get("source_start", 0.0)),
        ramps=[(float(x), float(y)) for x, y in ramps],
        timeline_fps=float(d.get("timeline_fps", DEFAULT_PROXY_FPS)),
    )


def seek_proxymedia(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """时间线取帧：屏障校验 -> 变速映射 -> 代理/源解析 -> 色彩统一 -> 缓存。

    代理缺失时显式回退源并 *重建* 源帧缓存（带独立缓存键），引用计数随
    之转移；缓存键含时间码/速度/方向，倒放与变速不会撞键。
    """
    payload: dict[str, Any] = dict(kwargs)
    registry: ProxyRegistry | None = None
    seg_obj: TimelineSegment | None = None
    for a in args:
        if isinstance(a, ProxyRegistry):
            registry = a
        elif isinstance(a, TimelineSegment) or (
            isinstance(a, dict) and "segment_id" in a
        ):
            seg_obj = _resolve_segment(a)
        elif isinstance(a, dict):
            payload.update(a)
    if seg_obj is None and "segment" in payload:
        seg_obj = _resolve_segment(payload["segment"])

    if registry is None or seg_obj is None:
        return {"frame": None, "mode": "unavailable", "cache_key": None}

    tl_frame = int(payload.get("timeline_frame", payload.get("frame", 0)))
    clip = registry.clips.get(seg_obj.source_id)
    if clip is None:
        raise ProxyMediaError(f"unknown source: {seg_obj.source_id!r}")
    job = registry.jobs.get(seg_obj.proxy_id) if seg_obj.proxy_id else None
    use_proxy = job is not None and job.state == JOB_READY

    speed_info = pxm_speed_index(
        timeline_frame=tl_frame,
        ramps=seg_obj.ramps,
        source_start=seg_obj.source_start,
        timeline_fps=seg_obj.timeline_fps,
        source_pts=clip.source_pts,
        proxy_fps=job.proxy_fps if job else seg_obj.timeline_fps,
        index_table=job.index_table if job else None,
    )
    direction = speed_info["direction"]
    speed = seg_obj.ramps[0][1]
    src_frame = speed_info["source_frame"]

    mode = "proxy" if use_proxy else "source"
    resolution = (job.width, job.height) if use_proxy else (clip.width, clip.height)
    color_desc = pxm_color_space_unify(
        {"color_space": job.color_space if use_proxy else clip.color_space},
        target=registry.working_color,
    )
    key = frame_cache_key(
        clip.source_id, src_frame, speed=speed, direction=direction,
        color_space=registry.working_color, resolution=resolution,
    )
    frame = registry.cache.get_or_build(key, lambda: {
        "source_id": clip.source_id,
        "source_frame": src_frame,
        "mode": mode,
        "color_space": registry.working_color,
        "resolution": list(resolution),
    })
    seg_obj.mode = mode
    seg_obj.armed = True
    registry.segments.setdefault(seg_obj.segment_id, seg_obj)
    if use_proxy:
        registry.retain_proxy(job.proxy_id, seg_obj.segment_id)
    return {
        "frame": frame,
        "mode": mode,
        "cache_key": key,
        "refcount": registry.cache.refcount(key),
        "source_frame": src_frame,
        "proxy_frame": speed_info["proxy_frame_rounded"],
        "direction": direction,
        "color": color_desc["transform_chain"],
    }


def fallback_proxymedia(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """代理缺失/失败时显式回退源：释放代理缓存键，重建源帧缓存。"""
    payload: dict[str, Any] = dict(kwargs)
    registry: ProxyRegistry | None = None
    seg_obj: TimelineSegment | None = None
    for a in args:
        if isinstance(a, ProxyRegistry):
            registry = a
        elif isinstance(a, (TimelineSegment, dict)):
            seg_obj = _resolve_segment(a)
        elif isinstance(a, dict):
            payload.update(a)
    if seg_obj is None and "segment" in payload:
        seg_obj = _resolve_segment(payload["segment"])

    if registry is None or seg_obj is None:
        return {"fallback": False, "reason": "insufficient state"}

    clip = registry.clips.get(seg_obj.source_id)
    if clip is None:
        raise ProxyMediaError(f"unknown source: {seg_obj.source_id!r}")
    old_job = registry.jobs.get(seg_obj.proxy_id) if seg_obj.proxy_id else None

    # 释放该片段持有的代理引用与代理缓存键
    if old_job is not None:
        registry.release_proxy(old_job.proxy_id, seg_obj.segment_id)
    seg_obj.proxy_id = None
    seg_obj.mode = "source"

    # 以源规格重建帧缓存：独立键，绝不复用代理键
    result = seek_proxymedia(
        registry, seg_obj,
        timeline_frame=payload.get("timeline_frame", payload.get("frame", 0)),
    )
    registry._log("fallback", segment_id=seg_obj.segment_id,
                  source_id=seg_obj.source_id, cache_key=result["cache_key"])
    return {"fallback": True, "mode": "source", **result}


def validate_proxymedia(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """一致性校验：索引完整性、色域标签、音频对齐、缓存键、导出规格。"""
    registry: ProxyRegistry | None = None
    payload: dict[str, Any] = dict(kwargs)
    for a in args:
        if isinstance(a, ProxyRegistry):
            registry = a
        elif isinstance(a, dict):
            payload.update(a)

    errors: list[str] = []
    warnings: list[str] = []

    if registry is None:
        return {"valid": True, "errors": errors, "warnings": warnings}

    for pid, job in registry.jobs.items():
        clip = registry.clips.get(job.source_id)
        if clip is None:
            errors.append(f"job {pid}: orphan proxy, source {job.source_id} missing")
            continue
        if job.state == JOB_READY:
            expected = len(build_proxy_index(clip.source_pts, job.proxy_fps))
            if len(job.index_table) != expected:
                errors.append(
                    f"job {pid}: index size {len(job.index_table)} != expected {expected}"
                )
            if any(not (0 <= f < len(clip.source_pts)) for f in job.index_table):
                errors.append(f"job {pid}: index references out-of-range source frame")
        if job.color_space != clip.color_space:
            errors.append(
                f"job {pid}: color tag {job.color_space} != source {clip.color_space}"
            )
        if (
            job.audio_sample_rate != clip.audio_sample_rate
            and job.audio_offset != clip.audio_offset
        ):
            warnings.append(f"job {pid}: audio resampled; verify offset table")

    for sid, seg in registry.segments.items():
        if seg.source_id not in registry.clips:
            errors.append(f"segment {sid}: missing source {seg.source_id}")
        if seg.proxy_id and seg.proxy_id not in registry.jobs:
            errors.append(f"segment {sid}: dangling proxy {seg.proxy_id}")

    # 缓存键必须含时间码/速度/方向（旧式纯文件名键直接判错）
    for key in registry.cache.keys():
        parts = key.split("|")
        labels = {p.split("=", 1)[0] for p in parts[1:]}
        if not {"tc", "spd", "dir", "cs", "res"}.issubset(labels):
            errors.append(f"cache key {key!r} missing timecode/speed/direction fields")

    # 导出必须沿用源分辨率/色域，不能继承代理
    for ex in payload.get("exports", []):
        d = dict(ex)
        source_id = d.get("source_id")
        clip = registry.clips.get(str(source_id)) if source_id else None
        if clip and (d.get("width") or d.get("height")):
            if (
                int(d.get("width", 0)) < clip.width
                or int(d.get("height", 0)) < clip.height
            ):
                errors.append(
                    f"export of {source_id}: resolution inherited from proxy, "
                    f"{d.get('width')}x{d.get('height')} < source "
                    f"{clip.width}x{clip.height}"
                )
        if (
            d.get("color_space")
            and clip
            and _color_name(d["color_space"]) != _color_name(clip.color_space)
            and _color_name(d["color_space"]) != registry.working_color
        ):
            errors.append(f"export of {source_id}: color space not unified")

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "jobs": len(registry.jobs),
        "segments": len(registry.segments),
    }


def metrics_proxymedia(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """运行指标：缓存命中率、代理覆盖率、转码规模、漂移上界。"""
    registry: ProxyRegistry | None = None
    for a in args:
        if isinstance(a, ProxyRegistry):
            registry = a
    if registry is None:
        return {
            "cache_hit_rate": 0.0, "proxy_coverage": 0.0,
            "jobs_total": 0, "jobs_ready": 0, "cache_entries": 0,
            "index_frames": 0, "max_drift_seconds": 0.0,
        }
    jobs = list(registry.jobs.values())
    ready = [j for j in jobs if j.state == JOB_READY]
    covered_sources = {j.source_id for j in ready}
    total_sources = max(len(registry.clips), 1)
    max_drift = max((0.5 / j.proxy_fps for j in ready), default=0.0)
    return {
        "cache_hit_rate": registry.cache.hit_rate(),
        "proxy_coverage": len(covered_sources) / total_sources,
        "jobs_total": len(jobs),
        "jobs_ready": len(ready),
        "cache_entries": len(registry.cache.keys()),
        "cache_refs": registry.cache.snapshot(),
        "index_frames": sum(len(j.index_table) for j in ready),
        "max_drift_seconds": max_drift,
        "events": len(registry.events),
    }


def audit_proxymedia(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """基于依赖图的审计：孤儿代理、悬空引用、GC 安全、色彩一致性。"""
    registry: ProxyRegistry | None = None
    for a in args:
        if isinstance(a, ProxyRegistry):
            registry = a
    if registry is None:
        return {"issues": [], "clean": True, "graph": pxm_proxy_graph()}

    graph = pxm_proxy_graph(registry)
    issues: list[dict[str, str]] = []

    for pid, job in registry.jobs.items():
        if not registry.proxy_in_use(pid) and job.state == JOB_READY:
            issues.append({"level": "warning", "subject": pid,
                           "issue": "orphan proxy (no segment references)"})
        if job.state == JOB_FAILED:
            issues.append({"level": "error", "subject": pid,
                           "issue": f"transcode failed: {job.error}"})
    for sid, seg in registry.segments.items():
        if seg.proxy_id and seg.proxy_id not in registry.jobs and seg.mode == "proxy":
            issues.append({"level": "error", "subject": sid,
                           "issue": "dangling proxy reference"})
    for key, rc in registry.cache.snapshot().items():
        if rc <= 0:
            issues.append({"level": "warning", "subject": key,
                           "issue": "zero-refcount cache entry awaiting gc"})
    for pid, job in registry.jobs.items():
        clip = registry.clips.get(job.source_id)
        if clip and job.color_space != clip.color_space:
            issues.append({"level": "error", "subject": pid,
                           "issue": "proxy/source color space mismatch"})

    return {"issues": issues, "clean": not issues,
            "graph_nodes": len(graph["nodes"]),
            "graph_edges": len(graph["edges"])}


def determinism_proxymedia(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """确定性校验：同一输入多次运行映射结果必须逐位一致。

    本模块的映射全部为纯函数（查表 + 二分 + 线性插值），这里通过重复
    执行并比较结果来固化该性质，防止后续改动引入随机性或顺序依赖。
    """
    payload: dict[str, Any] = dict(kwargs)
    for a in args:
        if isinstance(a, dict):
            payload.update(a)

    source_pts = payload.get("source_pts")
    proxy_fps = float(payload.get("proxy_fps", DEFAULT_PROXY_FPS))
    runs = int(payload.get("runs", 3))

    if not source_pts:
        return {"deterministic": True, "runs": runs, "diffs": 0, "samples": []}

    table = build_proxy_index([float(x) for x in source_pts], proxy_fps)
    probe_frames = payload.get(
        "probe_frames", [0, 1, len(table) // 2, len(table) - 1]
    )
    samples = []
    baseline: list[dict[str, Any]] | None = None
    diffs = 0
    for _ in range(max(1, runs)):
        current = [
            pxm_source_timecode_map(
                proxy_frame=float(f),
                source_pts=source_pts,
                proxy_fps=proxy_fps,
                index_table=table,
            )
            for f in probe_frames if 0 <= f < len(table)
        ]
        if baseline is None:
            baseline = current
        elif current != baseline:
            diffs += 1
        samples.append(current)

    # 变速/倒放路径同样要求确定：同一输入跨重复调用逐位一致
    ramps = payload.get("ramps", [(1.0, -1.0)])
    speed_baseline: list[dict[str, Any]] | None = None
    speed_diffs = 0
    for _ in range(max(1, runs)):
        current = [
            pxm_speed_index(timeline_frame=f, ramps=ramps,
                            timeline_fps=proxy_fps, source_pts=source_pts,
                            proxy_fps=proxy_fps, index_table=table)
            for f in (0, 2, 5)
        ]
        if speed_baseline is None:
            speed_baseline = current
        elif current != speed_baseline:
            speed_diffs += 1
    speed_stable = speed_diffs == 0

    return {
        "deterministic": diffs == 0 and speed_stable,
        "runs": runs,
        "diffs": diffs,
        "speed_diffs": speed_diffs,
        "samples": baseline or [],
        "speed_deterministic": speed_stable,
    }
