"""六类缺陷的回归测试（VFR 时间码、就绪屏障、色彩、音频、变速、缓存）。"""

import pytest

import av.proxymedia as pxm
from av.proxymedia import (
    FrameCache,
    MediaClip,
    ProxyInUseError,
    ProxyRegistry,
    TimelineSegment,
    build_proxy_index,
    frame_cache_key,
    map_timeline_to_source,
    parse_timecode,
    proxy_frame_to_source_frame,
    proxy_frame_to_source_time,
    seconds_to_timecode,
    source_time_to_frame,
)


def make_vfr_pts(n=600, base=1 / 23.976, seed=7):
    """确定性 LCG 生成 ±15% 抖动的 VFR PTS，接近手机录制。"""
    state = seed

    def rnd():
        nonlocal state
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        return state / 0x7FFFFFFF

    pts, t = [], 0.0
    for _ in range(n):
        pts.append(t)
        t += base * (0.85 + 0.3 * rnd())
    return pts


@pytest.fixture
def vfr_clip():
    return MediaClip(
        source_id="camA",
        source_pts=make_vfr_pts(),
        color_space="Rec.2020/PQ",
        audio_sample_rate=48000,
        audio_offset=0.0,
    )


@pytest.fixture
def registry(vfr_clip):
    reg = ProxyRegistry(working_color="Rec.709")
    reg.add_clip(vfr_clip)
    return reg


class TestSourceTimecodeMap:
    def test_timecode_entry_matches_frame_entry(self, vfr_clip):
        tc = seconds_to_timecode(123 / 25.0, 25.0)
        base = pxm.pxm_source_timecode_map({
            "proxy_frame": 123, "source_pts": vfr_clip.source_pts, "proxy_fps": 25.0,
        })
        via_tc = pxm.pxm_source_timecode_map({
            "timecode": tc, "source_pts": vfr_clip.source_pts, "proxy_fps": 25.0,
        })
        assert via_tc["source_frame"] == base["source_frame"]
        assert base["source_timecode"] == seconds_to_timecode(
            base["source_time"], 25.0
        )

    def test_error_does_not_grow_with_distance(self, vfr_clip):
        pts = vfr_clip.source_pts
        table = build_proxy_index(pts, 25.0)
        bound = 1.0 / 23.976
        for p in (2, 3, 300, 400, 500):
            if p < len(table):
                t = proxy_frame_to_source_time(p, table, pts)
                assert abs(t - p / 25.0) <= bound
                assert proxy_frame_to_source_frame(p, table, pts) == table[p]


class TestReadyBarrier:
    def test_pending_never_black_screens(self):
        out = pxm.pxm_proxy_ready_barrier({
            "segments": [{"segment_id": "s", "source_id": "a", "proxy_id": "p"}],
            "jobs": [{"proxy_id": "p", "state": "transcoding"}],
        })
        assert out["blocked"][0]["placeholder_required"] is True
        assert out["black_screen_permitted"] is False
        assert out["all_ready"] is False

    def test_failed_job_falls_back_with_reason(self):
        out = pxm.pxm_proxy_ready_barrier({
            "segments": [{"segment_id": "s", "source_id": "a", "proxy_id": "p"}],
            "jobs": [{"proxy_id": "p", "state": "failed", "error": "disk full"}],
        })
        fb = out["source_fallback"][0]
        assert fb["mode"] == "source" and fb["fallback_reason"] == "disk full"


class TestColorSpace:
    def test_proxy_inherits_source_tag(self, registry, vfr_clip):
        out = pxm.transcode_proxymedia(registry, vfr_clip)
        assert registry.jobs[out["proxy_id"]].color_space == "Rec.2020/PQ"

    def test_source_and_proxy_share_chain(self, registry, vfr_clip):
        out = pxm.transcode_proxymedia(registry, vfr_clip)
        job = registry.jobs[out["proxy_id"]]
        a = pxm.pxm_color_space_unify({"color_space": vfr_clip.color_space},
                                      target="Rec.709")
        b = pxm.pxm_color_space_unify({"color_space": job.color_space},
                                      target="Rec.709")
        assert a["transform_chain"] == b["transform_chain"]
        assert a["tone_mapped"] is True


class TestAudioAlign:
    def test_mixed_rates_align_to_one_origin(self):
        out = pxm.pxm_audio_offset_align({"cameras": [
            {"camera_id": "A", "sample_rate": 48000, "audio_offset": 0.20},
            {"camera_id": "B", "sample_rate": 44100, "audio_offset": 0.25},
        ]})
        by_id = {a["camera_id"]: a for a in out["alignments"]}
        assert by_id["B"]["correction_samples"] == 2400
        assert by_id["B"]["resample_ratio"] == pytest.approx(48000 / 44100)
        assert out["aligned"] is True


class TestSpeedIndex:
    def test_ramp_integration(self):
        assert map_timeline_to_source(3.0, [(2.0, 1.0), (2.0, 3.0)]) == pytest.approx(5.0)

    def test_reverse_and_forward_resolve_differently(self, vfr_clip):
        common = dict(timeline_frame=20, timeline_fps=25.0, source_start=5.0,
                      source_pts=vfr_clip.source_pts, proxy_fps=25.0)
        fwd = pxm.pxm_speed_index({**common, "ramps": [(60.0, 1.0)]})
        rev = pxm.pxm_speed_index({**common, "ramps": [(60.0, -1.0)]})
        assert rev["source_time"] == pytest.approx(4.2, abs=1e-6)
        assert fwd["source_frame"] != rev["source_frame"]


class TestCacheAndRetirement:
    def test_key_distinguishes_speed_and_direction(self):
        keys = {
            frame_cache_key("camA", 100),
            frame_cache_key("camA", 101),
            frame_cache_key("camA", 100, speed=2.0),
            frame_cache_key("camA", 100, direction="reverse"),
        }
        assert len(keys) == 4
        for token in ("tc=100", "spd=", "dir=forward", "cs=", "res="):
            assert token in frame_cache_key("camA", 100)

    def test_gc_spares_referenced_entries(self):
        cache = FrameCache()
        live, dead = frame_cache_key("a", 1), frame_cache_key("a", 2)
        cache.get_or_build(live)
        cache.get_or_build(dead)
        cache.release(dead)
        assert cache.gc() == [dead]
        assert cache.contains(live)

    def test_retire_blocked_while_referenced(self, registry, vfr_clip):
        pid = pxm.transcode_proxymedia(registry, vfr_clip)["proxy_id"]
        registry.retain_proxy(pid, "seg-1")
        with pytest.raises(ProxyInUseError):
            registry.retire_proxy(pid)
        registry.release_proxy(pid, "seg-1")
        assert registry.retire_proxy(pid) is True


class TestEndToEnd:
    def test_fallback_rebuilds_source_cache(self, registry, vfr_clip):
        pid = pxm.transcode_proxymedia(registry, vfr_clip)["proxy_id"]
        seg = TimelineSegment("seg-1", "camA", pid)
        proxy = pxm.seek_proxymedia(registry, seg, timeline_frame=40)
        source = pxm.fallback_proxymedia(registry, seg, timeline_frame=40)
        assert proxy["mode"] == "proxy" and source["mode"] == "source"
        assert source["cache_key"] != proxy["cache_key"]
        assert source["frame"]["resolution"] == [vfr_clip.width, vfr_clip.height]

    def test_validate_flags_proxy_resolution_export(self, registry, vfr_clip):
        job = registry.jobs[pxm.transcode_proxymedia(registry, vfr_clip)["proxy_id"]]
        report = pxm.validate_proxymedia(registry, {"exports": [{
            "source_id": "camA", "width": job.width, "height": job.height,
            "color_space": "Rec.709",
        }]})
        assert report["valid"] is False
        assert any("resolution" in e for e in report["errors"])

    def test_determinism(self, vfr_clip):
        out = pxm.determinism_proxymedia({
            "source_pts": vfr_clip.source_pts, "proxy_fps": 25.0, "runs": 5,
        })
        assert out["deterministic"] and out["diffs"] == 0


class TestDefensive:
    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            build_proxy_index([], 25.0)
        with pytest.raises(ValueError):
            source_time_to_frame(0.5, [])
        with pytest.raises(ValueError):
            parse_timecode("00:00:00", 25.0)

    def test_contract_scalars_return_non_none(self):
        for name in pxm.__all__:
            fn = getattr(pxm, name)
            if callable(fn) and name.startswith(("pxm_", "load_", "transcode_",
                                                 "seek_", "validate_", "metrics_",
                                                 "audit_", "fallback_",
                                                 "determinism_")):
                assert fn(1) is not None
