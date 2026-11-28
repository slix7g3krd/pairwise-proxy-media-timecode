import pytest
import av.proxymedia as mod

CASES = [
    ("pxm_source_timecode_map", (1,)),
    ("pxm_proxy_ready_barrier", (1,)),
    ("pxm_color_space_unify", (1,)),
    ("pxm_audio_offset_align", (1,)),
    ("pxm_speed_index", (1,)),
    ("pxm_cache_ref_count", (1,)),
    ("pxm_proxy_graph", (1,)),
    ("load_proxymedia", (1,)),
    ("transcode_proxymedia", (1,)),
    ("seek_proxymedia", (1,)),
    ("validate_proxymedia", (1,)),
    ("metrics_proxymedia", (1,)),
    ("audit_proxymedia", (1,)),
    ("fallback_proxymedia", (1,)),
    ("determinism_proxymedia", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
