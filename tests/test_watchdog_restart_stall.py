from naughty.live.watchdog import LivenessMonitor


def test_restart_rearms_stale_feed_detection() -> None:
    monitor = LivenessMonitor(timeout_secs=5)
    monitor.start(0, status="first run")
    assert not monitor.tick(6, status="silent")
    assert monitor.stale_tripped
    monitor.stop(reason="stall")

    monitor.start(10, status="second run")
    assert not monitor.stale_tripped
    assert monitor.stale_elapsed_secs is None
    assert monitor.tick(14, status="healthy")
    assert not monitor.tick(15, status="silent")
    assert monitor.stale_elapsed_secs == 5
