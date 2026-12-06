"""#447: the Monitor's opt-in Network card. With STRATA_MONITOR_NET=1 the sampler adds MB/s received and sent over the machine's
real network cards (up, not loopback, containers, bridges or tunnels) and the page shows a Network in card; unset, the sampler
reads no network counters and /metrics has no net_* fields. psutil is a stand-in here; the page's code runs in node.

    python -m pytest serve/test_web_monitor_net.py
"""
import json
import os
import shutil
import subprocess
import sys
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import telemetry  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")
Io = namedtuple("Io", "bytes_sent bytes_recv")
If = namedtuple("If", "isup")
MB = 2**20


class FakePs:
    """psutil's net_io_counters(pernic=True) and net_if_stats(), with counters the test moves on."""
    def __init__(self, counters, up):
        self.counters, self.up = counters, up

    def net_io_counters(self, pernic=False):
        return dict(self.counters)

    def net_if_stats(self):
        return {n: If(n in self.up) for n in self.counters}


class NetCards(unittest.TestCase):
    def test_real_cards_that_are_up(self):
        counters = {n: Io(0, 0) for n in ("lo", "enp3s0", "enp2s0", "docker0", "veth12ab", "br-5f", "wg0", "tailscale0",
                                          "Ethernet", "Local Area Connection", "lo0", "Loopback Pseudo-Interface 1")}
        stats = {n: If(n != "enp2s0") for n in counters}                 # enp2s0 has no cable
        self.assertEqual(telemetry.net_cards(counters, stats), ["Ethernet", "Local Area Connection", "enp3s0"])

    def test_unreadable_link_state_counts_every_real_card(self):
        self.assertEqual(telemetry.net_cards({"lo": Io(0, 0), "eth0": Io(0, 0), "eth1": Io(0, 0)}, None), ["eth0", "eth1"])


class NetRate(unittest.TestCase):
    def test_rate_between_two_readings(self):
        rx, tx = telemetry.net_rate((10.0, 0, 0, ["eth0"]), (12.0, 20 * MB, 4 * MB, ["eth0"]))
        self.assertAlmostEqual(rx, 10.0)
        self.assertAlmostEqual(tx, 2.0)

    def test_no_rate_without_a_comparable_reading(self):
        now = (12.0, 20 * MB, 4 * MB, ["eth0"])
        for prev in (None,                                   # first reading
                     (12.0, 0, 0, ["eth0"]),                 # the clock did not move on
                     (10.0, 30 * MB, 0, ["eth0"]),           # a counter went back (driver reset)
                     (10.0, 0, 0, ["eth0", "eth1"])):        # a card went down: its bytes leave the sum
            self.assertEqual(telemetry.net_rate(prev, now), (None, None), prev)


class Sampler(unittest.TestCase):
    """Telemetry._net and the opt-in switch, on a Telemetry built without its __init__ (no GPU probe, no thread)."""
    def tele(self, ps, net=True):
        t = telemetry.Telemetry.__new__(telemetry.Telemetry)
        t.ps, t.net, t._net_prev = ps, net, None
        return t

    def test_two_samples_give_the_rate_over_the_cards_that_count(self):
        ps = FakePs({"lo": Io(0, 0), "eth0": Io(0, 0), "docker0": Io(0, 0)}, up={"lo", "eth0", "docker0"})
        t = self.tele(ps)
        with mock.patch.object(telemetry.time, "time", return_value=100.0):
            self.assertEqual(t._net(), (None, None, ["eth0"]))
        ps.counters = {"lo": Io(50 * MB, 50 * MB), "eth0": Io(1 * MB, 8 * MB), "docker0": Io(9 * MB, 9 * MB)}
        with mock.patch.object(telemetry.time, "time", return_value=102.0):
            rx, tx, names = t._net()
        self.assertEqual(names, ["eth0"])
        self.assertAlmostEqual(rx, 4.0)
        self.assertAlmostEqual(tx, 0.5)

    def test_no_psutil_or_no_card_reads_nothing(self):
        self.assertEqual(self.tele(None)._net(), (None, None, None))
        self.assertEqual(self.tele(FakePs({"lo": Io(0, 0)}, up={"lo"}))._net(), (None, None, []))

    def test_off_by_default_and_on_with_the_variable(self):
        env = {k: v for k, v in os.environ.items() if k != telemetry.NET_ENV}
        with mock.patch.dict(os.environ, env, clear=True):
            t = telemetry.Telemetry()
        try:
            self.assertFalse(t.net)
            s = t.sample()
            self.assertFalse([k for k in s if k.startswith("net_")])
        finally:
            t.close()
        with mock.patch.dict(os.environ, {telemetry.NET_ENV: "1"}):
            t = telemetry.Telemetry()
        try:
            self.assertTrue(t.net)
            self.assertEqual(t._net_hist, ("net_rx_mb", "net_tx_mb"))
            self.assertTrue({"net_rx_mb", "net_tx_mb", "net_nics"} <= set(t.sample()))
        finally:
            t.close()


def function_source(text: str, name: str) -> str:
    start = text.index(f"function {name}(")
    return text[start:text.index("\n}\n", start) + 3]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class NetworkCard(unittest.TestCase):
    def line(self, hw):
        src = function_source((WEB / "app.js").read_text(encoding="utf-8"), "netLine")
        script = ("const fmt = (n, d = 0) => (n == null ? '–' : Number(n).toFixed(d));\n"
                  f"{src}\nprocess.stdout.write(JSON.stringify(netLine({json.dumps(hw)})));")
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        return json.loads(out.stdout)

    def test_reading_with_cards_mbit_and_sent(self):
        self.assertEqual(self.line({"net_rx_mb": 6.5, "net_tx_mb": 0.25, "net_nics": ["enp3s0"]}),
                         {"value": "6.5", "sub": "enp3s0 · 55 Mbit/s · out 0.3 MB/s"})
        self.assertEqual(self.line({"net_rx_mb": 29.0, "net_tx_mb": None, "net_nics": ["eth0", "eth1"]}),
                         {"value": "29", "sub": "eth0 + eth1 · 243 Mbit/s"})

    def test_first_second_and_no_card(self):
        self.assertEqual(self.line({"net_rx_mb": None, "net_tx_mb": None, "net_nics": ["eth0"]}), {"value": None, "sub": ""})
        self.assertEqual(self.line({"net_rx_mb": None, "net_tx_mb": None, "net_nics": []}),
                         {"value": None, "sub": "no network card up"})


if __name__ == "__main__":
    unittest.main()
