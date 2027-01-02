"""--geometry: the model shape the engine's kernels are compiled for (engine/include/strata/core/geometries).

build_engine takes a geometry (default flash_next: the shape every build had before the option), passes it to CMake as
-DSTRATA_GEOMETRY on every configure, records it in BUILD.json, and compiles again when the installed engine was built
for another shape - while a stamp from before the option (no geometry field) counts as flash_next, so existing installs
are left alone.  An unknown name is refused with the shapes this source can compile.

Every other build path is consistent with that: build_engine_hip and build_engine_hip_win (AMD) take the same geometry
to CMake and their stamps, engine_step and update_installed_engine thread the selection through, and the paths that
CANNOT compile a shape refuse it instead of silently ignoring it - strata-poly (build_engine_poly, ..._hip, ..._hip_win:
no compiled model shapes), the engine of a model's own shape (shape_engine_step), a Mac (mac_geometry_check: the Metal
setup keeps its own steps) and the Intel setup (sycl_setup: the SYCL engine is built by hand).

    python -m unittest tools.test_setup_geometry
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

GPU = {"arch": 86, "archs": [86], "name": "RTX 3060"}


def binary(version: str | None) -> bytes:
    return b"\x7fELF....tail_role_token=0 vram_elastic=0 engine=" + version.encode() + b"\n...." if version else b"old binary"


def healthy_stamp(**extra) -> dict:
    """A BUILD.json of a current local build: this source's hash and version, so only the geometry can make it stale."""
    return {"source": "local", "version": "0.1.43", "archs": [86], "vision": "none",
            "cuda_dirs": [], "src": "newhash", "vision_src": None, **extra}


class GeometryNames(unittest.TestCase):
    def test_the_shapes_are_the_headers_in_the_geometries_folder(self):
        """--geometry's choices are read from the tree, so a header added there is selectable without another change."""
        self.assertEqual(setup.geometry_names(),
                         sorted(p.stem for p in (setup.engine_src() / "include" / "strata" / "core" / "geometries").glob("*.hpp")))
        self.assertIn(setup.DEFAULT_GEOMETRY, setup.geometry_names())
        self.assertIn("q4_lite", setup.geometry_names())


class BuildEngineGeometry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.eng = self.root / "engine"
        self.eng.mkdir()
        (self.eng / setup.EXE).write_bytes(binary("0.1.42"))
        self.old_stamp = healthy_stamp(src="oldhash")    # an engine of an older source: compiled whatever else is true
        (self.eng / "BUILD.json").write_text(json.dumps(self.old_stamp))
        self.built = binary("0.1.43")                     # what the fake compile leaves in the build folder
        self.compiles = 0
        # a tree with the engine's sources: engine_src() is ROOT here, so build_engine validates against these headers
        geometries = self.root / "include" / "strata" / "core" / "geometries"
        geometries.mkdir(parents=True)
        for name in ("flash_next", "q4_big", "q4_deep", "q4_lite", "q4_mid"):
            (geometries / f"{name}.hpp").write_text("// a model shape the engine can be compiled for\n")
        patches = [mock.patch.object(setup, "ROOT", self.root),
                   mock.patch.object(setup, "source_hash", lambda parts: "newhash"),
                   mock.patch.object(setup, "source_version", lambda: "0.1.43"),
                   mock.patch.object(setup, "install_build_tools", lambda gpu, yes: ("nvcc", None)),
                   mock.patch.object(setup, "toolkit_root_defs", lambda nvcc: []),
                   mock.patch.object(setup, "host_compiler_defs", lambda cuda: []),
                   mock.patch.object(setup, "engine_defs", lambda archs, tk=13: []),
                   mock.patch.object(setup, "isa_floor_defs", lambda *a: []),
                   mock.patch.object(setup, "cpu_floor", lambda avx2: ""),
                   mock.patch.object(setup, "cpu_info", lambda: ("cpu", True)),
                   mock.patch.object(setup, "cmake_build", self.fake_build),
                   mock.patch.object(setup, "gpus", lambda: []),          # no real card of the box the test runs on (#4662: the build also covers every other card)
                   mock.patch.object(setup, "say", lambda *a, **k: None),
                   mock.patch.object(setup, "ok", lambda *a, **k: None)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def fake_build(self, src, bdir, target, defs, vcvars, bat):
        self.compiles += 1
        self.defs = list(defs)
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / setup.EXE).write_bytes(self.built)

    def stamp(self) -> dict:
        return json.loads((self.eng / "BUILD.json").read_text())

    def install(self, stamp: dict):
        """The state of a healthy installed engine: a binary of this source beside its stamp."""
        (self.eng / setup.EXE).write_bytes(self.built)
        (self.eng / "BUILD.json").write_text(json.dumps(stamp))

    def build(self, **kwargs):
        setup.build_engine(GPU, "none", True, Path("llama"), toolkit=13, **kwargs)

    def test_the_default_geometry_is_flash_next(self):
        """A build that names no geometry keeps flash_next, the shape before the option - named to CMake either way."""
        self.build()
        self.assertEqual(self.compiles, 1)
        self.assertIn("-DSTRATA_GEOMETRY=flash_next", self.defs)
        self.assertEqual(self.stamp()["geometry"], "flash_next")

    def test_q4_lite_is_passed_to_cmake_and_recorded(self):
        self.build(geometry="q4_lite")
        self.assertEqual(self.compiles, 1)
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", self.defs)
        self.assertEqual(self.stamp()["geometry"], "q4_lite")
        self.assertEqual((self.eng / setup.EXE).read_bytes(), self.built)

    def test_an_unknown_geometry_is_rejected_without_compiling(self):
        with self.assertRaises(SystemExit):
            self.build(geometry="q9_tiny")
        self.assertEqual(self.compiles, 0)
        self.assertEqual(self.stamp(), self.old_stamp)     # nothing was built, nothing was installed
        self.assertEqual((self.eng / setup.EXE).read_bytes(), binary("0.1.42"))

    def test_a_geometry_change_compiles_again(self):
        """An engine built for one shape is not current for another: the shape change alone recompiles it."""
        self.install(healthy_stamp(geometry="q4_lite"))
        self.build(geometry="flash_next")
        self.assertEqual(self.compiles, 1)
        self.assertEqual(self.stamp()["geometry"], "flash_next")

    def test_the_same_geometry_is_left_alone(self):
        self.install(healthy_stamp(geometry="q4_lite"))
        self.build(geometry="q4_lite")
        self.assertEqual(self.compiles, 0)

    def test_a_stamp_from_before_geometries_counts_as_flash_next(self):
        """Existing installs have no geometry in BUILD.json: they were built flash_next, and stay current for it - but
        not for another shape."""
        self.install(healthy_stamp())                      # no "geometry" field: a build from before --geometry
        self.build()
        self.assertEqual(self.compiles, 0)
        self.build(geometry="q4_lite")
        self.assertEqual(self.compiles, 1)


def geometries(root: Path):
    """A tree with the engine's geometry headers, so the build functions validate --geometry against them."""
    folder = root / "include" / "strata" / "core" / "geometries"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("flash_next", "q4_big", "q4_deep", "q4_lite", "q4_mid"):
        (folder / f"{name}.hpp").write_text("// a model shape the engine can be compiled for\n")


class Sh:
    """shutil for a compile that must not touch this PC: every tool is "found", copies are real byte copies."""
    which = staticmethod(lambda name: "/usr/bin/" + name)
    copy2 = staticmethod(lambda a, b: Path(b).write_bytes(Path(a).read_bytes()))


class HipBuildGeometry(unittest.TestCase):
    """The AMD build on Linux (build_engine_hip) takes --geometry to CMake and its stamp like the CUDA build does."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        geometries(self.root)
        self.eng = self.root / "engine"
        self.eng.mkdir()
        (self.eng / setup.EXE).write_bytes(binary("0.1.42"))
        self.old_stamp = self.hip_stamp(src="oldhash")     # an engine of an older source: compiled whatever else is true
        (self.eng / "BUILD.json").write_text(json.dumps(self.old_stamp))
        self.built = binary("0.1.43")
        self.compiles = 0
        self.defs = []
        patches = [mock.patch.object(setup, "ROOT", self.root),
                   mock.patch.object(setup, "WIN", False),
                   mock.patch.object(setup, "source_hash", lambda parts: "newhash"),
                   mock.patch.object(setup, "source_version", lambda: "0.1.43"),
                   mock.patch.object(setup, "cpu_floor", lambda avx2: ""),
                   mock.patch.object(setup, "cpu_info", lambda: ("cpu", True)),
                   mock.patch.object(setup, "rocm_root", lambda archs: (self.root, [str(self.root / "lib")])),
                   mock.patch.object(setup, "rocm_clang", lambda root: self.root / "bin" / "clang"),
                   mock.patch.object(setup, "ggml_defs", lambda llama: []),
                   mock.patch.object(setup, "isa_floor_defs", lambda *a: []),
                   mock.patch.object(setup, "shutil", Sh),
                   mock.patch.object(setup, "cmake_build", self.fake_build),
                   mock.patch.object(setup, "say", lambda *a, **k: None),
                   mock.patch.object(setup, "ok", lambda *a, **k: None),
                   mock.patch.object(setup, "warn", lambda *a, **k: None),
                   mock.patch.dict(os.environ, {}, clear=False)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def hip_stamp(self, src="newhash", **extra) -> dict:
        """A BUILD.json of a current local HIP build: only the geometry can make it stale."""
        return {"source": "local-hip", "backend": "hip", "version": "0.1.43", "archs": ["gfx1100"],
                "vision": "none", "lib_dirs": [], "src": src, **extra}

    def fake_build(self, src, bdir, target, defs, vcvars, bat):
        self.compiles += 1
        self.defs = list(defs)
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / setup.EXE).write_bytes(self.built)

    def stamp(self) -> dict:
        return json.loads((self.eng / "BUILD.json").read_text())

    def install(self, stamp: dict):
        (self.eng / setup.EXE).write_bytes(self.built)
        (self.eng / "BUILD.json").write_text(json.dumps(stamp))

    def build(self, **kwargs):
        setup.build_engine_hip({"arch": "gfx1100", "archs": ["gfx1100"]}, Path("llama.cpp"), "none", False, **kwargs)

    def test_the_default_geometry_is_flash_next(self):
        """A HIP build that names no geometry keeps flash_next - named to CMake and recorded, as the CUDA build."""
        self.build()
        self.assertEqual(self.compiles, 1)
        self.assertIn("-DSTRATA_GEOMETRY=flash_next", self.defs)
        self.assertEqual(self.stamp()["geometry"], "flash_next")

    def test_q4_lite_is_passed_to_cmake_and_recorded(self):
        self.build(geometry="q4_lite")
        self.assertEqual(self.compiles, 1)
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", self.defs)
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1100", self.defs)
        self.assertEqual(self.stamp()["geometry"], "q4_lite")
        self.assertEqual((self.eng / setup.EXE).read_bytes(), self.built)

    def test_an_unknown_geometry_is_rejected_without_compiling(self):
        with self.assertRaises(SystemExit):
            self.build(geometry="q9_tiny")
        self.assertEqual(self.compiles, 0)
        self.assertEqual(self.stamp(), self.old_stamp)      # nothing was built, nothing was installed

    def test_a_geometry_change_compiles_again(self):
        """A HIP engine built for one shape is not current for another: the shape change alone recompiles it."""
        self.install(self.hip_stamp(geometry="q4_lite"))
        self.build(geometry="flash_next")
        self.assertEqual(self.compiles, 1)
        self.assertEqual(self.stamp()["geometry"], "flash_next")

    def test_the_same_geometry_is_left_alone(self):
        self.install(self.hip_stamp(geometry="q4_lite"))
        self.build(geometry="q4_lite")
        self.assertEqual(self.compiles, 0)

    def test_a_stamp_from_before_geometries_counts_as_flash_next(self):
        """Installed HIP engines have no geometry in BUILD.json: they stay current for the default shape."""
        self.install(self.hip_stamp())
        self.build()
        self.assertEqual(self.compiles, 0)
        self.build(geometry="q4_lite")
        self.assertEqual(self.compiles, 1)


class HipWindowsBuildGeometry(unittest.TestCase):
    """The AMD build on Windows (build_engine_hip_win) takes --geometry to CMake and its stamp like the CUDA build."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        geometries(self.root)
        self.compiles = 0
        self.defs = []
        patches = [mock.patch.object(setup, "ROOT", self.root),
                   mock.patch.object(setup, "source_hash", lambda parts: "newhash"),
                   mock.patch.object(setup, "source_version", lambda: "0.1.43"),
                   mock.patch.object(setup, "find_vcvars", lambda: "vcvars"),
                   mock.patch.object(setup, "rocm_win_root",
                                     lambda archs: (self.root / "rocm", [str(self.root / "rocm" / "bin")])),
                   mock.patch.object(setup, "hipblaslt_version", lambda dirs: None),
                   mock.patch.object(setup, "hip_runtime_beside_exe", lambda eng: None),
                   mock.patch.object(setup, "say", lambda *a, **k: None),
                   mock.patch.object(setup, "ok", lambda *a, **k: None),
                   mock.patch.dict(os.environ, {}, clear=False)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def fake_build(self, src, bdir, target, defs, vcvars, bat):
        self.compiles += 1
        self.defs = list(defs)
        bdir.mkdir(parents=True, exist_ok=True)
        for name in (setup.EXE, "strata-device.exe"):
            (bdir / name).write_bytes(binary("0.1.43"))

    def run_build(self, **kwargs):
        with mock.patch.object(setup, "cmake_build", self.fake_build):
            return setup.build_engine_hip_win({"arch": "gfx1201", "archs": ["gfx1201"]},
                                              self.root / "llama.cpp", False, **kwargs)

    def stamp(self) -> dict:
        return json.loads((self.root / "engine" / "BUILD.json").read_text())

    def install(self, stamp: dict):
        eng = self.root / "engine"
        eng.mkdir(parents=True, exist_ok=True)
        for name in (setup.EXE, "strata-device.exe"):
            (eng / name).write_bytes(binary("0.1.43"))
        (eng / "BUILD.json").write_text(json.dumps(stamp))

    def win_stamp(self, **extra) -> dict:
        return {"source": "local-hip", "backend": "hip", "platform": "windows-x64", "version": "0.1.43",
                "archs": ["gfx1201"], "vision": "none", "lib_dirs": [str(self.root / "rocm" / "bin")],
                "src": "newhash", **extra}

    def test_the_geometry_is_passed_to_cmake_and_recorded(self):
        eng = self.run_build(geometry="q4_lite")
        self.assertEqual(eng, self.root / "engine")
        self.assertEqual(self.compiles, 1)
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", self.defs)
        self.assertEqual(self.stamp()["geometry"], "q4_lite")

    def test_the_default_geometry_is_flash_next(self):
        self.run_build()
        self.assertIn("-DSTRATA_GEOMETRY=flash_next", self.defs)
        self.assertEqual(self.stamp()["geometry"], "flash_next")

    def test_an_unknown_geometry_is_rejected_without_compiling(self):
        with self.assertRaises(SystemExit):
            self.run_build(geometry="q9_tiny")
        self.assertEqual(self.compiles, 0)
        self.assertFalse((self.root / "engine" / "BUILD.json").exists())

    def test_a_geometry_change_compiles_again(self):
        self.install(self.win_stamp(geometry="q4_lite"))
        self.run_build(geometry="flash_next")
        self.assertEqual(self.compiles, 1)
        self.assertEqual(self.stamp()["geometry"], "flash_next")

    def test_the_same_geometry_is_left_alone(self):
        self.install(self.win_stamp(geometry="q4_lite"))
        self.run_build(geometry="q4_lite")
        self.assertEqual(self.compiles, 0)

    def test_a_stamp_from_before_geometries_counts_as_flash_next(self):
        self.install(self.win_stamp())                      # no "geometry" field: a build from before --geometry
        self.run_build()
        self.assertEqual(self.compiles, 0)
        self.run_build(geometry="q4_lite")
        self.assertEqual(self.compiles, 1)


class EngineStepHipGeometry(unittest.TestCase):
    """engine_step passes the chosen --geometry to the HIP build, as it already does to the CUDA one."""

    def run_step(self, argv_args, **step):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        eng = root / "engine"
        eng.mkdir()
        (eng / setup.EXE).write_bytes(binary("0.1.43"))
        (eng / "BUILD.json").write_text(json.dumps({"backend": "hip", "source": "local-hip",
                                                     "version": "0.1.43", "archs": ["gfx1100"],
                                                     "lib_dirs": [], "geometry": "q4_lite"}))
        built = []

        def fake_hip(gpu, llama, vision="none", portable=False, geometry=setup.DEFAULT_GEOMETRY):
            built.append(geometry)
            (eng / "BUILD.json").write_text(json.dumps({"backend": "hip", "source": "local-hip",
                                                         "lib_dirs": [], "geometry": geometry}))
            return eng

        a = argparse.Namespace(build=True, prebuilt=None, yes=True, gpu=None, max_compatibility=False, **argv_args)
        with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "SHAPE_ENGINE", {}), mock.patch.object(setup, "CONTROL", False), \
                mock.patch.object(setup, "llama_override", lambda: root / "llama.cpp"), \
                mock.patch.object(setup, "build_engine_hip", fake_hip), \
                mock.patch.object(setup, "ok", lambda *x, **k: None), mock.patch.object(setup, "say", lambda *x, **k: None):
            setup.engine_step(a, {"arch": "gfx1100"}, **step)
        return built

    def test_the_chosen_geometry_reaches_the_hip_build(self):
        self.assertEqual(self.run_step({"geometry": "q4_lite"}, hip=True, amd=None, cuda_tk=13, vision="none"),
                         ["q4_lite"])

    def test_no_choice_is_the_default_geometry(self):
        self.assertEqual(self.run_step({}, hip=True, amd=None, cuda_tk=13, vision="none"),
                         [setup.DEFAULT_GEOMETRY])


class UpdateInstalledEngineHipGeometry(unittest.TestCase):
    """update_installed_engine recompiles a HIP engine with the geometry its BUILD.json records (flash_next for a
    stamp from before --geometry), so an update keeps the shape the engine was built for."""

    def rebuild(self, stamp):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        eng = root / "engine"
        eng.mkdir()
        (eng / setup.EXE).write_bytes(binary("0.1.43"))
        (eng / "BUILD.json").write_text(json.dumps({"backend": "hip", "source": "local-hip",
                                                    "archs": ["gfx1100"], "src": "old",
                                                    "vision": "none", **stamp}))
        built = []
        with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "source_hash", lambda parts: "new"), \
                mock.patch.object(setup, "stale_binary", lambda exe: False), \
                mock.patch.object(setup, "amd_gpus", lambda: [{"arch": "gfx1100", "index": 0}]), \
                mock.patch.object(setup, "amd_problem", lambda gpu: None), \
                mock.patch.object(setup, "llama_override", lambda: root / "llama.cpp"), \
                mock.patch.object(setup, "build_engine_hip",
                                  lambda gpu, llama, vision="none", portable=False,
                                  geometry=setup.DEFAULT_GEOMETRY: built.append(geometry)), \
                mock.patch.object(setup, "say", lambda *a, **k: None), \
                mock.patch.object(setup, "ok", lambda *a, **k: None):
            setup.update_installed_engine("https://example.invalid", 13)
        return built

    def test_the_stamps_geometry_is_kept_by_the_recompile(self):
        self.assertEqual(self.rebuild({"geometry": "q4_lite"}), ["q4_lite"])

    def test_a_stamp_from_before_geometries_recompiles_flash_next(self):
        self.assertEqual(self.rebuild({}), [setup.DEFAULT_GEOMETRY])


class PolyGeometryRejection(unittest.TestCase):
    """strata-poly (build_engine_poly, ..._hip, ..._hip_win) has no compiled model shapes: a --geometry selection is
    refused before anything is compiled, and the default changes nothing."""

    GPU = {"arch": 86, "archs": [86], "name": "RTX 3060"}

    def test_build_engine_poly_refuses_a_geometry_before_compiling(self):
        refused = mock.Mock(side_effect=AssertionError("compiled"))
        with mock.patch.object(setup, "cmake_build", refused):
            with self.assertRaises(SystemExit):
                setup.build_engine_poly(self.GPU, True, Path("llama.cpp"), geometry="q4_lite")
        refused.assert_not_called()

    def test_build_engine_poly_hip_refuses_a_geometry_before_compiling(self):
        refused = mock.Mock(side_effect=AssertionError("compiled"))
        with mock.patch.object(setup, "cmake_build", refused), mock.patch.object(setup, "WIN", False):
            with self.assertRaises(SystemExit):
                setup.build_engine_poly_hip({"arch": "gfx1100"}, Path("llama.cpp"), geometry="q4_lite")
        refused.assert_not_called()

    def test_build_engine_poly_hip_win_refuses_a_geometry_first(self):
        """The Windows poly build refuses the shape even before it looks for MSVC (its first real step)."""
        with mock.patch.object(setup, "find_vcvars", mock.Mock(side_effect=AssertionError("went looking"))):
            with self.assertRaises(SystemExit):
                setup.build_engine_poly_hip_win({"arch": "gfx1201"}, Path("llama.cpp"), geometry="q4_lite")

    def test_build_engine_poly_hip_passes_the_default_through_to_the_windows_build(self):
        """The default geometry is not a selection: the Linux entry still dispatches the Windows build as before."""
        seen = []
        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup, "build_engine_poly_hip_win",
                                  lambda gpu, llama, portable=False, force_build=False: seen.append((gpu, portable))):
            setup.build_engine_poly_hip({"arch": "gfx1201"}, Path("llama.cpp"))
        self.assertEqual(seen, [({"arch": "gfx1201"}, False)])

    def test_build_engine_poly_compiles_without_a_geometry_selection(self):
        """The CUDA poly build with the default geometry compiles as before, and records no geometry in its stamp:
        strata-poly has none (a stamp that named one would claim a shape the binary does not have)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        compiles = []

        def fake_build(src, bdir, target, defs, vcvars, bat):
            compiles.append(list(defs))
            bdir.mkdir(parents=True, exist_ok=True)
            (bdir / setup.POLY_EXE).write_bytes(binary("0.1.43"))

        with mock.patch.object(setup, "ROOT", root), \
                mock.patch.object(setup, "source_hash", lambda parts: "newhash"), \
                mock.patch.object(setup, "source_version", lambda: "0.1.43"), \
                mock.patch.object(setup, "install_build_tools", lambda gpu, yes: ("nvcc", None)), \
                mock.patch.object(setup, "cmake_build", fake_build), \
                mock.patch.object(setup, "cuda_lib_dirs", lambda tk=13: []), \
                mock.patch.object(setup, "git_identity", lambda: None), \
                mock.patch.object(setup, "ggml_defs", lambda llama: []), \
                mock.patch.object(setup, "say", lambda *a, **k: None), \
                mock.patch.object(setup, "ok", lambda *a, **k: None):
            setup.build_engine_poly(self.GPU, True, Path("llama.cpp"))
        self.assertEqual(len(compiles), 1)
        self.assertNotIn("-DSTRATA_GEOMETRY=flash_next", compiles[0])   # no shape is passed to a poly build
        meta = json.loads((root / setup.ENGINE_POLY_DIR / "BUILD.json").read_text())
        self.assertNotIn("geometry", meta)


class ShapeEngineGeometryRejection(unittest.TestCase):
    """A model that runs on the engine of its own shape (strata_control/shape_engine.py) gets that shape built in:
    --geometry, which selects the shape of the main Qwen engine's kernels, is refused instead of ignored."""

    def run_step(self, argv_args):
        a = argparse.Namespace(**argv_args)
        with mock.patch.object(setup, "SHAPE_ENGINE", {"shape": "q4_lite", "title": "Q4 Lite Shape"}), \
                mock.patch.object(setup, "CONTROL", False), \
                mock.patch.object(setup, "llama_cpp_if_here", lambda: Path("llama.cpp")), \
                mock.patch.object(setup, "shape_engine_fetch", lambda a: None), \
                mock.patch.object(setup, "say", lambda *a, **k: None), \
                mock.patch.object(setup, "ok", lambda *a, **k: None):
            return setup.shape_engine_step(a, {"arch": "gfx1100"}, "none")

    def test_a_geometry_selection_is_refused(self):
        with self.assertRaises(SystemExit):
            self.run_step({"geometry": "q4_mid"})

    def test_the_default_geometry_changes_nothing(self):
        """flash_next is the shape every build had before the option: the model's own engine step runs as before."""
        llama, eng, meta, lib_dirs, gpu, vision = self.run_step({})
        self.assertEqual(meta["component"], "missing")            # the fetch was mocked out: the step still ran


class MacGeometryCheck(unittest.TestCase):
    """A Mac: --geometry is not offered (the Metal setup keeps its own steps and drops flags it does not know), so a
    model shape asked anyway is refused - mac_geometry_check - never silently ignored."""

    def test_a_shape_is_refused_in_both_flag_forms(self):
        for argv in (["--geometry", "q4_lite"], ["--geometry=q4_mid"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit):
                    setup.mac_geometry_check(argv)

    def test_no_shape_and_the_default_shape_are_allowed(self):
        for argv in ([], ["--geometry", "flash_next"], ["--geometry=flash_next"], ["--model", "IQ2_XS"]):
            with self.subTest(argv=argv):
                setup.mac_geometry_check(argv)                      # raises nothing

    def test_argv_value_reads_both_flag_forms(self):
        self.assertEqual(setup.argv_value(["--geometry", "q4_lite"], "--geometry"), "q4_lite")
        self.assertEqual(setup.argv_value(["--geometry=q4_lite"], "--geometry"), "q4_lite")
        self.assertIsNone(setup.argv_value([], "--geometry"))
        self.assertIsNone(setup.argv_value(["--geometry"], "--geometry"))


class SyclGeometryRejection(unittest.TestCase):
    """The Intel setup never compiles the engine (the SYCL build is made by hand), so --geometry is refused there
    instead of silently ignored; the default shape passes through to sycl/setup_intel.py untouched."""

    def run_sycl(self, argv):
        out = io.StringIO()
        with mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup.subprocess, "call", return_value=0) as call, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                rc = setup.sycl_setup(argv)
            except SystemExit as e:
                rc = ("exit", e.code)
        return rc, out.getvalue(), call

    def test_a_shape_is_refused_in_both_flag_forms(self):
        for argv in (["--geometry", "q4_lite"], ["--geometry=q4_mid"]):
            with self.subTest(argv=argv):
                rc, out, call = self.run_sycl(argv)
                self.assertEqual(rc, ("exit", 1))
                self.assertIn("does not compile the engine", out)
                self.assertIn("sycl/tools/build.sh", out)
                call.assert_not_called()

    def test_the_default_shape_passes_through_untouched(self):
        rc, _, call = self.run_sycl(["--model", "IQ2_XS", "--geometry", "flash_next"])
        self.assertEqual(rc, 0)
        cmd = call.call_args[0][0]
        self.assertEqual(cmd[2:], ["--model", "IQ2_XS", "--geometry", "flash_next"])

    def test_without_the_flag_setup_runs_as_before(self):
        rc, _, call = self.run_sycl(["--model", "IQ2_XS"])
        self.assertEqual(rc, 0)
        self.assertEqual(call.call_args[0][0][2:], ["--model", "IQ2_XS"])


class PrebuiltGeometry(unittest.TestCase):
    """The ready-made engine paths (get_prebuilt, get_prebuilt_hip) install an engine compiled flash_next: --geometry
    with another shape and no --build is a request they cannot fill, refused before anything is downloaded - while no
    --geometry, or flash_next, downloads and installs exactly as before."""

    GPU = {"arch": 86, "archs": [86], "name": "RTX 3060"}

    def refused(self, fn, **call):
        """One download-path call with a non-default geometry: it must refuse (exit 1, the reason on stdout) before
        the first byte is fetched.  Returns the captured output."""
        out = io.StringIO()
        download = mock.Mock(side_effect=AssertionError("downloaded"))
        with mock.patch.object(setup, "download", download), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            with self.assertRaises(SystemExit) as raised:
                fn(**call)
        self.assertEqual(raised.exception.code, 1)
        download.assert_not_called()
        return out.getvalue()

    def test_get_prebuilt_refuses_a_shape_without_a_build(self):
        out = self.refused(setup.get_prebuilt, url_base="https://example.invalid", gpu=self.GPU, vision="none",
                           geometry="q4_lite")
        self.assertIn("--geometry q4_lite requires a source build", out)
        self.assertIn("add --build", out)

    def test_get_prebuilt_hip_refuses_a_shape_without_a_build(self):
        out = self.refused(setup.get_prebuilt_hip, url_base="https://example.invalid",
                           gpu={"arch": "gfx1201", "archs": ["gfx1201"]}, geometry="q4_lite")
        self.assertIn("--geometry q4_lite requires a source build", out)
        self.assertIn("add --build", out)

    def test_the_ready_made_hip_engine_installs_as_before(self):
        """No geometry (the automatic update calls) and flash_next alike: a published zip is unpacked into engine/
        and kept, byte for byte the behaviour the download path had before --geometry."""
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pub = root / "pub"
            pub.mkdir()
            with zipfile.ZipFile(pub / setup.WIN_HIP_ASSET, "w") as z:
                z.writestr(setup.EXE, "engine")
                z.writestr("strata-device.exe", "probe")
                z.writestr("rocm/bin/amdhip64_7.dll", "dll")
                z.writestr("BUILD.json", json.dumps(
                    {"source": "prebuilt", "backend": "hip",
                     "version": ".".join(map(str, setup.WIN_HIP_MIN_ENGINE)),
                     "archs": ["gfx1100", "gfx1201"], "lib_dirs": ["rocm/bin"]}))
            gpu = {"arch": "gfx1201", "archs": ["gfx1201"]}
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "say", lambda *a, **k: None), \
                    mock.patch.object(setup, "ok", lambda *a: None), \
                    mock.patch.object(setup, "warn", lambda *a, **k: None):
                for geometry in (None, "flash_next"):
                    with self.subTest(geometry=geometry):
                        eng = setup.get_prebuilt_hip(str(pub) + "/", gpu, geometry=geometry)
                        self.assertEqual(eng, root / "engine")
                        self.assertTrue((eng / "rocm" / "bin" / "amdhip64_7.dll").exists())
                        self.assertEqual(json.loads((eng / "BUILD.json").read_text()).get("geometry", "flash_next"),
                                         "flash_next")     # the ready-made's own stamp carries no geometry field: it counts as flash_next, never edited

    def engine_step_with(self, argv_args, *, hip, win, lookup):
        """engine_step up to (and through) its ready-made lookup, with ROOT pointed at a tmp folder.
        lookup "cuda" / "hip": the lookup is replaced by a recorder that installs nothing and returns the engine
        folder; returns the recorder.  lookup None: the real download path runs (the refusal must come from it)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        eng = root / "engine"
        eng.mkdir()
        (eng / setup.EXE).write_bytes(binary("0.1.43"))
        (eng / "BUILD.json").write_text(json.dumps({"backend": "cuda", "source": "local", "version": "0.1.43",
                                                    "archs": [86], "lib_dirs": ["/x"]}))
        pre = mock.Mock(return_value=eng)
        over = {"hip_card": lambda e, gpu, amd: {**gpu, "index": 0, "count": 1},
                "hip_lib_dirs": lambda eng: [],
                "hip_build_here": lambda gpu: False,
                "download": mock.Mock(side_effect=AssertionError("downloaded"))}
        if lookup == "cuda":
            over["get_prebuilt"] = pre
        elif lookup == "hip":
            over["get_prebuilt_hip"] = pre
        patches = [mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "WIN", win),
                   mock.patch.object(setup, "SHAPE_ENGINE", {}), mock.patch.object(setup, "CONTROL", False),
                   mock.patch.object(setup, "llama_override", lambda: root / "llama.cpp"),
                   mock.patch.object(setup, "cuda_lib_dirs", lambda tk=13: []),
                   mock.patch.object(setup, "ok", lambda *x, **k: None),
                   mock.patch.object(setup, "say", lambda *x, **k: None)]
        a = argparse.Namespace(build=False, prebuilt=None, yes=True, gpu=None, max_compatibility=False, **argv_args)
        said = []
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            for name, value in over.items():
                stack.enter_context(mock.patch.object(setup, name, value))
            stack.enter_context(mock.patch.object(setup, "say", lambda m="", *a, **k: said.append(str(m))))
            try:
                setup.engine_step(a, self.GPU if not hip else {"arch": "gfx1201", "archs": ["gfx1201"]},
                                  hip, None, 13, "none")
            finally:
                self.last_said = "\n".join(said)
        return pre

    def test_engine_step_passes_the_choice_to_the_cuda_download(self):
        """engine_step hands the ready-made lookup the selected shape (where its refusal lives) - and the default
        when nothing was selected."""
        pre = self.engine_step_with({"geometry": "q4_lite"}, hip=False, win=False, lookup="cuda")
        self.assertEqual(pre.call_args.kwargs["geometry"], "q4_lite")
        pre = self.engine_step_with({}, hip=False, win=False, lookup="cuda")
        self.assertEqual(pre.call_args.kwargs["geometry"], setup.DEFAULT_GEOMETRY)

    def test_engine_step_passes_the_choice_to_the_hip_windows_download(self):
        pre = self.engine_step_with({"geometry": "q4_lite"}, hip=True, win=True, lookup="hip")
        self.assertEqual(pre.call_args.kwargs["geometry"], "q4_lite")
        pre = self.engine_step_with({}, hip=True, win=True, lookup="hip")
        self.assertEqual(pre.call_args.kwargs["geometry"], setup.DEFAULT_GEOMETRY)

    def test_engine_step_refuses_the_shape_on_the_cuda_download(self):
        """No --build, a shape selected: the CUDA engine step stops at its ready-made lookup, before any download."""
        with self.assertRaises(SystemExit):
            self.engine_step_with({"geometry": "q4_lite"}, hip=False, win=False, lookup=None)
        self.assertIn("requires a source build", self.last_said)

    def test_engine_step_refuses_the_shape_on_the_hip_windows_download(self):
        with self.assertRaises(SystemExit):
            self.engine_step_with({"geometry": "q4_lite"}, hip=True, win=True, lookup=None)
        self.assertIn("requires a source build", self.last_said)

